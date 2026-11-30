//! sdot, smmla and widening int8 paths agree exactly (run on aarch64 hosts).

use std::arch::aarch64::*;

use super::super::{depthwise_conv_frame, rope_pair, stem_c1_pos, Isa, NR};
use super::int8::{acc_sdot, acc_widen, has_dotprod, has_i8mm};
use super::smmla::acc_smmla;

#[test]
fn smmla_matches_sdot_for_every_row_count() {
    if !(has_dotprod() && has_i8mm()) {
        return;
    }
    let kp = 64usize;
    let w: Vec<f32> = (0..16 * kp)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01)
        .collect();
    let p = crate::quant::PackedI8::quantize(&w, 16, kp, None);
    assert!(!p.mm.is_empty());
    for m in 1..=4 {
        let a: Vec<i8> = (0..m * kp)
            .map(|i| (i as i32 * 53 % 255 - 127) as i8)
            .collect();
        // SAFETY: both features detected above.
        let (x, y) = unsafe {
            (
                acc_sdot(&a, kp, p.panel(0), m),
                acc_smmla(&a, kp, p.mm_panel(0), m),
            )
        };
        for r in 0..m {
            for c in 0..4 {
                let (mut u, mut v) = ([0i32; 4], [0i32; 4]);
                // SAFETY: each array holds 4 i32.
                unsafe {
                    vst1q_s32(u.as_mut_ptr(), x[r][c]);
                    vst1q_s32(v.as_mut_ptr(), y[r][c]);
                }
                assert_eq!(u, v, "m {m} row {r} block {c}");
            }
        }
    }
}

#[test]
fn sdot_and_widening_paths_agree() {
    if !has_dotprod() {
        return;
    }
    let (kp, m) = (64usize, 4usize);
    let a: Vec<i8> = (0..m * kp)
        .map(|i| (i as i32 * 37 % 255 - 127) as i8)
        .collect();
    let panel: Vec<i8> = (0..kp * NR)
        .map(|i| (i as i32 * 53 % 255 - 127) as i8)
        .collect();
    // SAFETY: dotprod detected above.
    let s = unsafe { acc_sdot(&a, kp, &panel, m) };
    let w = acc_widen(&a, kp, &panel, m);
    for r in 0..m {
        for c in 0..4 {
            let (mut x, mut y) = ([0i32; 4], [0i32; 4]);
            // SAFETY: each array holds 4 i32.
            unsafe {
                vst1q_s32(x.as_mut_ptr(), s[r][c]);
                vst1q_s32(y.as_mut_ptr(), w[r][c]);
            }
            assert_eq!(x, y);
        }
    }
}

#[test]
fn neon_ops_fast_are_bit_exact_with_scalar() {
    for half in [3usize, 4, 7, 32, 64] {
        let mut a: Vec<f32> = (0..2 * half)
            .map(|i| ((i * 29 % 97) as f32 - 48.0) * 0.031)
            .collect();
        let mut b = a.clone();
        let cs: Vec<f32> = (0..2 * half)
            .map(|i| ((i as f32) * 0.13 + 0.2).sin())
            .collect();
        rope_pair(Isa::Neon, &mut a, &cs);
        rope_pair(Isa::Scalar, &mut b, &cs);
        for (i, (&x, &y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "rope half={half} idx={i}");
        }
    }

    for d in [5usize, 32, 64, 133, 256] {
        let kernel = 15usize;
        let km1 = kernel - 1;
        let n_cur = 8usize;
        let bias: Vec<f32> = (0..d).map(|i| (i as f32 - 17.0) * 0.01).collect();
        let hist: Vec<f32> = (0..km1 * d)
            .map(|i| ((i * 19 % 89) as f32 - 44.0) * 0.02)
            .collect();
        let cur: Vec<f32> = (0..n_cur * d)
            .map(|i| ((i * 31 % 83) as f32 - 41.0) * 0.02)
            .collect();
        let dw_w: Vec<f32> = (0..kernel * d)
            .map(|i| ((i * 13 % 71) as f32 - 35.0) * 0.015)
            .collect();
        for frame_i in [0usize, 1, 7, km1, km1 + 2] {
            if frame_i >= n_cur {
                continue;
            }
            let mut got = vec![0.0f32; d];
            let mut want = vec![0.0f32; d];
            depthwise_conv_frame(
                Isa::Neon,
                &mut got,
                &bias,
                &hist,
                &cur,
                &dw_w,
                frame_i,
                kernel,
                d,
            );
            depthwise_conv_frame(
                Isa::Scalar,
                &mut want,
                &bias,
                &hist,
                &cur,
                &dw_w,
                frame_i,
                kernel,
                d,
            );
            for (i, (&x, &y)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "dwconv d={d} frame={frame_i} idx={i}"
                );
            }
        }
    }

    for ch in [3usize, 16, 32, 64, 71] {
        let bias: Vec<f32> = (0..ch).map(|i| (i as f32 - 11.0) * 0.04).collect();
        let w: Vec<f32> = (0..9 * ch)
            .map(|i| ((i * 23 % 79) as f32 - 39.0) * 0.02)
            .collect();
        let x9 = [-0.8, -0.3, 0.0, 0.25, 1.1, -1.4, 0.7, 0.15, -0.55];
        let mut got = vec![0.0f32; ch];
        let mut want = vec![0.0f32; ch];
        stem_c1_pos(Isa::Neon, &mut got, &bias, &w, x9, ch);
        stem_c1_pos(Isa::Scalar, &mut want, &bias, &w, x9, ch);
        for (i, (&x, &y)) in got.iter().zip(&want).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "stem_c1 ch={ch} idx={i}");
        }
    }
}

#[test]
fn neon_multi_panel_small_m_and_const_smmla_match_scalar_bit_exact() {
    let kp = 64usize;
    for n in [17usize, 35, 67, 131] {
        let w: Vec<f32> = (0..n * kp)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 19.0) * 0.02).collect();
        let p = crate::quant::PackedI8::quantize(&w, n, kp, Some(&bias));
        let panels = p.panels();
        for rows in [1usize, 2, 3, 4, 5, 6, 7] {
            let a: Vec<i8> = (0..rows * kp)
                .map(|i| (i as i32 * 53 % 255 - 127) as i8)
                .collect();
            let sa: Vec<f32> = (0..rows).map(|r| 0.015 + r as f32 * 0.003).collect();
            let ca: Vec<f32> = (0..rows).map(|r| -0.25 + r as f32 * 0.11).collect();
            for (p0, p1) in [(0, panels), (1.min(panels - 1), panels)] {
                let width = (p1 * NR).min(n) - p0 * NR;
                let mut got = vec![0.0f32; rows * width];
                let mut want = vec![0.0f32; rows * width];
                super::int8::gemm_i8_panels(&p, &a, &sa, &ca, rows, &mut got, p0, p1, width);
                super::super::scalar::gemm_i8_panels(
                    &p, &a, &sa, &ca, rows, &mut want, p0, p1, width,
                );
                for (i, (&x, &y)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "n={n} rows={rows} p={p0}..{p1} idx={i}"
                    );
                }
            }
        }
    }
}
