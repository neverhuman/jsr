//! Bit-exact aarch64 NEON elementwise & convolution kernels: unfused RoPE pairs,
//! register-blocked causal depthwise convolution, and register-blocked stem layer-1 3x3 conv + SiLU.
//!
//! Every kernel reproduces its scalar IEEE-754 unfused rounding order bit for bit (0-ULP exact
//! across scalar, x86_64 AVX2, and aarch64 NEON).
//! Safety model: NEON (ASIMD) is part of the aarch64 baseline; every pointer dereference is
//! guarded by slice-length assertions before the loop.

use std::arch::aarch64::*;

use super::super::scalar;
use super::lanes8::exp4;

/// Exact unfused RoPE on pairs `(2i, 2i+1)`: `x1*c - x2*s`, `x1*s + x2*c` (0-ULP bit-identical).
pub(crate) fn rope_pair(v: &mut [f32], cs: &[f32]) {
    let half = v.len() / 2;
    assert_eq!(v.len(), 2 * half);
    assert!(cs.len() >= 2 * half);
    let main = half - half % 4;
    let mut i = 0;
    while i < main {
        // SAFETY: 2*i + 8 <= v.len() and half + i + 4 <= cs.len() (asserted above).
        unsafe {
            let pair = vld2q_f32(v.as_ptr().add(2 * i));
            let x1 = pair.0;
            let x2 = pair.1;
            let c = vld1q_f32(cs.as_ptr().add(i));
            let s = vld1q_f32(cs.as_ptr().add(half + i));
            // Unfused mul + sub/add matches torch / scalar / AVX2 bit for bit (no FMA contraction).
            let y1 = vsubq_f32(vmulq_f32(x1, c), vmulq_f32(x2, s));
            let y2 = vaddq_f32(vmulq_f32(x1, s), vmulq_f32(x2, c));
            vst2q_f32(v.as_mut_ptr().add(2 * i), float32x4x2_t(y1, y2));
        }
        i += 4;
    }
    for j in main..half {
        let (c, s) = (cs[j], cs[half + j]);
        let (x1, x2) = (v[2 * j], v[2 * j + 1]);
        v[2 * j] = x1 * c - x2 * s;
        v[2 * j + 1] = x1 * s + x2 * c;
    }
}

/// Register-blocked causal depthwise conv for one frame across all `kernel` taps in exact order
/// `t = 0..kernel` with unfused `add(acc, mul(w, src))` (0-ULP bit-identical to `mul_add_exact`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn depthwise_conv_frame(
    out: &mut [f32],
    bias: &[f32],
    hist: &[f32],
    cur: &[f32],
    dw_w: &[f32],
    frame_i: usize,
    kernel: usize,
    d: usize,
) {
    assert!(kernel > 0 && frame_i.checked_add(kernel).is_some());
    let km1 = kernel - 1;
    assert!(
        out.len() >= d
            && bias.len() >= d
            && kernel.checked_mul(d).is_some_and(|n| dw_w.len() >= n)
            && km1.checked_mul(d).is_some_and(|n| hist.len() >= n)
            && (frame_i + 1).checked_mul(d).is_some_and(|n| cur.len() >= n)
    );
    let split = km1.saturating_sub(frame_i).min(kernel);
    let mut c = 0;
    // 64 channels = 16 NEON accumulators (leaves 16 vector regs for loads/products on Apple M-series).
    while c + 64 <= d {
        // SAFETY: c + 64 <= d for bias, out, hist rows, cur rows, and dw_w rows (asserted above).
        unsafe {
            let bp = bias.as_ptr().add(c);
            let mut acc: [float32x4_t; 16] = std::array::from_fn(|u| vld1q_f32(bp.add(u * 4)));
            let mut wp = dw_w.as_ptr().add(c);
            let mut sp = hist.as_ptr().wrapping_add(frame_i * d + c);
            for _ in 0..split {
                for (u, a) in acc.iter_mut().enumerate() {
                    let off = u * 4;
                    *a = vaddq_f32(
                        *a,
                        vmulq_f32(vld1q_f32(wp.add(off)), vld1q_f32(sp.add(off))),
                    );
                }
                wp = wp.wrapping_add(d);
                sp = sp.wrapping_add(d);
            }
            let mut cp = cur.as_ptr().add((frame_i + split - km1) * d + c);
            for _ in split..kernel {
                for (u, a) in acc.iter_mut().enumerate() {
                    let off = u * 4;
                    *a = vaddq_f32(
                        *a,
                        vmulq_f32(vld1q_f32(wp.add(off)), vld1q_f32(cp.add(off))),
                    );
                }
                wp = wp.wrapping_add(d);
                cp = cp.wrapping_add(d);
            }
            let op = out.as_mut_ptr().add(c);
            for (u, &a) in acc.iter().enumerate() {
                vst1q_f32(op.add(u * 4), a);
            }
        }
        c += 64;
    }
    while c + 4 <= d {
        // SAFETY: c + 4 <= d for bias, out, hist/cur rows, and dw_w rows.
        unsafe {
            let mut a = vld1q_f32(bias.as_ptr().add(c));
            for t in 0..kernel {
                let pos = frame_i + t;
                let sp = if pos < km1 {
                    hist.as_ptr().add(pos * d + c)
                } else {
                    cur.as_ptr().add((pos - km1) * d + c)
                };
                let wp = dw_w.as_ptr().add(t * d + c);
                a = vaddq_f32(a, vmulq_f32(vld1q_f32(wp), vld1q_f32(sp)));
            }
            vst1q_f32(out.as_mut_ptr().add(c), a);
        }
        c += 4;
    }
    for j in c..d {
        let mut a = bias[j];
        for t in 0..kernel {
            let pos = frame_i + t;
            let sv = if pos < km1 {
                hist[pos * d + j]
            } else {
                cur[(pos - km1) * d + j]
            };
            a += dw_w[t * d + j] * sv;
        }
        out[j] = a;
    }
}

/// Register-blocked 9-tap stem layer-1 conv + exact SiLU (0-ULP bit-identical to scalar + silu).
pub(crate) fn stem_c1_pos(out: &mut [f32], bias: &[f32], w: &[f32], x9: [f32; 9], ch: usize) {
    assert!(
        out.len() >= ch
            && bias.len() >= ch
            && 9_usize.checked_mul(ch).is_some_and(|n| w.len() >= n)
    );
    // SAFETY: register-only NEON op.
    let one = unsafe { vdupq_n_f32(1.0) };
    let mut c = 0;
    while c + 32 <= ch {
        // SAFETY: c + 32 <= ch for bias, out, and each tap row of w (asserted above).
        unsafe {
            let bp = bias.as_ptr().add(c);
            let mut acc: [float32x4_t; 8] = std::array::from_fn(|u| vld1q_f32(bp.add(u * 4)));
            for (t, &x) in x9.iter().enumerate() {
                let xv = vdupq_n_f32(x);
                let wp = w.as_ptr().add(t * ch + c);
                for (u, a) in acc.iter_mut().enumerate() {
                    let wv = vld1q_f32(wp.add(u * 4));
                    *a = vaddq_f32(*a, vmulq_f32(wv, xv));
                }
            }
            let op = out.as_mut_ptr().add(c);
            for (u, &v) in acc.iter().enumerate() {
                let y = vdivq_f32(v, vaddq_f32(one, exp4(vnegq_f32(v))));
                vst1q_f32(op.add(u * 4), y);
            }
        }
        c += 32;
    }
    while c + 4 <= ch {
        // SAFETY: c + 4 <= ch.
        unsafe {
            let mut v = vld1q_f32(bias.as_ptr().add(c));
            for (t, &x) in x9.iter().enumerate() {
                let wv = vld1q_f32(w.as_ptr().add(t * ch + c));
                v = vaddq_f32(v, vmulq_f32(wv, vdupq_n_f32(x)));
            }
            let y = vdivq_f32(v, vaddq_f32(one, exp4(vnegq_f32(v))));
            vst1q_f32(out.as_mut_ptr().add(c), y);
        }
        c += 4;
    }
    for j in c..ch {
        let mut v = bias[j];
        for (t, &x) in x9.iter().enumerate() {
            v += w[t * ch + j] * x;
        }
        out[j] = scalar::silu(v);
    }
}
