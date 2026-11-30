//! AVX2 INT8 precomputed-abs small-M and multi-panel micro-kernel tiles.

use std::arch::x86_64::*;

use super::super::super::NR;
use super::super::int8_fast_prep::{
    epilogue_store, epilogue_store_preloaded, PanelEpilogue, I8_PF_NTA, I8_PF_T0,
};
use super::super::int8_fast_signed::{PF_NTA, PF_T0};

/// Tail `M = 1..=4` rows x 16 cols using precomputed `a_abs` (zero `vpabsb` in inner loop).
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
pub(super) fn tile_abs_small<const M: usize, const PF: u8>(
    a: &[i8],
    a_abs: &[u8],
    kp: usize,
    panel: &[i8],
    ep: &PanelEpilogue,
    sa: &[f32],
    ca: &[f32],
    out: &mut [f32],
    ldo: usize,
    ncols: usize,
) {
    assert!(kp.is_multiple_of(4) && a.len() >= M * kp && a_abs.len() >= M * kp);
    assert!(panel.len() >= kp * NR);
    assert!(sa.len() >= M && ca.len() >= M && ncols <= NR);
    assert!((M - 1)
        .checked_mul(ldo)
        .and_then(|v| v.checked_add(ncols))
        .is_some_and(|need| out.len() >= need));
    let ones = _mm256_set1_epi16(1);
    let mut acc = [[_mm256_setzero_si256(); 2]; M];
    let (ap, aap, wp) = (a.as_ptr(), a_abs.as_ptr(), panel.as_ptr());
    let groups = kp / 4;
    for g in 0..groups {
        if PF == PF_NTA {
            _mm_prefetch::<_MM_HINT_NTA>(wp.wrapping_add(g * 64 + I8_PF_NTA).cast());
        } else if PF == PF_T0 {
            _mm_prefetch::<_MM_HINT_T0>(wp.wrapping_add(g * 64 + I8_PF_T0).cast());
        }
        // SAFETY: g * 64 + 64 <= kp * 16 <= panel.len().
        let (w0, w1) = unsafe {
            (
                _mm256_loadu_si256(wp.add(g * 64).cast()),
                _mm256_loadu_si256(wp.add(g * 64 + 32).cast()),
            )
        };
        for (m, acc_m) in acc.iter_mut().enumerate() {
            // SAFETY: m * kp + 4 * g + 4 <= M * kp <= a.len() = a_abs.len().
            let (a4, aa4) = unsafe {
                (
                    std::ptr::read_unaligned(ap.add(m * kp + 4 * g).cast::<i32>()),
                    std::ptr::read_unaligned(aap.add(m * kp + 4 * g).cast::<i32>()),
                )
            };
            let av = _mm256_set1_epi32(a4);
            let aa = _mm256_set1_epi32(aa4);
            let p0 = _mm256_maddubs_epi16(aa, _mm256_sign_epi8(w0, av));
            let p1 = _mm256_maddubs_epi16(aa, _mm256_sign_epi8(w1, av));
            acc_m[0] = _mm256_add_epi32(acc_m[0], _mm256_madd_epi16(p0, ones));
            acc_m[1] = _mm256_add_epi32(acc_m[1], _mm256_madd_epi16(p1, ones));
        }
    }
    epilogue_store_preloaded(&acc, ep, sa, ca, out, ldo, ncols);
}

/// Multi-panel (`P` panels of 16 cols) tile for small `M = 1, 2` with precomputed `a_abs`.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
#[target_feature(enable = "avx2,fma")]
pub(super) fn tile_mp_abs<const M: usize, const P: usize>(
    w: &crate::quant::PackedI8,
    a: &[i8],
    a_abs: &[u8],
    sa: &[f32],
    ca: &[f32],
    ps: usize,
    out: &mut [f32],
) {
    let (kp, stride) = (w.kp, w.kp * NR);
    assert!(ps + P <= w.panels() && a.len() >= M * kp && a_abs.len() >= M * kp);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [[[_mm256_setzero_si256(); 2]; M]; P];
    // SAFETY: ps * stride <= w.data.len().
    let wp = unsafe { w.data.as_ptr().add(ps * stride) };
    let (ap, aap) = (a.as_ptr(), a_abs.as_ptr());
    for g in 0..(kp / 4) {
        let mut av = [_mm256_setzero_si256(); M];
        let mut aa = [_mm256_setzero_si256(); M];
        for m in 0..M {
            // SAFETY: m * kp + 4 * g + 4 <= M * kp <= a.len() = a_abs.len().
            unsafe {
                av[m] = _mm256_set1_epi32(std::ptr::read_unaligned(
                    ap.add(m * kp + 4 * g).cast::<i32>(),
                ));
                aa[m] = _mm256_set1_epi32(std::ptr::read_unaligned(
                    aap.add(m * kp + 4 * g).cast::<i32>(),
                ));
            }
        }
        for q in 0..P {
            // SAFETY: ps + q < panels and g * 64 + 64 <= stride.
            let bp = unsafe { wp.add(q * stride + g * 64) };
            _mm_prefetch::<_MM_HINT_T0>(bp.wrapping_add(I8_PF_T0).cast());
            for h in 0..2 {
                // SAFETY: g * 64 + h * 32 + 32 <= stride.
                let wv = unsafe { _mm256_loadu_si256(bp.add(h * 32).cast()) };
                for m in 0..M {
                    let pr = _mm256_maddubs_epi16(aa[m], _mm256_sign_epi8(wv, av[m]));
                    acc[q][m][h] = _mm256_add_epi32(acc[q][m][h], _mm256_madd_epi16(pr, ones));
                }
            }
        }
    }
    for q in 0..P {
        let off = (ps + q) * NR;
        let ncols = NR.min(w.n - off);
        epilogue_store(
            &acc[q],
            &w.scale[off..off + NR],
            &w.wsum[off..off + NR],
            &w.bias[off..off + NR],
            sa,
            ca,
            &mut out[off..],
            w.n,
            ncols,
        );
    }
}
