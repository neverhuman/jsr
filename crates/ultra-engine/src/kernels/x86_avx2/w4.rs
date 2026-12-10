//! AVX2 W4 GEMM ("K2"): nibbles as the unsigned `vpmaddubsw` operand, i16 sums deferred over
//! 8 column groups, then the int8 epilogue. See `quant::w4` for the format and the bounds.

use std::arch::x86_64::*;

use crate::kernels::NR;
use crate::quant::PackedW4;

/// Blocks of 8 columns accumulated in i16 before widening (8 x 3 840 = 30 720 < 32 767).
const BLOCKS_PER_WIDEN: usize = 4;

pub(crate) fn gemm_w4(
    w: &PackedW4,
    a: &[i8],
    sa: &[f32],
    ca: &[f32],
    rows: usize,
    out: &mut [f32],
) {
    assert!(w.data.len() == w.panels() * (w.kp / 8) * 64 && w.scale.len() == w.panels() * NR);
    assert!(a.len() >= rows * w.kp && out.len() >= rows * w.n);
    let mut asum = [0i32; 4];
    let mut r = 0;
    while r < rows {
        let m = (rows - r).min(4);
        for (i, s) in asum.iter_mut().enumerate().take(m) {
            let row = &a[(r + i) * w.kp..(r + i + 1) * w.kp];
            *s = row.iter().map(|&v| i32::from(v)).sum();
        }
        let (ar, sr, cr) = (&a[r * w.kp..], &sa[r..], &ca[r..]);
        let o = &mut out[r * w.n..];
        // SAFETY: reached only after Isa::Avx2Fma.is_available() (see `quant::w4::gemm_w4`);
        // every pointer below stays inside the slices whose lengths are asserted above.
        unsafe {
            match m {
                1 => tile::<1>(w, ar, &asum, sr, cr, o),
                2 => tile::<2>(w, ar, &asum, sr, cr, o),
                3 => tile::<3>(w, ar, &asum, sr, cr, o),
                _ => tile::<4>(w, ar, &asum, sr, cr, o),
            }
        }
        r += m;
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn tile<const M: usize>(
    w: &PackedW4,
    a: &[i8],
    asum: &[i32; 4],
    sa: &[f32],
    ca: &[f32],
    out: &mut [f32],
) {
    // SAFETY: AVX2 is enabled (caller contract); all offsets stay inside `w.data`, `a`, the
    // padded scale/wsum/bias panels and `out`, whose lengths `gemm_w4` asserted.
    unsafe {
        let (n, kp) = (w.n, w.kp);
        let nblk = kp / 8;
        let ones = _mm256_set1_epi16(1);
        let m4 = _mm256_set1_epi8(0x0F);
        for p in 0..w.panels() {
            let base = w.data.as_ptr().add(p * nblk * 64);
            let mut acc32 = [[_mm256_setzero_si256(); 2]; M];
            let mut acc16 = [[_mm256_setzero_si256(); 2]; M];
            for g in 0..nblk {
                let v0 = _mm256_loadu_si256(base.add(g * 64).cast());
                let v1 = _mm256_loadu_si256(base.add(g * 64 + 32).cast());
                let u0 = [
                    _mm256_and_si256(v0, m4),
                    _mm256_and_si256(_mm256_srli_epi16::<4>(v0), m4),
                ];
                let u1 = [
                    _mm256_and_si256(v1, m4),
                    _mm256_and_si256(_mm256_srli_epi16::<4>(v1), m4),
                ];
                for m in 0..M {
                    for h in 0..2 {
                        let a4 = std::ptr::read_unaligned(
                            a.as_ptr().add(m * kp + 8 * g + 4 * h).cast::<i32>(),
                        );
                        let av = _mm256_set1_epi32(a4);
                        acc16[m][0] =
                            _mm256_add_epi16(acc16[m][0], _mm256_maddubs_epi16(u0[h], av));
                        acc16[m][1] =
                            _mm256_add_epi16(acc16[m][1], _mm256_maddubs_epi16(u1[h], av));
                    }
                }
                if g % BLOCKS_PER_WIDEN == BLOCKS_PER_WIDEN - 1 || g + 1 == nblk {
                    for m in 0..M {
                        acc32[m][0] =
                            _mm256_add_epi32(acc32[m][0], _mm256_madd_epi16(acc16[m][0], ones));
                        acc32[m][1] =
                            _mm256_add_epi32(acc32[m][1], _mm256_madd_epi16(acc16[m][1], ones));
                        acc16[m] = [_mm256_setzero_si256(); 2];
                    }
                }
            }
            let c = p * NR;
            let ncols = NR.min(n - c);
            let (s0, s1) = (
                _mm256_loadu_ps(w.scale.as_ptr().add(c)),
                _mm256_loadu_ps(w.scale.as_ptr().add(c + 8)),
            );
            let (ws0, ws1) = (
                _mm256_loadu_ps(w.wsum.as_ptr().add(c)),
                _mm256_loadu_ps(w.wsum.as_ptr().add(c + 8)),
            );
            let (b0, b1) = (
                _mm256_loadu_ps(w.bias.as_ptr().add(c)),
                _mm256_loadu_ps(w.bias.as_ptr().add(c + 8)),
            );
            let fifteen = _mm256_set1_epi32(15);
            for m in 0..M {
                let off = _mm256_mullo_epi32(_mm256_set1_epi32(asum[m]), fifteen);
                let sv = _mm256_set1_ps(sa[m]);
                let cv = _mm256_set1_ps(ca[m]);
                let i0 = _mm256_sub_epi32(_mm256_add_epi32(acc32[m][0], acc32[m][0]), off);
                let i1 = _mm256_sub_epi32(_mm256_add_epi32(acc32[m][1], acc32[m][1]), off);
                let y0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(i0),
                    _mm256_mul_ps(sv, s0),
                    _mm256_fmadd_ps(cv, ws0, b0),
                );
                let y1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(i1),
                    _mm256_mul_ps(sv, s1),
                    _mm256_fmadd_ps(cv, ws1, b1),
                );
                let mut tmp = [0f32; 16];
                _mm256_storeu_ps(tmp.as_mut_ptr(), y0);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), y1);
                out[m * n + c..m * n + c + ncols].copy_from_slice(&tmp[..ncols]);
            }
        }
    }
}
