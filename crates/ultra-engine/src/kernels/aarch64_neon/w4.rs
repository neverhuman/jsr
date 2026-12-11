//! NEON W4 GEMM (v6 W1): each 64-byte block (16 channels x 8 columns) is unpacked in
//! registers to the odd int8 codes `q = 2u - 15` and multiplied with `sdot` (ARMv8.2 dot
//! product), four columns per instruction. The integer sums are exact and the epilogue is the
//! scalar one (`fma`), so the result equals `quant::w4::gemm_w4_scalar` bit for bit.
//! Without `dotprod` the caller uses the portable path. Safety model: see the parent module docs.

use std::arch::aarch64::*;

use super::super::NR;
use crate::quant::PackedW4;

pub(crate) fn gemm_w4(
    w: &PackedW4,
    a: &[i8],
    sa: &[f32],
    ca: &[f32],
    rows: usize,
    out: &mut [f32],
) -> bool {
    if super::int8::has_i8mm() && !w.mm4.is_empty() {
        super::w4_mm::gemm_w4_mm(w, a, sa, ca, rows, out);
        return true;
    }
    if !super::int8::has_dotprod() {
        return false;
    }
    assert!(w.data.len() == w.panels() * (w.kp / 8) * 64 && w.scale.len() == w.panels() * NR);
    assert!(a.len() >= rows * w.kp && out.len() >= rows * w.n);
    let mut r = 0;
    while r < rows {
        let m = (rows - r).min(4);
        let (ar, sr, cr) = (&a[r * w.kp..], &sa[r..], &ca[r..]);
        let o = &mut out[r * w.n..];
        // SAFETY: dotprod checked above; every pointer stays inside `w.data`, `a` and the
        // padded per-channel vectors, whose lengths are asserted above.
        unsafe {
            match m {
                1 => tile::<1>(w, ar, sr, cr, o),
                2 => tile::<2>(w, ar, sr, cr, o),
                3 => tile::<3>(w, ar, sr, cr, o),
                _ => tile::<4>(w, ar, sr, cr, o),
            }
        }
        r += m;
    }
    true
}

/// `acc += sdot(w, a)` (4 lanes x 4 int8 products); `vdotq_s32` is not yet stable.
#[inline(always)]
fn sdot(acc: &mut int32x4_t, w: int8x16_t, a: int8x16_t) {
    // SAFETY: only called from `tile`, which runs with `dotprod` enabled and detected;
    // register-only instruction, no memory access.
    unsafe {
        std::arch::asm!(
            "sdot {acc:v}.4s, {w:v}.16b, {a:v}.16b",
            acc = inout(vreg) *acc,
            w = in(vreg) w,
            a = in(vreg) a,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn tile<const M: usize>(w: &PackedW4, a: &[i8], sa: &[f32], ca: &[f32], out: &mut [f32]) {
    // SAFETY: see `gemm_w4`.
    unsafe {
        let (n, kp) = (w.n, w.kp);
        let nblk = kp / 8;
        let low = vdupq_n_u8(0x0F);
        let fifteen = vdupq_n_s8(15);
        for p in 0..w.panels() {
            let base = w.data.as_ptr().add(p * nblk * 64);
            // acc[m][c]: channels 4c .. 4c + 4 of the panel.
            let mut acc = [[vdupq_n_s32(0); 4]; M];
            for g in 0..nblk {
                let blk = base.add(g * 64);
                let mut qlo = [vdupq_n_s8(0); 4];
                let mut qhi = [vdupq_n_s8(0); 4];
                for c in 0..4 {
                    let v = vld1q_u8(blk.add(16 * c));
                    let ul = vreinterpretq_s8_u8(vandq_u8(v, low));
                    let uh = vreinterpretq_s8_u8(vshrq_n_u8::<4>(v));
                    qlo[c] = vsubq_s8(vshlq_n_s8::<1>(ul), fifteen);
                    qhi[c] = vsubq_s8(vshlq_n_s8::<1>(uh), fifteen);
                }
                for (m, acc_m) in acc.iter_mut().enumerate() {
                    let ap = a.as_ptr().add(m * kp + 8 * g);
                    let alo = vreinterpretq_s8_s32(vdupq_n_s32(std::ptr::read_unaligned(
                        ap.cast::<i32>(),
                    )));
                    let ahi = vreinterpretq_s8_s32(vdupq_n_s32(std::ptr::read_unaligned(
                        ap.add(4).cast::<i32>(),
                    )));
                    for (acc_c, (&ql, &qh)) in acc_m.iter_mut().zip(qlo.iter().zip(&qhi)) {
                        sdot(acc_c, ql, alo);
                        sdot(acc_c, qh, ahi);
                    }
                }
            }
            let col = p * NR;
            let ncols = NR.min(n - col);
            for (m, acc_m) in acc.iter().enumerate() {
                let sv = vdupq_n_f32(sa[m]);
                let cv = vdupq_n_f32(ca[m]);
                let mut tmp = [0f32; 16];
                for (c, &acc_c) in acc_m.iter().enumerate() {
                    let o = col + 4 * c;
                    let s = vmulq_f32(sv, vld1q_f32(w.scale.as_ptr().add(o)));
                    let b = vfmaq_f32(
                        vld1q_f32(w.bias.as_ptr().add(o)),
                        cv,
                        vld1q_f32(w.wsum.as_ptr().add(o)),
                    );
                    let y = vfmaq_f32(b, vcvtq_f32_s32(acc_c), s);
                    vst1q_f32(tmp.as_mut_ptr().add(4 * c), y);
                }
                out[m * n + col..m * n + col + ncols].copy_from_slice(&tmp[..ncols]);
            }
        }
    }
}
