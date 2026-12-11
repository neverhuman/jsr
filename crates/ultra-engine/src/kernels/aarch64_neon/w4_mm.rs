//! i8mm W4 GEMM on the [`PackedW4::mm4`] layout (aarch64 ARMv8.6 `usmmla` / `usdot`).
//!
//! The nibbles `u` are the unsigned operand as stored: `v & 0x0F` gives columns `16h..16h+8`
//! and `v >> 4` gives `16h+8..16h+16`, one instruction each, with no conversion to `2u - 15`.
//! The exact integer `sum a q = 2 * sum a u - 15 * sum a` is formed per row before the scalar
//! epilogue (`fma` in the same order as `gemm_w4_scalar`), so the result is bit-identical to
//! the scalar path, the `sdot` path and the int8 oracle. Products are at most 15 * 128, and
//! sums over K <= MAX_K stay far inside i32.
//!
//! - `M = 1`: `usdot` (4 lanes x 4 products) on an activation vector holding the same 8
//!   columns twice; lanes pair up per output channel and are folded by `addp` at the end.
//! - `M >= 2`: `usmmla` (a 2-channel x 8-column weight block times a 2-row x 8-column
//!   activation block into a 2 x 2 int32 tile), 2 row pairs x 8 channel pairs per tile.
//!
//! Safety model: see the parent module docs.

use std::arch::aarch64::*;

use super::super::NR;
use crate::quant::PackedW4;

/// `acc += usmmla(w (unsigned), a (signed))`: lanes (c0,r0), (c0,r1), (c1,r0), (c1,r1).
#[inline(always)]
fn usmmla(acc: &mut int32x4_t, w: uint8x16_t, a: int8x16_t) {
    // SAFETY: only called under `target_feature(enable = "i8mm")` after runtime detection;
    // register-only instruction, no memory access.
    unsafe {
        std::arch::asm!(
            "usmmla {acc:v}.4s, {w:v}.16b, {a:v}.16b",
            acc = inout(vreg) *acc,
            w = in(vreg) w,
            a = in(vreg) a,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
}

/// `acc += usdot(w (unsigned), a (signed))`, 4 lanes x 4 products.
#[inline(always)]
fn usdot(acc: &mut int32x4_t, w: uint8x16_t, a: int8x16_t) {
    // SAFETY: as for `usmmla`.
    unsafe {
        std::arch::asm!(
            "usdot {acc:v}.4s, {w:v}.16b, {a:v}.16b",
            acc = inout(vreg) *acc,
            w = in(vreg) w,
            a = in(vreg) a,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
}

/// W4 GEMM through `mm4`. The caller has checked i8mm and a non-empty `mm4`.
pub(super) fn gemm_w4_mm(
    w: &PackedW4,
    a: &[i8],
    sa: &[f32],
    ca: &[f32],
    rows: usize,
    out: &mut [f32],
) {
    let kp = w.kp;
    assert!(kp.is_multiple_of(16) && w.mm4.len() == w.panels() * (kp / 16) * 128);
    assert!(w.scale.len() == w.panels() * NR && w.wsum.len() == w.scale.len());
    assert!(a.len() >= rows * kp && out.len() >= rows * w.n && sa.len() >= rows);
    assert!(ca.len() >= rows);
    let mut r = 0;
    while r < rows {
        let left = rows - r;
        let m = left.min(4);
        let (ar, sr, cr) = (&a[r * kp..], &sa[r..], &ca[r..]);
        let o = &mut out[r * w.n..];
        // SAFETY: i8mm checked by the caller; all reads stay inside `mm4` (asserted size),
        // the `m` activation rows of `ar` and the padded per-channel vectors.
        unsafe {
            match m {
                1 => tile_m1(w, ar, sr[0], cr[0], o),
                2 => tile_mm::<1, 8>(w, ar, 2, sr, cr, o),
                _ => tile_mm::<2, 8>(w, ar, m, sr, cr, o),
            }
        }
        r += m;
    }
}

/// The int8 epilogue for 4 channels at `col` (same operation order as the scalar path).
#[inline(always)]
unsafe fn epilogue4(w: &PackedW4, col: usize, acc: int32x4_t, sa: f32, ca: f32) -> float32x4_t {
    // SAFETY: col + 4 <= panels * NR = scale.len() = wsum.len() = bias.len().
    unsafe {
        let s = vmulq_f32(vdupq_n_f32(sa), vld1q_f32(w.scale.as_ptr().add(col)));
        let b = vfmaq_f32(
            vld1q_f32(w.bias.as_ptr().add(col)),
            vdupq_n_f32(ca),
            vld1q_f32(w.wsum.as_ptr().add(col)),
        );
        vfmaq_f32(b, vcvtq_f32_s32(acc), s)
    }
}

fn row_sum(a: &[i8]) -> i32 {
    a.iter().map(|&v| i32::from(v)).sum()
}

#[target_feature(enable = "neon,i8mm")]
unsafe fn tile_m1(w: &PackedW4, a: &[i8], sa: f32, ca: f32, out: &mut [f32]) {
    // SAFETY: see `gemm_w4_mm`.
    unsafe {
        let (n, kp) = (w.n, w.kp);
        let nh = kp / 16;
        let low = vdupq_n_u8(0x0F);
        let asum = vdupq_n_s32(15 * row_sum(&a[..kp]));
        for p in 0..w.panels() {
            let base = w.mm4.as_ptr().add(p * nh * 128);
            let mut acc_lo = [vdupq_n_s32(0); 8];
            let mut acc_hi = [vdupq_n_s32(0); 8];
            for h in 0..nh {
                let ap = a.as_ptr().add(16 * h);
                let alo = vcombine_s8(vld1_s8(ap), vld1_s8(ap));
                let ahi = vcombine_s8(vld1_s8(ap.add(8)), vld1_s8(ap.add(8)));
                let blk = base.add(h * 128);
                for cp in 0..8 {
                    let v = vld1q_u8(blk.add(16 * cp));
                    usdot(&mut acc_lo[cp], vandq_u8(v, low), alo);
                    usdot(&mut acc_hi[cp], vshrq_n_u8::<4>(v), ahi);
                }
            }
            let col = p * NR;
            let mut tmp = [0f32; 16];
            for cb in 0..4 {
                let x = vaddq_s32(acc_lo[2 * cb], acc_hi[2 * cb]);
                let y = vaddq_s32(acc_lo[2 * cb + 1], acc_hi[2 * cb + 1]);
                // Lanes (c,k0-3), (c,k4-7) per channel -> one sum per channel, 4 channels.
                let u = vpaddq_s32(x, y);
                let q = vsubq_s32(vshlq_n_s32::<1>(u), asum);
                vst1q_f32(
                    tmp.as_mut_ptr().add(4 * cb),
                    epilogue4(w, col + 4 * cb, q, sa, ca),
                );
            }
            let ncols = NR.min(n - col);
            out[col..col + ncols].copy_from_slice(&tmp[..ncols]);
        }
    }
}

/// `m` rows (`2 P - 1 <= m <= 2 P`) through `P` row pairs of `usmmla`, `C` channel pairs
/// per pass over K (`P * C <= 16` accumulators). An 8-row `P = 4, C = 4` tile measured no
/// better on M3 Ultra (0.75-0.80x of int8 `smmla` at M = 8, 16): at M >= 4 the W4 path is
/// ALU-bound by its 2 unpack ops per weight vector, so routing sends M >= 3 to int8.
#[target_feature(enable = "neon,i8mm")]
unsafe fn tile_mm<const P: usize, const C: usize>(
    w: &PackedW4,
    a: &[i8],
    m: usize,
    sa: &[f32],
    ca: &[f32],
    out: &mut [f32],
) {
    // SAFETY: see `gemm_w4_mm`.
    unsafe {
        let (n, kp) = (w.n, w.kp);
        let nh = kp / 16;
        let low = vdupq_n_u8(0x0F);
        let zero8 = vdup_n_s8(0);
        let mut asum = [0i32; 4];
        for (r, s) in asum.iter_mut().enumerate().take(m) {
            *s = 15 * row_sum(&a[r * kp..(r + 1) * kp]);
        }
        for p in 0..w.panels() {
            let base = w.mm4.as_ptr().add(p * nh * 128);
            let col = p * NR;
            let ncols = NR.min(n - col);
            for c0 in (0..8).step_by(C) {
                let mut acc = [[vdupq_n_s32(0); C]; P];
                for h in 0..nh {
                    let mut alo = [vdupq_n_s8(0); P];
                    let mut ahi = [vdupq_n_s8(0); P];
                    for rp in 0..P {
                        let (r0, r1) = (2 * rp, 2 * rp + 1);
                        let p0 = a.as_ptr().add(r0 * kp + 16 * h);
                        let (l1, h1) = if r1 < m {
                            let p1 = a.as_ptr().add(r1 * kp + 16 * h);
                            (vld1_s8(p1), vld1_s8(p1.add(8)))
                        } else {
                            (zero8, zero8)
                        };
                        alo[rp] = vcombine_s8(vld1_s8(p0), l1);
                        ahi[rp] = vcombine_s8(vld1_s8(p0.add(8)), h1);
                    }
                    let blk = base.add(h * 128 + 16 * c0);
                    for c in 0..C {
                        let v = vld1q_u8(blk.add(16 * c));
                        let (vl, vh) = (vandq_u8(v, low), vshrq_n_u8::<4>(v));
                        for (acc_rp, (&al, &ah)) in acc.iter_mut().zip(alo.iter().zip(&ahi)) {
                            usmmla(&mut acc_rp[c], vl, al);
                            usmmla(&mut acc_rp[c], vh, ah);
                        }
                    }
                }
                // Channel pairs c0 .. c0 + C cover channels 2 c0 .. 2 (c0 + C): C / 2 blocks of 4.
                for (rp, acc_rp) in acc.iter().enumerate() {
                    for half in 0..2 {
                        let r = 2 * rp + half;
                        if r >= m {
                            break;
                        }
                        let sub = vdupq_n_s32(asum[r]);
                        for cb in 0..C / 2 {
                            let (x, y) = (acc_rp[2 * cb], acc_rp[2 * cb + 1]);
                            // Lanes (c0,r0),(c0,r1),(c1,r0),(c1,r1): even lanes are row r0.
                            let u = if half == 0 {
                                vuzp1q_s32(x, y)
                            } else {
                                vuzp2q_s32(x, y)
                            };
                            let q = vsubq_s32(vshlq_n_s32::<1>(u), sub);
                            let ch = 2 * c0 + 4 * cb;
                            let yv = epilogue4(w, col + ch, q, sa[r], ca[r]);
                            let mut t = [0f32; 4];
                            vst1q_f32(t.as_mut_ptr(), yv);
                            let take = ncols.saturating_sub(ch).min(4);
                            out[r * n + col + ch..r * n + col + ch + take]
                                .copy_from_slice(&t[..take]);
                        }
                    }
                }
            }
        }
    }
}
