//! Multi-panel small-M (`M = 1, 2`) aarch64 NEON INT8 GEMM tiles (`sdot` and `smmla`).
//!
//! Apple M-series P-cores issue up to 4× 128-bit NEON ops/cycle with ~3-cycle `sdot`/`smmla`
//! latency, requiring >= 12 independent accumulators to saturate the execution pipes.
//! Single-panel `M = 1` (4 `sdot` or 8 half-empty `smmla` accumulators) and `M = 2` (8
//! accumulators) leave execution units under-utilised and reload activations once per panel.
//! Tiling `P = 4` panels for `M = 1` (`sdot`, 16 accumulators, 0 wasted zero-row ops) and
//! `P = 2` panels for `M = 2` (`smmla` or `sdot`, 16 accumulators) saturates all 4 pipes while
//! preserving 0-ULP bit-exact parity with `scalar::gemm_i8_panels`.

use std::arch::aarch64::*;

use super::super::NR;
use super::int8::Epilogue;
use crate::quant::PackedI8;

/// Multi-panel `M = 1` int8 GEMM over panels `p0..p1` using `sdot` (4 panels, then 2, then 1).
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_m1_sdot(
    w: &PackedI8,
    a: &[i8],
    sa: f32,
    ca: f32,
    out: &mut [f32],
    p0: usize,
    p1: usize,
) {
    let mut p = p0;
    let col0 = p0 * NR;
    while p + 4 <= p1 {
        tile_m1_sdot::<4>(w, a, sa, ca, out, p, col0);
        p += 4;
    }
    if p + 2 <= p1 {
        tile_m1_sdot::<2>(w, a, sa, ca, out, p, col0);
        p += 2;
    }
    if p < p1 {
        tile_m1_sdot::<1>(w, a, sa, ca, out, p, col0);
    }
}

/// `M = 1` across `P` consecutive weight panels (`4 * P` independent `int32x4_t` accumulators).
#[target_feature(enable = "dotprod")]
fn tile_m1_sdot<const P: usize>(
    w: &PackedI8,
    a: &[i8],
    sa: f32,
    ca: f32,
    out: &mut [f32],
    ps: usize,
    col0: usize,
) {
    let (n, kp) = (w.n, w.kp);
    let stride = kp * NR;
    assert!(kp.is_multiple_of(4) && a.len() >= kp && ps + P <= w.panels());
    let mut acc = [[vdupq_n_s32(0); 4]; P];
    let groups = kp / 4;
    // SAFETY: ps * stride <= w.data.len() (asserted).
    let base_w = unsafe { w.data.as_ptr().add(ps * stride) };
    for g in 0..groups {
        // SAFETY: 4 * g + 4 <= kp <= a.len() (asserted).
        let a4 = unsafe { std::ptr::read_unaligned(a.as_ptr().add(4 * g).cast::<i32>()) };
        let av = vreinterpretq_s8_s32(vdupq_n_s32(a4));
        for (q, acc_q) in acc.iter_mut().enumerate() {
            // SAFETY: ps + q < w.panels() and g * 64 + 64 <= stride.
            unsafe {
                let ptr = base_w.add(q * stride + g * 64);
                if g + 2 < groups {
                    let pf = ptr.add(128);
                    std::arch::asm!(
                        "prfm pldl1keep, [{p}]",
                        p = in(reg) pf,
                        options(nostack, preserves_flags)
                    );
                }
                let wv = [
                    vld1q_s8(ptr),
                    vld1q_s8(ptr.add(16)),
                    vld1q_s8(ptr.add(32)),
                    vld1q_s8(ptr.add(48)),
                ];
                for (ac, wreg) in acc_q.iter_mut().zip(wv) {
                    std::arch::asm!(
                        "sdot {acc:v}.4s, {w:v}.16b, {a:v}.16b",
                        acc = inout(vreg) *ac,
                        w = in(vreg) wreg,
                        a = in(vreg) av,
                        options(pure, nomem, nostack, preserves_flags)
                    );
                }
            }
        }
    }
    let sa_s = [sa];
    let ca_s = [ca];
    for (q, acc_q) in acc.iter().enumerate() {
        let p = ps + q;
        let ncols = NR.min(n - p * NR);
        Epilogue::for_panel(w, p).store(
            std::slice::from_ref(acc_q),
            &sa_s,
            &ca_s,
            &mut out[p * NR - col0..],
            ncols,
            ncols,
        );
    }
}

/// Multi-panel `M = 2` int8 GEMM over panels `p0..p1` using `sdot` (`P = 2` -> 16 accumulators).
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_m2_sdot(
    w: &PackedI8,
    a: &[i8],
    sa: &[f32],
    ca: &[f32],
    out: &mut [f32],
    p0: usize,
    p1: usize,
    ldo: usize,
) {
    let mut p = p0;
    let col0 = p0 * NR;
    while p + 2 <= p1 {
        tile_m2_sdot::<2>(w, a, sa, ca, out, p, col0, ldo);
        p += 2;
    }
    if p < p1 {
        tile_m2_sdot::<1>(w, a, sa, ca, out, p, col0, ldo);
    }
}

#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
fn tile_m2_sdot<const P: usize>(
    w: &PackedI8,
    a: &[i8],
    sa: &[f32],
    ca: &[f32],
    out: &mut [f32],
    ps: usize,
    col0: usize,
    ldo: usize,
) {
    let (n, kp) = (w.n, w.kp);
    let stride = kp * NR;
    assert!(kp.is_multiple_of(4) && a.len() >= 2 * kp && ps + P <= w.panels());
    let mut acc = [[[vdupq_n_s32(0); 4]; 2]; P];
    let groups = kp / 4;
    // SAFETY: ps * stride <= w.data.len() (asserted).
    let base_w = unsafe { w.data.as_ptr().add(ps * stride) };
    for g in 0..groups {
        // SAFETY: kp + 4 * g + 4 <= 2 * kp <= a.len() (asserted).
        let (a0, a1) = unsafe {
            (
                std::ptr::read_unaligned(a.as_ptr().add(4 * g).cast::<i32>()),
                std::ptr::read_unaligned(a.as_ptr().add(kp + 4 * g).cast::<i32>()),
            )
        };
        let av = [
            vreinterpretq_s8_s32(vdupq_n_s32(a0)),
            vreinterpretq_s8_s32(vdupq_n_s32(a1)),
        ];
        for (q, acc_q) in acc.iter_mut().enumerate() {
            // SAFETY: ps + q < w.panels() and g * 64 + 64 <= stride.
            unsafe {
                let ptr = base_w.add(q * stride + g * 64);
                if g + 2 < groups {
                    let pf = ptr.add(128);
                    std::arch::asm!(
                        "prfm pldl1keep, [{p}]",
                        p = in(reg) pf,
                        options(nostack, preserves_flags)
                    );
                }
                let wv = [
                    vld1q_s8(ptr),
                    vld1q_s8(ptr.add(16)),
                    vld1q_s8(ptr.add(32)),
                    vld1q_s8(ptr.add(48)),
                ];
                for (r, &avr) in av.iter().enumerate() {
                    for (ac, &wreg) in acc_q[r].iter_mut().zip(&wv) {
                        std::arch::asm!(
                            "sdot {acc:v}.4s, {w:v}.16b, {a:v}.16b",
                            acc = inout(vreg) *ac,
                            w = in(vreg) wreg,
                            a = in(vreg) avr,
                            options(pure, nomem, nostack, preserves_flags)
                        );
                    }
                }
            }
        }
    }
    for (q, acc_q) in acc.iter().enumerate() {
        let p = ps + q;
        let ncols = NR.min(n - p * NR);
        Epilogue::for_panel(w, p).store(acc_q, sa, ca, &mut out[p * NR - col0..], ldo, ncols);
    }
}

/// Multi-panel `M = 2` int8 GEMM over panels `p0..p1` using `smmla` (`P = 2` -> 16 accumulators).
#[target_feature(enable = "neon,i8mm")]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_m2_smmla(
    w: &PackedI8,
    a: &[i8],
    sa: &[f32],
    ca: &[f32],
    out: &mut [f32],
    p0: usize,
    p1: usize,
    ldo: usize,
) {
    let mut p = p0;
    let col0 = p0 * NR;
    while p + 2 <= p1 {
        tile_m2_smmla::<2>(w, a, sa, ca, out, p, col0, ldo);
        p += 2;
    }
    if p < p1 {
        tile_m2_smmla::<1>(w, a, sa, ca, out, p, col0, ldo);
    }
}

#[target_feature(enable = "neon,i8mm")]
#[allow(clippy::too_many_arguments)]
fn tile_m2_smmla<const P: usize>(
    w: &PackedI8,
    a: &[i8],
    sa: &[f32],
    ca: &[f32],
    out: &mut [f32],
    ps: usize,
    col0: usize,
    ldo: usize,
) {
    let (n, kp) = (w.n, w.kp);
    let stride = kp * NR;
    assert!(kp.is_multiple_of(8) && a.len() >= 2 * kp && ps + P <= w.panels());
    assert!(w.mm.len() >= (ps + P) * stride);
    let mut acc = [[vdupq_n_s32(0); 8]; P];
    let groups = kp / 8;
    // SAFETY: ps * stride <= w.mm.len() (asserted).
    let base_mm = unsafe { w.mm.as_ptr().add(ps * stride) };
    for g in 0..groups {
        // SAFETY: row 0 and row 1 span 8 bytes at 8*g inside `a` (asserted).
        let av = unsafe {
            let lo = vld1_s8(a.as_ptr().add(8 * g));
            let hi = vld1_s8(a.as_ptr().add(kp + 8 * g));
            vcombine_s8(lo, hi)
        };
        for (q, acc_q) in acc.iter_mut().enumerate() {
            // SAFETY: ps + q < w.panels() and g * 128 + 128 <= stride.
            unsafe {
                let ptr = base_mm.add(q * stride + g * 128);
                if g + 2 < groups {
                    let pf = ptr.add(256);
                    std::arch::asm!(
                        "prfm pldl1keep, [{p}]",
                        "prfm pldl1keep, [{p}, #64]",
                        p = in(reg) pf,
                        options(nostack, preserves_flags)
                    );
                }
                for (cp, ac) in acc_q.iter_mut().enumerate() {
                    let wreg = vld1q_s8(ptr.add(16 * cp));
                    std::arch::asm!(
                        "smmla {acc:v}.4s, {a:v}.16b, {w:v}.16b",
                        acc = inout(vreg) *ac,
                        a = in(vreg) av,
                        w = in(vreg) wreg,
                        options(pure, nomem, nostack, preserves_flags)
                    );
                }
            }
        }
    }
    for (q, acc_q) in acc.iter().enumerate() {
        let mut rows2 = [[vdupq_n_s32(0); 4]; 2];
        for cb in 0..4 {
            let x = vreinterpretq_s64_s32(acc_q[2 * cb]);
            let y = vreinterpretq_s64_s32(acc_q[2 * cb + 1]);
            rows2[0][cb] = vreinterpretq_s32_s64(vzip1q_s64(x, y));
            rows2[1][cb] = vreinterpretq_s32_s64(vzip2q_s64(x, y));
        }
        let p = ps + q;
        let ncols = NR.min(n - p * NR);
        Epilogue::for_panel(w, p).store(&rows2, sa, ca, &mut out[p * NR - col0..], ldo, ncols);
    }
}
