//! aarch64 NEON kernels (Apple M-series and other ARMv8 cores).
//!
//! # Safety model
//! NEON (ASIMD) is part of the aarch64 baseline, so these functions need no run-time check;
//! `unsafe` blocks only perform loads and stores inside slices whose lengths are asserted
//! before the first pointer is formed. The optional `sdot` path (int8 module) runs only after
//! `is_aarch64_feature_detected!("dotprod")`.
//!
//! # Arithmetic
//! Every kernel reproduces the x86 AVX2 kernel's exact sequence of roundings (eight-lane
//! accumulators are two four-lane halves; horizontal sums use the same tree), so fp32
//! results, int8 codes and transcripts are bit-identical across the two ISAs.

use std::arch::aarch64::*;

use super::scalar;
use super::{PackedF32, NR};

mod attention;
mod int8;
mod lanes8;
mod ops_fast;
mod small_m;
mod smmla;
#[cfg(test)]
mod tests;
mod w4;
mod w4_mm;

use lanes8::{exp8, V8};

pub(crate) use attention::{attention_scores, attention_values};
pub(crate) use int8::{gemm_i8_panels, has_i8mm, quantize_row};
pub(crate) use ops_fast::{depthwise_conv_frame, rope_pair, stem_c1_pos};
pub(crate) use w4::gemm_w4;

/// Rows per fp32 GEMM register tile.
const MR: usize = 4;

#[inline(always)]
fn neg8(x: V8) -> V8 {
    // SAFETY: register-only NEON ops.
    unsafe { V8(vnegq_f32(x.0), vnegq_f32(x.1)) }
}

pub(crate) fn gemm_f32(w: &PackedF32, x: &[f32], rows: usize, out: &mut [f32]) {
    let (n, k) = (w.n, w.k);
    assert!(x.len() >= rows * k && out.len() >= rows * n);
    assert!(w.data.len() == w.panels() * k * NR && w.bias.len() == w.panels() * NR);
    for p in 0..w.panels() {
        let panel = w.panel(p);
        let bias = &w.bias[p * NR..(p + 1) * NR];
        let ncols = NR.min(n - p * NR);
        let mut r = 0;
        while r < rows {
            let m = (rows - r).min(MR);
            let xs = &x[r * k..(r + m) * k];
            let os = &mut out[r * n + p * NR..];
            match m {
                4 => tile_f32::<4>(xs, k, panel, bias, os, n, ncols),
                3 => tile_f32::<3>(xs, k, panel, bias, os, n, ncols),
                2 => tile_f32::<2>(xs, k, panel, bias, os, n, ncols),
                _ => tile_f32::<1>(xs, k, panel, bias, os, n, ncols),
            }
            r += m;
        }
    }
}

/// `M` rows x 16 columns: per output one FMA chain over k ascending, starting at the bias.
fn tile_f32<const M: usize>(
    x: &[f32],
    k: usize,
    panel: &[f32],
    bias: &[f32],
    out: &mut [f32],
    ldo: usize,
    ncols: usize,
) {
    assert!(x.len() >= M * k && panel.len() >= k * NR && bias.len() >= NR);
    assert!(ncols <= NR && out.len() >= (M - 1) * ldo + ncols);
    // SAFETY: bias.len() >= 16 (asserted).
    let b = unsafe {
        [
            vld1q_f32(bias.as_ptr()),
            vld1q_f32(bias.as_ptr().add(4)),
            vld1q_f32(bias.as_ptr().add(8)),
            vld1q_f32(bias.as_ptr().add(12)),
        ]
    };
    let mut acc = [b; M];
    for kk in 0..k {
        // SAFETY: kk * 16 + 16 <= k * 16 <= panel.len() (asserted).
        let w = unsafe {
            let p = panel.as_ptr().add(kk * NR);
            [
                vld1q_f32(p),
                vld1q_f32(p.add(4)),
                vld1q_f32(p.add(8)),
                vld1q_f32(p.add(12)),
            ]
        };
        for (m, a) in acc.iter_mut().enumerate() {
            // SAFETY: register-only NEON ops; x index m * k + kk < M * k <= x.len().
            unsafe {
                let xv = vdupq_n_f32(x[m * k + kk]);
                for (av, wv) in a.iter_mut().zip(w) {
                    *av = vfmaq_f32(*av, xv, wv);
                }
            }
        }
    }
    if ncols == NR {
        for (m, a) in acc.iter().enumerate() {
            // SAFETY: m * ldo + 16 <= (M - 1) * ldo + NR <= out.len() (asserted).
            unsafe {
                let dst = out.as_mut_ptr().add(m * ldo);
                for (c, av) in a.iter().enumerate() {
                    vst1q_f32(dst.add(4 * c), *av);
                }
            }
        }
        return;
    }
    for (m, a) in acc.iter().enumerate() {
        let mut tmp = [0.0f32; NR];
        for (c, av) in a.iter().enumerate() {
            // SAFETY: tmp holds 16 floats; c * 4 + 4 <= 16.
            unsafe { vst1q_f32(tmp.as_mut_ptr().add(4 * c), *av) };
        }
        out[m * ldo..m * ldo + ncols].copy_from_slice(&tmp[..ncols]);
    }
}

/// Lane `l` accumulates elements `8 j + l` (as `scalar::sum_exp_shifted`), then the shared
/// reduction; identical sums to the scalar and AVX2 versions.
pub(crate) fn sum_exp_shifted(x: &[f32], shift: f32) -> f32 {
    let s = V8::splat(shift);
    let mut acc = V8::splat(0.0);
    let main = x.len() - x.len() % 8;
    let mut i = 0;
    while i < main {
        acc = acc.add(exp8(V8::load(x, i).sub(s)));
        i += 8;
    }
    let mut lanes = [0.0f32; 8];
    acc.store(&mut lanes, 0);
    for (j, &v) in x[main..].iter().enumerate() {
        lanes[j] += scalar::exp_approx(v - shift);
    }
    scalar::reduce8(&lanes)
}

pub(crate) fn silu_inplace(x: &mut [f32]) {
    let one = V8::splat(1.0);
    let main = x.len() - x.len() % 8;
    let mut i = 0;
    while i < main {
        let v = V8::load(x, i);
        v.div(one.add(exp8(neg8(v)))).store(x, i);
        i += 8;
    }
    scalar::silu_inplace(&mut x[main..]);
}

pub(crate) fn glu(a: &[f32], d: usize, out: &mut [f32]) {
    let one = V8::splat(1.0);
    let main = d - d % 8;
    for (ar, or) in a.chunks_exact(2 * d).zip(out.chunks_exact_mut(d)) {
        let mut c = 0;
        while c < main {
            let v = V8::load(ar, c);
            let g = V8::load(ar, d + c);
            let s = one.div(one.add(exp8(neg8(g))));
            v.mul(s).store(or, c);
            c += 8;
        }
        for c in main..d {
            or[c] = ar[c] * scalar::sigmoid(ar[d + c]);
        }
    }
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let main = n - n % 16;
    let (mut s0, mut s1) = (V8::zero(), V8::zero());
    let mut i = 0;
    while i < main {
        s0 = V8::load(a, i).fma(V8::load(b, i), s0);
        s1 = V8::load(a, i + 8).fma(V8::load(b, i + 8), s1);
        i += 16;
    }
    s0.add(s1).hsum() + scalar::dot(&a[main..], &b[main..])
}

pub(crate) fn axpy(alpha: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len());
    let n = x.len();
    let main = n - n % 8;
    let av = V8::splat(alpha);
    let mut i = 0;
    while i < main {
        av.fma(V8::load(x, i), V8::load(y, i)).store(y, i);
        i += 8;
    }
    scalar::axpy(alpha, &x[main..], &mut y[main..]);
}

pub(crate) fn mul_add_exact(dst: &mut [f32], src: &[f32], w: &[f32]) {
    assert!(dst.len() == src.len() && dst.len() == w.len());
    let n = dst.len();
    let main = n - n % 8;
    let mut i = 0;
    while i < main {
        let r = V8::load(dst, i).add(V8::load(w, i).mul(V8::load(src, i)));
        r.store(dst, i);
        i += 8;
    }
    for ((d, &s), &wv) in dst[main..].iter_mut().zip(&src[main..]).zip(&w[main..]) {
        *d += wv * s;
    }
}

pub(crate) fn layer_norm(x: &[f32], d: usize, g: &[f32], b: &[f32], out: &mut [f32]) {
    if !d.is_multiple_of(8) {
        scalar::layer_norm(x, d, g, b, out);
        return;
    }
    assert!(g.len() == d && b.len() == d && x.len() == out.len());
    for (xr, or) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        let mut s = V8::zero();
        for i in (0..d).step_by(8) {
            s = s.add(V8::load(xr, i));
        }
        let mean = s.hsum() / d as f32;
        let mv = V8::splat(mean);
        let mut q = V8::zero();
        for i in (0..d).step_by(8) {
            let c = V8::load(xr, i).sub(mv);
            q = c.fma(c, q);
        }
        let inv = V8::splat(1.0 / (q.hsum() / d as f32 + 1e-5).sqrt());
        for i in (0..d).step_by(8) {
            let c = V8::load(xr, i).sub(mv);
            c.mul(inv).fma(V8::load(g, i), V8::load(b, i)).store(or, i);
        }
    }
}

fn finish_range_neon(
    lo0: float32x4_t,
    lo1: float32x4_t,
    hi0: float32x4_t,
    hi1: float32x4_t,
    tail: &[f32],
) -> (f32, f32) {
    // ARM64 `fmin` / `fmax` / `fminv` / `fmaxv` propagate NaN natively, and `scalar::row_params`
    // rejects non-finite (`NaN` / `±Inf`) bounds, so no separate `bad` vector is needed.
    // SAFETY: register-only NEON ops.
    let (l4, h4) = unsafe {
        (
            vminvq_f32(vminq_f32(lo0, lo1)),
            vmaxvq_f32(vmaxq_f32(hi0, hi1)),
        )
    };
    let (tl, th) = scalar::row_range(tail);
    if l4.is_nan() || h4.is_nan() || tl.is_nan() {
        return (f32::NAN, f32::NAN);
    }
    (l4.min(tl), h4.max(th))
}

#[allow(clippy::too_many_arguments)]
fn finish_norm_quantize_neon<const APPLY_SILU: bool>(
    xr: &[f32],
    mean: f32,
    g: &[f32],
    b: &[f32],
    ln: &mut [f32],
    out: &mut [i8],
    qmax: f32,
) -> (f32, f32) {
    let d = xr.len();
    let mv = V8::splat(mean);
    let mut q = V8::zero();
    for i in (0..d).step_by(8) {
        let c = V8::load(xr, i).sub(mv);
        q = c.fma(c, q);
    }
    let inv = V8::splat(1.0 / (q.hsum() / d as f32 + 1e-5).sqrt());
    let one = V8::splat(1.0);
    // SAFETY: register-only NEON splats.
    let (mut lo0, mut lo1, mut hi0, mut hi1) = unsafe {
        let inf = vdupq_n_f32(f32::INFINITY);
        let ninf = vdupq_n_f32(f32::NEG_INFINITY);
        (inf, inf, ninf, ninf)
    };
    for i in (0..d).step_by(8) {
        let c = V8::load(xr, i).sub(mv);
        let mut y = c.mul(inv).fma(V8::load(g, i), V8::load(b, i));
        if APPLY_SILU {
            y = y.div(one.add(exp8(neg8(y))));
        }
        y.store(ln, i);
        // SAFETY: register-only NEON ops.
        unsafe {
            lo0 = vminq_f32(lo0, y.0);
            lo1 = vminq_f32(lo1, y.1);
            hi0 = vmaxq_f32(hi0, y.0);
            hi1 = vmaxq_f32(hi1, y.1);
        }
    }
    let (lo_s, hi_s) = finish_range_neon(lo0, lo1, hi0, hi1, &[]);
    int8::quantize_from_range(ln, lo_s, hi_s, out, qmax)
}

pub(crate) fn norm_quantize_row(
    xr: &[f32],
    g: &[f32],
    b: &[f32],
    ln: &mut [f32],
    out: &mut [i8],
    qmax: f32,
) -> (f32, f32) {
    let d = xr.len();
    assert!(g.len() == d && b.len() == d && ln.len() == d && out.len() == d);
    if !d.is_multiple_of(8) {
        scalar::layer_norm(xr, d, g, b, ln);
        return int8::quantize_row(ln, out, qmax);
    }
    let mut s = V8::zero();
    for i in (0..d).step_by(8) {
        s = s.add(V8::load(xr, i));
    }
    let mean = s.hsum() / d as f32;
    finish_norm_quantize_neon::<false>(xr, mean, g, b, ln, out, qmax)
}

pub(crate) fn norm_silu_quantize_row(
    xr: &[f32],
    g: &[f32],
    b: &[f32],
    ln: &mut [f32],
    out: &mut [i8],
    qmax: f32,
) -> (f32, f32) {
    let d = xr.len();
    assert!(g.len() == d && b.len() == d && ln.len() == d && out.len() == d);
    if !d.is_multiple_of(8) {
        scalar::layer_norm(xr, d, g, b, ln);
        scalar::silu_inplace(ln);
        return int8::quantize_row(ln, out, qmax);
    }
    let mut s = V8::zero();
    for i in (0..d).step_by(8) {
        s = s.add(V8::load(xr, i));
    }
    let mean = s.hsum() / d as f32;
    finish_norm_quantize_neon::<true>(xr, mean, g, b, ln, out, qmax)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn add_norm_quantize_row(
    xr: &mut [f32],
    yr: &[f32],
    alpha: f32,
    g: &[f32],
    b: &[f32],
    ln: &mut [f32],
    out: &mut [i8],
    qmax: f32,
) -> (f32, f32) {
    let d = xr.len();
    assert!(yr.len() == d && g.len() == d && b.len() == d && ln.len() == d && out.len() == d);
    if !d.is_multiple_of(8) {
        scalar::axpy(alpha, yr, xr);
        scalar::layer_norm(xr, d, g, b, ln);
        return int8::quantize_row(ln, out, qmax);
    }
    let av = V8::splat(alpha);
    let mut s = V8::zero();
    for i in (0..d).step_by(8) {
        let r = av.fma(V8::load(yr, i), V8::load(xr, i));
        r.store(xr, i);
        s = s.add(r);
    }
    let mean = s.hsum() / d as f32;
    finish_norm_quantize_neon::<false>(xr, mean, g, b, ln, out, qmax)
}

pub(crate) fn silu_quantize_row(xr: &mut [f32], out: &mut [i8], qmax: f32) -> (f32, f32) {
    let n = xr.len();
    assert_eq!(n, out.len());
    let one = V8::splat(1.0);
    // SAFETY: register-only NEON splats.
    let (mut lo0, mut lo1, mut hi0, mut hi1) = unsafe {
        let inf = vdupq_n_f32(f32::INFINITY);
        let ninf = vdupq_n_f32(f32::NEG_INFINITY);
        (inf, inf, ninf, ninf)
    };
    let main = n - n % 8;
    let mut i = 0;
    while i < main {
        let v = V8::load(xr, i);
        let y = v.div(one.add(exp8(neg8(v))));
        y.store(xr, i);
        // SAFETY: register-only NEON ops.
        unsafe {
            lo0 = vminq_f32(lo0, y.0);
            lo1 = vminq_f32(lo1, y.1);
            hi0 = vmaxq_f32(hi0, y.0);
            hi1 = vmaxq_f32(hi1, y.1);
        }
        i += 8;
    }
    scalar::silu_inplace(&mut xr[main..]);
    let (lo_s, hi_s) = finish_range_neon(lo0, lo1, hi0, hi1, &xr[main..]);
    int8::quantize_from_range(xr, lo_s, hi_s, out, qmax)
}
