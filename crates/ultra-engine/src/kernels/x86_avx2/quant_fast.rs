//! Fast AVX2 per-row int8 activation quantisation producing both `a: [i8]` and `a_abs: [u8]`
//! in a single pass, eliminating `vpabsb` from the inner INT8 GEMM loop.
//!
//! Arithmetic is 100% bit-exact with `scalar::quantize_row_q` and `int8::quantize_row`.

use std::arch::x86_64::*;

use super::super::scalar;
use super::{exp8, hsum, neg8};

pub(crate) fn quantize_row_with_abs(
    x: &[f32],
    out: &mut [i8],
    out_abs: &mut [u8],
    qmax: f32,
) -> (f32, f32) {
    // SAFETY: reached only after Isa::Avx2Fma.is_available() (module docs).
    unsafe { quantize_row_with_abs_avx2(x, out, out_abs, qmax) }
}

/// Fused single-row LayerNorm + centered int8 quantization (0-ULP bit-identical to
/// `layer_norm` followed by `quantize_row_q` / `quantize_row_with_abs`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn norm_quantize_row(
    xr: &[f32],
    g: &[f32],
    b: &[f32],
    ln: &mut [f32],
    out: &mut [i8],
    out_abs: Option<&mut [u8]>,
    qmax: f32,
) -> (f32, f32) {
    // SAFETY: reached only after Isa::Avx2Fma.is_available() (module docs).
    unsafe { norm_quantize_row_avx2(xr, g, b, ln, out, out_abs, qmax) }
}

/// Fused single-row residual add (`xr += alpha * yr`) + LayerNorm + centered int8 quantization
/// (0-ULP bit-identical to `axpy` + `layer_norm` + `quantize_row_*`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_norm_quantize_row(
    xr: &mut [f32],
    yr: &[f32],
    alpha: f32,
    g: &[f32],
    b: &[f32],
    ln: &mut [f32],
    out: &mut [i8],
    out_abs: Option<&mut [u8]>,
    qmax: f32,
) -> (f32, f32) {
    // SAFETY: reached only after Isa::Avx2Fma.is_available() (module docs).
    unsafe { add_norm_quantize_row_avx2(xr, yr, alpha, g, b, ln, out, out_abs, qmax) }
}

/// Fused single-row in-place SiLU + centered int8 quantization (0-ULP bit-identical to
/// `silu_inplace` + `quantize_row_*`).
pub(crate) fn silu_quantize_row(
    xr: &mut [f32],
    out: &mut [i8],
    out_abs: Option<&mut [u8]>,
    qmax: f32,
) -> (f32, f32) {
    // SAFETY: reached only after Isa::Avx2Fma.is_available() (module docs).
    unsafe { silu_quantize_row_avx2(xr, out, out_abs, qmax) }
}

/// Fused single-row LayerNorm + SiLU + centered int8 quantization (0-ULP bit-identical to
/// `layer_norm` + `silu_inplace` + `quantize_row_*`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn norm_silu_quantize_row(
    xr: &[f32],
    g: &[f32],
    b: &[f32],
    ln: &mut [f32],
    out: &mut [i8],
    out_abs: Option<&mut [u8]>,
    qmax: f32,
) -> (f32, f32) {
    // SAFETY: reached only after Isa::Avx2Fma.is_available() (module docs).
    unsafe { norm_silu_quantize_row_avx2(xr, g, b, ln, out, out_abs, qmax) }
}

#[target_feature(enable = "avx2,fma")]
fn q8(x: &[f32], i: usize, c: __m256, iv: __m256, qm: i32) -> __m256i {
    debug_assert!(i + 8 <= x.len());
    // SAFETY: caller checks i + 32 <= x.len().
    let v = unsafe { _mm256_loadu_ps(x.as_ptr().add(i)) };
    let r = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(v, c), iv));
    _mm256_min_epi32(
        _mm256_max_epi32(r, _mm256_set1_epi32(-qm)),
        _mm256_set1_epi32(qm),
    )
}

#[target_feature(enable = "avx2,fma")]
fn reduce_range_avx2(lo: __m256, hi: __m256, bad: __m256, tail: &[f32]) -> (f32, f32, bool) {
    let mut b8 = [0.0f32; 8];
    // SAFETY: b8 holds 8 floats.
    unsafe { _mm256_storeu_ps(b8.as_mut_ptr(), bad) };
    if b8.iter().any(|v| v.is_nan()) {
        return (f32::NAN, f32::NAN, true);
    }
    let (mut l8, mut h8) = ([0.0f32; 8], [0.0f32; 8]);
    // SAFETY: both arrays hold 8 floats.
    unsafe {
        _mm256_storeu_ps(l8.as_mut_ptr(), lo);
        _mm256_storeu_ps(h8.as_mut_ptr(), hi);
    }
    let (tl, th) = scalar::row_range(tail);
    if tl.is_nan() {
        return (f32::NAN, f32::NAN, true);
    }
    let lo_s = l8.iter().fold(tl, |a, &v| a.min(v));
    let hi_s = h8.iter().fold(th, |a, &v| a.max(v));
    (lo_s, hi_s, false)
}

#[target_feature(enable = "avx2,fma")]
fn quantize_from_range_avx2(
    x: &[f32],
    lo_s: f32,
    hi_s: f32,
    has_nan: bool,
    out: &mut [i8],
    out_abs: Option<&mut [u8]>,
    qmax: f32,
) -> (f32, f32) {
    let n = x.len();
    assert_eq!(n, out.len());
    if has_nan {
        if let Some(oa) = out_abs {
            oa.fill(0);
        }
        return scalar::finish_row(x, out, f32::NAN, f32::NAN, qmax);
    }
    let Some((c, scale, inv)) = scalar::row_params(lo_s, hi_s, qmax) else {
        if let Some(oa) = out_abs {
            oa.fill(0);
        }
        return scalar::finish_row(x, out, lo_s, hi_s, qmax);
    };
    let qm = qmax as i32;
    let (cv, iv) = (_mm256_set1_ps(c), _mm256_set1_ps(inv));
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let main32 = n - n % 32;
    let mut i = 0;
    if let Some(oa) = out_abs {
        assert_eq!(n, oa.len());
        while i < main32 {
            let a = _mm256_packs_epi32(q8(x, i, cv, iv, qm), q8(x, i + 8, cv, iv, qm));
            let b = _mm256_packs_epi32(q8(x, i + 16, cv, iv, qm), q8(x, i + 24, cv, iv, qm));
            let p = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), perm);
            let pa = _mm256_abs_epi8(p);
            // SAFETY: i + 32 <= n = out.len() = oa.len().
            unsafe {
                _mm256_storeu_si256(out.as_mut_ptr().add(i).cast(), p);
                _mm256_storeu_si256(oa.as_mut_ptr().add(i).cast(), pa);
            }
            i += 32;
        }
        for ((o, oav), &v) in out[main32..]
            .iter_mut()
            .zip(&mut oa[main32..])
            .zip(&x[main32..])
        {
            let q = ((v - c) * inv).round_ties_even().clamp(-qmax, qmax) as i8;
            *o = q;
            *oav = q.unsigned_abs();
        }
    } else {
        while i < main32 {
            let a = _mm256_packs_epi32(q8(x, i, cv, iv, qm), q8(x, i + 8, cv, iv, qm));
            let b = _mm256_packs_epi32(q8(x, i + 16, cv, iv, qm), q8(x, i + 24, cv, iv, qm));
            let p = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), perm);
            // SAFETY: i + 32 <= n = out.len().
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(i).cast(), p) };
            i += 32;
        }
        for (o, &v) in out[main32..].iter_mut().zip(&x[main32..]) {
            *o = ((v - c) * inv).round_ties_even().clamp(-qmax, qmax) as i8;
        }
    }
    (scale, c)
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
fn finish_norm_quantize_avx2<const APPLY_SILU: bool>(
    xr: &[f32],
    mean: f32,
    g: &[f32],
    b: &[f32],
    ln: &mut [f32],
    out: &mut [i8],
    out_abs: Option<&mut [u8]>,
    qmax: f32,
) -> (f32, f32) {
    let d = xr.len();
    let mv = _mm256_set1_ps(mean);
    let mut q = _mm256_setzero_ps();
    for i in (0..d).step_by(8) {
        // SAFETY: i + 8 <= d = xr.len().
        let c = _mm256_sub_ps(unsafe { _mm256_loadu_ps(xr.as_ptr().add(i)) }, mv);
        q = _mm256_fmadd_ps(c, c, q);
    }
    let inv = _mm256_set1_ps(1.0 / (hsum(q) / d as f32 + 1e-5).sqrt());
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let (mut lo, mut hi, mut bad) = (
        _mm256_set1_ps(f32::INFINITY),
        _mm256_set1_ps(f32::NEG_INFINITY),
        zero,
    );
    for i in (0..d).step_by(8) {
        // SAFETY: i + 8 <= d for xr, g, b, and ln.
        unsafe {
            let c = _mm256_sub_ps(_mm256_loadu_ps(xr.as_ptr().add(i)), mv);
            let mut y = _mm256_fmadd_ps(
                _mm256_mul_ps(c, inv),
                _mm256_loadu_ps(g.as_ptr().add(i)),
                _mm256_loadu_ps(b.as_ptr().add(i)),
            );
            if APPLY_SILU {
                y = _mm256_div_ps(y, _mm256_add_ps(one, exp8(neg8(y))));
            }
            _mm256_storeu_ps(ln.as_mut_ptr().add(i), y);
            lo = _mm256_min_ps(lo, y);
            hi = _mm256_max_ps(hi, y);
            bad = _mm256_add_ps(bad, _mm256_mul_ps(y, zero));
        }
    }
    let (lo_s, hi_s, has_nan) = reduce_range_avx2(lo, hi, bad, &[]);
    quantize_from_range_avx2(ln, lo_s, hi_s, has_nan, out, out_abs, qmax)
}

#[target_feature(enable = "avx2,fma")]
fn norm_quantize_row_avx2(
    xr: &[f32],
    g: &[f32],
    b: &[f32],
    ln: &mut [f32],
    out: &mut [i8],
    out_abs: Option<&mut [u8]>,
    qmax: f32,
) -> (f32, f32) {
    let d = xr.len();
    assert!(g.len() == d && b.len() == d && ln.len() == d && out.len() == d);
    if !d.is_multiple_of(8) {
        scalar::layer_norm(xr, d, g, b, ln);
        let (lo_s, hi_s) = scalar::row_range(ln);
        return quantize_from_range_avx2(ln, lo_s, hi_s, lo_s.is_nan(), out, out_abs, qmax);
    }
    let mut s = _mm256_setzero_ps();
    for i in (0..d).step_by(8) {
        // SAFETY: i + 8 <= d = xr.len().
        s = _mm256_add_ps(s, unsafe { _mm256_loadu_ps(xr.as_ptr().add(i)) });
    }
    let mean = hsum(s) / d as f32;
    finish_norm_quantize_avx2::<false>(xr, mean, g, b, ln, out, out_abs, qmax)
}

#[target_feature(enable = "avx2,fma")]
fn norm_silu_quantize_row_avx2(
    xr: &[f32],
    g: &[f32],
    b: &[f32],
    ln: &mut [f32],
    out: &mut [i8],
    out_abs: Option<&mut [u8]>,
    qmax: f32,
) -> (f32, f32) {
    let d = xr.len();
    assert!(g.len() == d && b.len() == d && ln.len() == d && out.len() == d);
    if !d.is_multiple_of(8) {
        scalar::layer_norm(xr, d, g, b, ln);
        scalar::silu_inplace(ln);
        let (lo_s, hi_s) = scalar::row_range(ln);
        return quantize_from_range_avx2(ln, lo_s, hi_s, lo_s.is_nan(), out, out_abs, qmax);
    }
    let mut s = _mm256_setzero_ps();
    for i in (0..d).step_by(8) {
        // SAFETY: i + 8 <= d = xr.len().
        s = _mm256_add_ps(s, unsafe { _mm256_loadu_ps(xr.as_ptr().add(i)) });
    }
    let mean = hsum(s) / d as f32;
    finish_norm_quantize_avx2::<true>(xr, mean, g, b, ln, out, out_abs, qmax)
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
fn add_norm_quantize_row_avx2(
    xr: &mut [f32],
    yr: &[f32],
    alpha: f32,
    g: &[f32],
    b: &[f32],
    ln: &mut [f32],
    out: &mut [i8],
    out_abs: Option<&mut [u8]>,
    qmax: f32,
) -> (f32, f32) {
    let d = xr.len();
    assert!(yr.len() == d && g.len() == d && b.len() == d && ln.len() == d && out.len() == d);
    if !d.is_multiple_of(8) {
        scalar::axpy(alpha, yr, xr);
        scalar::layer_norm(xr, d, g, b, ln);
        let (lo_s, hi_s) = scalar::row_range(ln);
        return quantize_from_range_avx2(ln, lo_s, hi_s, lo_s.is_nan(), out, out_abs, qmax);
    }
    let av = _mm256_set1_ps(alpha);
    let mut s = _mm256_setzero_ps();
    for i in (0..d).step_by(8) {
        // SAFETY: i + 8 <= d = xr.len() = yr.len().
        unsafe {
            let r = _mm256_fmadd_ps(
                av,
                _mm256_loadu_ps(yr.as_ptr().add(i)),
                _mm256_loadu_ps(xr.as_ptr().add(i)),
            );
            _mm256_storeu_ps(xr.as_mut_ptr().add(i), r);
            s = _mm256_add_ps(s, r);
        }
    }
    let mean = hsum(s) / d as f32;
    finish_norm_quantize_avx2::<false>(xr, mean, g, b, ln, out, out_abs, qmax)
}

#[target_feature(enable = "avx2,fma")]
fn silu_quantize_row_avx2(
    xr: &mut [f32],
    out: &mut [i8],
    out_abs: Option<&mut [u8]>,
    qmax: f32,
) -> (f32, f32) {
    let n = xr.len();
    assert_eq!(n, out.len());
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let (mut lo0, mut hi0) = (
        _mm256_set1_ps(f32::INFINITY),
        _mm256_set1_ps(f32::NEG_INFINITY),
    );
    let (mut lo1, mut hi1) = (lo0, hi0);
    let (mut bad0, mut bad1) = (zero, zero);
    let main16 = n - n % 16;
    let main8 = n - n % 8;
    let mut i = 0;
    while i < main16 {
        // SAFETY: i + 16 <= n = xr.len().
        unsafe {
            let v0 = _mm256_loadu_ps(xr.as_ptr().add(i));
            let v1 = _mm256_loadu_ps(xr.as_ptr().add(i + 8));
            let y0 = _mm256_div_ps(v0, _mm256_add_ps(one, exp8(neg8(v0))));
            let y1 = _mm256_div_ps(v1, _mm256_add_ps(one, exp8(neg8(v1))));
            _mm256_storeu_ps(xr.as_mut_ptr().add(i), y0);
            _mm256_storeu_ps(xr.as_mut_ptr().add(i + 8), y1);
            lo0 = _mm256_min_ps(lo0, y0);
            hi0 = _mm256_max_ps(hi0, y0);
            bad0 = _mm256_add_ps(bad0, _mm256_mul_ps(y0, zero));
            lo1 = _mm256_min_ps(lo1, y1);
            hi1 = _mm256_max_ps(hi1, y1);
            bad1 = _mm256_add_ps(bad1, _mm256_mul_ps(y1, zero));
        }
        i += 16;
    }
    let mut lo = _mm256_min_ps(lo0, lo1);
    let mut hi = _mm256_max_ps(hi0, hi1);
    let mut bad = _mm256_add_ps(bad0, bad1);
    while i < main8 {
        // SAFETY: i + 8 <= n = xr.len().
        unsafe {
            let v = _mm256_loadu_ps(xr.as_ptr().add(i));
            let y = _mm256_div_ps(v, _mm256_add_ps(one, exp8(neg8(v))));
            _mm256_storeu_ps(xr.as_mut_ptr().add(i), y);
            lo = _mm256_min_ps(lo, y);
            hi = _mm256_max_ps(hi, y);
            bad = _mm256_add_ps(bad, _mm256_mul_ps(y, zero));
        }
        i += 8;
    }
    scalar::silu_inplace(&mut xr[main8..]);
    let (lo_s, hi_s, has_nan) = reduce_range_avx2(lo, hi, bad, &xr[main8..]);
    quantize_from_range_avx2(xr, lo_s, hi_s, has_nan, out, out_abs, qmax)
}

#[target_feature(enable = "avx2,fma")]
fn quantize_row_with_abs_avx2(
    x: &[f32],
    out: &mut [i8],
    out_abs: &mut [u8],
    qmax: f32,
) -> (f32, f32) {
    assert_eq!(x.len(), out.len());
    assert_eq!(x.len(), out_abs.len());
    let n = x.len();
    let main16 = n - n % 16;
    let main8 = n - n % 8;
    let zero = _mm256_setzero_ps();
    let (mut lo0, mut hi0) = (
        _mm256_set1_ps(f32::INFINITY),
        _mm256_set1_ps(f32::NEG_INFINITY),
    );
    let (mut lo1, mut hi1) = (lo0, hi0);
    let (mut bad0, mut bad1) = (zero, zero);
    let mut i = 0;
    while i < main16 {
        // SAFETY: i + 16 <= n.
        unsafe {
            let v0 = _mm256_loadu_ps(x.as_ptr().add(i));
            let v1 = _mm256_loadu_ps(x.as_ptr().add(i + 8));
            lo0 = _mm256_min_ps(lo0, v0);
            hi0 = _mm256_max_ps(hi0, v0);
            bad0 = _mm256_add_ps(bad0, _mm256_mul_ps(v0, zero));
            lo1 = _mm256_min_ps(lo1, v1);
            hi1 = _mm256_max_ps(hi1, v1);
            bad1 = _mm256_add_ps(bad1, _mm256_mul_ps(v1, zero));
        }
        i += 16;
    }
    let mut lo = _mm256_min_ps(lo0, lo1);
    let mut hi = _mm256_max_ps(hi0, hi1);
    let mut bad = _mm256_add_ps(bad0, bad1);
    while i < main8 {
        // SAFETY: i + 8 <= n.
        let v = unsafe { _mm256_loadu_ps(x.as_ptr().add(i)) };
        lo = _mm256_min_ps(lo, v);
        hi = _mm256_max_ps(hi, v);
        bad = _mm256_add_ps(bad, _mm256_mul_ps(v, zero));
        i += 8;
    }
    let (lo_s, hi_s, has_nan) = reduce_range_avx2(lo, hi, bad, &x[main8..]);
    quantize_from_range_avx2(x, lo_s, hi_s, has_nan, out, Some(out_abs), qmax)
}
