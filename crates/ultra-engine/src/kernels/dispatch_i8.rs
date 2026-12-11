//! Quantized INT8 GEMM and row-quantization ISA dispatch helpers.

#[cfg(target_arch = "aarch64")]
use super::aarch64_neon;
use super::{scalar, silu_inplace, Isa, NR};
#[cfg(target_arch = "x86_64")]
use super::{x86_avx2, x86_avx512};

/// Per-row centred symmetric int8 quantisation: with `c = (max + min) / 2` and
/// `h = (max - min) / 2`, writes `round_half_even((x - c) * 127 / h)` into `out` and returns
/// `(scale = h / 127, centre = c)`, so `x ~ scale * q + c`. A constant row gives zero codes,
/// scale 0 and centre equal to the constant.
pub fn quantize_row(isa: Isa, x: &[f32], out: &mut [i8]) -> (f32, f32) {
    quantize_row_q(isa, x, out, 127)
}

/// [`quantize_row`] to `[-qmax, qmax]`; `qmax` is 127 (8-bit) or 63 (7-bit, for
/// [`gemm_i8_a7`]).
pub fn quantize_row_q(isa: Isa, x: &[f32], out: &mut [i8], qmax: u8) -> (f32, f32) {
    assert_eq!(x.len(), out.len());
    assert!((1..=127).contains(&qmax), "quantize_row qmax");
    let qm = f32::from(qmax);
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma | Isa::Avx512Vnni if isa.is_available() => x86_avx2::quantize_row(x, out, qm),
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => aarch64_neon::quantize_row(x, out, qm),
        _ => scalar::quantize_row(x, out, qm),
    }
}

/// Int8 GEMM with the dequantising epilogue: `out[r][j] = f32(sum_k a[r][k] w_q[j][k]) *
/// (sa[r] * s_w[j]) + (ca[r] * wsum[j] + b[j])`, where `wsum[j]` is the sum of row `j`'s
/// dequantised weights (the centre's contribution); `a` has row stride `w.kp`, `out` `w.n`.
pub fn gemm_i8(
    isa: Isa,
    w: &crate::quant::PackedI8,
    a: &[i8],
    sa: &[f32],
    ca: &[f32],
    rows: usize,
    out: &mut [f32],
) {
    assert!(
        rows.checked_mul(w.kp).is_some_and(|v| a.len() >= v)
            && rows.checked_mul(w.n).is_some_and(|v| out.len() >= v)
            && sa.len() >= rows
            && ca.len() >= rows,
        "gemm_i8 lengths"
    );
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512Vnni if isa.is_available() => x86_avx512::gemm_i8(w, a, sa, ca, rows, out),
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma if isa.is_available() => x86_avx2::gemm_i8(w, a, sa, ca, rows, out, false),
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => aarch64_neon::gemm_i8_panels(w, a, sa, ca, rows, out, 0, w.panels(), w.n),
        _ => scalar::gemm_i8(w, a, sa, ca, rows, out),
    }
}

/// [`gemm_i8`] restricted to weight panels `p0..p1` (output columns `16 p0 ..
/// min(16 p1, n)`), written to `out` with row stride equal to that width. Each output value
/// is computed exactly as by [`gemm_i8`] (same tile code), so splitting a GEMM by panels is
/// bit-identical. `a7` selects the 7-bit paired kernel (codes must satisfy |a| <= 63).
#[allow(clippy::too_many_arguments)]
pub fn gemm_i8_panels(
    isa: Isa,
    w: &crate::quant::PackedI8,
    a: &[i8],
    sa: &[f32],
    ca: &[f32],
    rows: usize,
    p0: usize,
    p1: usize,
    out: &mut [f32],
    a7: bool,
) {
    assert!(
        rows > 0 && p0 < p1 && p1 <= w.panels(),
        "gemm_i8_panels range"
    );
    let width = (p1 * NR).min(w.n) - p0 * NR;
    assert!(
        rows.checked_mul(w.kp).is_some_and(|v| a.len() >= v)
            && rows.checked_mul(width).is_some_and(|v| out.len() >= v)
            && sa.len() >= rows
            && ca.len() >= rows,
        "gemm_i8_panels lengths"
    );
    if a7 {
        assert!(
            a[..rows * w.kp].iter().all(|v| v.unsigned_abs() <= 63),
            "a7 code range"
        );
    }
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512Vnni if isa.is_available() => {
            x86_avx512::gemm_i8_panels(w, a, sa, ca, rows, out, p0, p1, width)
        }
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma if isa.is_available() => {
            x86_avx2::gemm_i8_panels(w, a, sa, ca, rows, out, a7, p0, p1, width)
        }
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => aarch64_neon::gemm_i8_panels(w, a, sa, ca, rows, out, p0, p1, width),
        _ => scalar::gemm_i8_panels(w, a, sa, ca, rows, out, p0, p1, width),
    }
}

/// Integer column sums `sum_k w_q[n][k]` of a packed int8 matrix (the offset correction of
/// [`gemm_i8_u7`]).
pub fn colsum_i32(w: &crate::quant::PackedI8) -> Vec<i32> {
    use crate::quant::KG;
    (0..w.n)
        .map(|col| {
            let (p, j) = (col / NR, col % NR);
            let panel = w.panel(p);
            (0..w.kp)
                .map(|kk| i32::from(panel[((kk / KG) * NR + j) * KG + kk % KG]))
                .sum()
        })
        .collect()
}

/// EXPERIMENTAL (H15 B2; not used by the engine): [`gemm_i8_a7`] on offset codes
/// `u = a + 64` (1..=127, padding 64) with the integer column sums of [`colsum_i32`]. Equals
/// [`gemm_i8_a7`] on the same codes bit for bit. Scalar elsewhere.
#[allow(clippy::too_many_arguments)]
pub fn gemm_i8_u7(
    isa: Isa,
    w: &crate::quant::PackedI8,
    colsum: &[i32],
    u: &[u8],
    sa: &[f32],
    ca: &[f32],
    rows: usize,
    out: &mut [f32],
) {
    assert!(
        rows.checked_mul(w.kp).is_some_and(|v| u.len() >= v)
            && rows.checked_mul(w.n).is_some_and(|v| out.len() >= v)
            && sa.len() >= rows
            && ca.len() >= rows
            && colsum.len() >= w.n,
        "gemm_i8_u7 lengths"
    );
    assert!(
        u[..rows * w.kp].iter().all(|&v| (1..=127).contains(&v)),
        "gemm_i8_u7 code range"
    );
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma | Isa::Avx512Vnni if isa.is_available() => {
            x86_avx2::gemm_i8_u7(w, colsum, u, sa, ca, rows, out)
        }
        _ => {
            let a: Vec<i8> = u[..rows * w.kp]
                .iter()
                .map(|&v| (i16::from(v) - 64) as i8)
                .collect();
            scalar::gemm_i8(w, &a, sa, ca, rows, out)
        }
    }
}

/// [`gemm_i8`] for 7-bit activation codes (|a| <= 63, e.g. from `quantize_row_q(.., 63)`):
/// the AVX2 kernel sums two `vpmaddubsw` steps in i16 before each `vpmaddwd` (fewer multiply
/// uops). The result is the same exact integer product; codes outside +-63 are refused.
pub fn gemm_i8_a7(
    isa: Isa,
    w: &crate::quant::PackedI8,
    a: &[i8],
    sa: &[f32],
    ca: &[f32],
    rows: usize,
    out: &mut [f32],
) {
    assert!(
        rows.checked_mul(w.kp).is_some_and(|v| a.len() >= v)
            && rows.checked_mul(w.n).is_some_and(|v| out.len() >= v)
            && sa.len() >= rows
            && ca.len() >= rows,
        "gemm_i8_a7 lengths"
    );
    assert!(
        a[..rows * w.kp].iter().all(|v| v.unsigned_abs() <= 63),
        "gemm_i8_a7 code range"
    );
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512Vnni if isa.is_available() => x86_avx512::gemm_i8(w, a, sa, ca, rows, out),
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma if isa.is_available() => x86_avx2::gemm_i8(w, a, sa, ca, rows, out, true),
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => aarch64_neon::gemm_i8_panels(w, a, sa, ca, rows, out, 0, w.panels(), w.n),
        _ => scalar::gemm_i8(w, a, sa, ca, rows, out),
    }
}

/// [`quantize_row_q`] that also writes `out_abs[i] = out[i].unsigned_abs()` in the same pass
/// (eliminates `vpabsb` from the Zen 2 AVX2 INT8 GEMM inner loop; bit-identical to `quantize_row_q`).
pub fn quantize_row_with_abs(
    isa: Isa,
    x: &[f32],
    out: &mut [i8],
    out_abs: &mut [u8],
    qmax: u8,
) -> (f32, f32) {
    assert_eq!(x.len(), out.len());
    assert_eq!(x.len(), out_abs.len());
    assert!((1..=127).contains(&qmax), "quantize_row qmax");
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma if isa.is_available() => {
            x86_avx2::quantize_row_with_abs(x, out, out_abs, f32::from(qmax))
        }
        _ => {
            let res = quantize_row_q(isa, x, out, qmax);
            for (oa, &q) in out_abs.iter_mut().zip(out.iter()) {
                *oa = q.unsigned_abs();
            }
            res
        }
    }
}

/// [`gemm_i8`] using precomputed `a_abs` (`|a[i]|`) on AVX2+FMA (bit-identical to [`gemm_i8`]).
#[allow(clippy::too_many_arguments)]
pub fn gemm_i8_with_abs(
    isa: Isa,
    w: &crate::quant::PackedI8,
    a: &[i8],
    a_abs: &[u8],
    sa: &[f32],
    ca: &[f32],
    rows: usize,
    out: &mut [f32],
) {
    assert!(
        rows.checked_mul(w.kp)
            .is_some_and(|v| a.len() >= v && a_abs.len() >= v)
            && rows.checked_mul(w.n).is_some_and(|v| out.len() >= v)
            && sa.len() >= rows
            && ca.len() >= rows,
        "gemm_i8_with_abs lengths"
    );
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma if isa.is_available() => {
            x86_avx2::gemm_i8_with_abs(w, a, a_abs, sa, ca, rows, out)
        }
        _ => gemm_i8(isa, w, a, sa, ca, rows, out),
    }
}

/// Element-wise `dst[i] = dst[i] + w[i] * src[i]` using exact IEEE-754 mul then add
/// (no FMA rounding drift), bit-identical across Scalar, AVX2, and NEON.
pub fn mul_add_exact(isa: Isa, dst: &mut [f32], src: &[f32], w: &[f32]) {
    assert_eq!(dst.len(), src.len());
    assert_eq!(dst.len(), w.len());
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma | Isa::Avx512Vnni if isa.is_available() => {
            x86_avx2::mul_add_exact(dst, src, w)
        }
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => aarch64_neon::mul_add_exact(dst, src, w),
        _ => {
            for ((d, &s), &wv) in dst.iter_mut().zip(src).zip(w) {
                *d += wv * s;
            }
        }
    }
}

/// Exact unfused RoPE rotation on pairs `(2i, 2i+1)` using `cs = [cos..., sin...]`.
pub fn rope_pair(isa: Isa, v: &mut [f32], cs: &[f32]) {
    let half = v.len() / 2;
    assert!(v.len() == 2 * half && cs.len() >= 2 * half);
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma | Isa::Avx512Vnni if isa.is_available() => x86_avx2::rope_pair(v, cs),
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => aarch64_neon::rope_pair(v, cs),
        _ => {
            for i in 0..half {
                let (c, s) = (cs[i], cs[half + i]);
                let (x1, x2) = (v[2 * i], v[2 * i + 1]);
                v[2 * i] = x1 * c - x2 * s;
                v[2 * i + 1] = x1 * s + x2 * c;
            }
        }
    }
}

/// Causal depthwise convolution for one frame across all `kernel` taps in exact IEEE-754
/// unfused order `0..kernel` (0-ULP bit-identical to `mul_add_exact` per tap).
#[allow(clippy::too_many_arguments)]
pub fn depthwise_conv_frame(
    isa: Isa,
    out: &mut [f32],
    bias: &[f32],
    hist: &[f32],
    cur: &[f32],
    dw_w: &[f32],
    frame_i: usize,
    kernel: usize,
    d: usize,
) {
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma | Isa::Avx512Vnni if isa.is_available() => {
            x86_avx2::depthwise_conv_frame(out, bias, hist, cur, dw_w, frame_i, kernel, d)
        }
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => {
            aarch64_neon::depthwise_conv_frame(out, bias, hist, cur, dw_w, frame_i, kernel, d)
        }
        _ => {
            let km1 = kernel - 1;
            out[..d].copy_from_slice(&bias[..d]);
            for t in 0..kernel {
                let pos = frame_i + t;
                let src = if pos < km1 {
                    &hist[pos * d..(pos + 1) * d]
                } else {
                    &cur[(pos - km1) * d..(pos - km1 + 1) * d]
                };
                mul_add_exact(isa, &mut out[..d], src, &dw_w[t * d..(t + 1) * d]);
            }
        }
    }
}

/// Stem layer-1 3x3 conv + exact SiLU for one `(r, f)` spatial output (0-ULP bit-identical).
pub fn stem_c1_pos(isa: Isa, out: &mut [f32], bias: &[f32], w: &[f32], x9: [f32; 9], ch: usize) {
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma | Isa::Avx512Vnni if isa.is_available() => {
            x86_avx2::stem_c1_pos(out, bias, w, x9, ch)
        }
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => aarch64_neon::stem_c1_pos(out, bias, w, x9, ch),
        _ => {
            out[..ch].copy_from_slice(&bias[..ch]);
            for (t, &xv) in x9.iter().enumerate() {
                for (ov, &wv) in out[..ch].iter_mut().zip(&w[t * ch..(t + 1) * ch]) {
                    *ov += wv * xv;
                }
            }
            silu_inplace(isa, &mut out[..ch]);
        }
    }
}

/// Fused single-row LayerNorm + centered int8 quantization (0-ULP bit-identical to
/// `layer_norm` followed by `quantize_row_q` / `quantize_row_with_abs`).
#[allow(clippy::too_many_arguments)]
pub fn norm_quantize_row(
    isa: Isa,
    xr: &[f32],
    g: &[f32],
    b: &[f32],
    ln: &mut [f32],
    out: &mut [i8],
    out_abs: Option<&mut [u8]>,
    qmax: u8,
) -> (f32, f32) {
    let d = xr.len();
    assert!(
        d > 0 && g.len() == d && b.len() == d && ln.len() == d && out.len() == d,
        "norm_quantize_row lengths"
    );
    assert!((1..=127).contains(&qmax), "norm_quantize_row qmax");
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma | Isa::Avx512Vnni if isa.is_available() => {
            x86_avx2::norm_quantize_row(xr, g, b, ln, out, out_abs, f32::from(qmax))
        }
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => {
            let res = aarch64_neon::norm_quantize_row(xr, g, b, ln, out, f32::from(qmax));
            if let Some(oa) = out_abs {
                for (oav, &q) in oa.iter_mut().zip(out.iter()) {
                    *oav = q.unsigned_abs();
                }
            }
            res
        }
        _ => {
            scalar::layer_norm(xr, d, g, b, ln);
            if let Some(oa) = out_abs {
                quantize_row_with_abs(Isa::Scalar, ln, out, oa, qmax)
            } else {
                quantize_row_q(Isa::Scalar, ln, out, qmax)
            }
        }
    }
}

/// Fused single-row residual add (`xr += alpha * yr`) + LayerNorm + centered int8 quantization
/// (0-ULP bit-identical to `add_scaled` + `layer_norm` + `quantize_row_*`).
#[allow(clippy::too_many_arguments)]
pub fn add_norm_quantize_row(
    isa: Isa,
    xr: &mut [f32],
    yr: &[f32],
    alpha: f32,
    g: &[f32],
    b: &[f32],
    ln: &mut [f32],
    out: &mut [i8],
    out_abs: Option<&mut [u8]>,
    qmax: u8,
) -> (f32, f32) {
    let d = xr.len();
    assert!(
        d > 0 && yr.len() == d && g.len() == d && b.len() == d && ln.len() == d && out.len() == d,
        "add_norm_quantize_row lengths"
    );
    assert!((1..=127).contains(&qmax), "add_norm_quantize_row qmax");
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma | Isa::Avx512Vnni if isa.is_available() => {
            x86_avx2::add_norm_quantize_row(xr, yr, alpha, g, b, ln, out, out_abs, f32::from(qmax))
        }
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => {
            let res =
                aarch64_neon::add_norm_quantize_row(xr, yr, alpha, g, b, ln, out, f32::from(qmax));
            if let Some(oa) = out_abs {
                for (oav, &q) in oa.iter_mut().zip(out.iter()) {
                    *oav = q.unsigned_abs();
                }
            }
            res
        }
        _ => {
            scalar::axpy(alpha, yr, xr);
            scalar::layer_norm(xr, d, g, b, ln);
            if let Some(oa) = out_abs {
                quantize_row_with_abs(Isa::Scalar, ln, out, oa, qmax)
            } else {
                quantize_row_q(Isa::Scalar, ln, out, qmax)
            }
        }
    }
}

/// Fused single-row in-place SiLU + centered int8 quantization (0-ULP bit-identical to
/// `silu_inplace` + `quantize_row_*`).
pub fn silu_quantize_row(
    isa: Isa,
    xr: &mut [f32],
    out: &mut [i8],
    out_abs: Option<&mut [u8]>,
    qmax: u8,
) -> (f32, f32) {
    assert_eq!(xr.len(), out.len(), "silu_quantize_row lengths");
    assert!((1..=127).contains(&qmax), "silu_quantize_row qmax");
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma | Isa::Avx512Vnni if isa.is_available() => {
            x86_avx2::silu_quantize_row(xr, out, out_abs, f32::from(qmax))
        }
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => {
            let res = aarch64_neon::silu_quantize_row(xr, out, f32::from(qmax));
            if let Some(oa) = out_abs {
                for (oav, &q) in oa.iter_mut().zip(out.iter()) {
                    *oav = q.unsigned_abs();
                }
            }
            res
        }
        _ => {
            scalar::silu_inplace(xr);
            if let Some(oa) = out_abs {
                quantize_row_with_abs(Isa::Scalar, xr, out, oa, qmax)
            } else {
                quantize_row_q(Isa::Scalar, xr, out, qmax)
            }
        }
    }
}

/// Fused single-row LayerNorm + SiLU + centered int8 quantization (0-ULP bit-identical to
/// `layer_norm` + `silu_inplace` + `quantize_row_*`).
#[allow(clippy::too_many_arguments)]
pub fn norm_silu_quantize_row(
    isa: Isa,
    xr: &[f32],
    g: &[f32],
    b: &[f32],
    ln: &mut [f32],
    out: &mut [i8],
    out_abs: Option<&mut [u8]>,
    qmax: u8,
) -> (f32, f32) {
    let d = xr.len();
    assert!(
        d > 0 && g.len() == d && b.len() == d && ln.len() == d && out.len() == d,
        "norm_silu_quantize_row lengths"
    );
    assert!((1..=127).contains(&qmax), "norm_silu_quantize_row qmax");
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma | Isa::Avx512Vnni if isa.is_available() => {
            x86_avx2::norm_silu_quantize_row(xr, g, b, ln, out, out_abs, f32::from(qmax))
        }
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => {
            let res = aarch64_neon::norm_silu_quantize_row(xr, g, b, ln, out, f32::from(qmax));
            if let Some(oa) = out_abs {
                for (oav, &q) in oa.iter_mut().zip(out.iter()) {
                    *oav = q.unsigned_abs();
                }
            }
            res
        }
        _ => {
            scalar::layer_norm(xr, d, g, b, ln);
            scalar::silu_inplace(ln);
            if let Some(oa) = out_abs {
                quantize_row_with_abs(Isa::Scalar, ln, out, oa, qmax)
            } else {
                quantize_row_q(Isa::Scalar, ln, out, qmax)
            }
        }
    }
}
