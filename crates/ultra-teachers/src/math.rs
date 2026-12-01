//! Multi-threaded pure-Rust neural network math primitives for SafeTensors teacher inference:
//! exact F32 + optional `ultra-engine` SIMD INT8 (`PackedI8`) linear layers, Conv1d, LayerNorm,
//! GELU, Softmax, and causal/cross multi-head attention (`#![forbid(unsafe_code)]`).
#![forbid(unsafe_code)]

use ultra_engine::kernels::{gemm_i8, quantize_row};
use ultra_engine::quant::PackedI8;
use ultra_engine::Isa;

/// Precision mode for teacher linear layers (`Exact` = F32; `Int8` = `ultra-engine` SIMD PackedI8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecisionMode {
    Exact,
    Int8,
}

impl PrecisionMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Int8 => "int8",
        }
    }
}

/// Linear layer `[out_dim, in_dim]` + optional `bias [out_dim]`, backed by exact F32 or SIMD INT8.
#[derive(Debug, Clone)]
pub enum Linear {
    F32 {
        out_dim: usize,
        in_dim: usize,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    },
    Int8 {
        out_dim: usize,
        in_dim: usize,
        packed: PackedI8,
        isa: Isa,
    },
}

impl Linear {
    pub fn from_f32(
        out_dim: usize,
        in_dim: usize,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        mode: PrecisionMode,
    ) -> Self {
        match mode {
            PrecisionMode::Exact => Self::F32 {
                out_dim,
                in_dim,
                weight,
                bias,
            },
            PrecisionMode::Int8 => {
                let packed = PackedI8::quantize(&weight, out_dim, in_dim, bias.as_deref());
                Self::Int8 {
                    out_dim,
                    in_dim,
                    packed,
                    isa: Isa::detect(),
                }
            }
        }
    }

    /// Compute `out[rows, out_dim] = x[rows, in_dim] @ W^T + bias` using `threads` CPU threads.
    pub fn forward(&self, x: &[f32], rows: usize, threads: usize) -> Vec<f32> {
        match self {
            Self::F32 {
                out_dim,
                in_dim,
                weight,
                bias,
            } => linear_f32_mt(x, rows, *in_dim, weight, *out_dim, bias.as_deref(), threads),
            Self::Int8 {
                out_dim,
                in_dim,
                packed,
                isa,
            } => linear_int8_mt(x, rows, *in_dim, *out_dim, packed, *isa, threads),
        }
    }
}

/// Multi-threaded F32 linear projection `out[rows, n] = x[rows, k] @ w[n, k]^T + bias`.
pub fn linear_f32_mt(
    x: &[f32],
    rows: usize,
    k: usize,
    w: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    threads: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * n];
    let n_threads = threads.clamp(1, 32);

    if rows >= 4 && n_threads > 1 {
        let chunk_rows = rows.div_ceil(n_threads);
        std::thread::scope(|s| {
            for (ti, out_chunk) in out.chunks_mut(chunk_rows * n).enumerate() {
                let r0 = ti * chunk_rows;
                let r_cnt = out_chunk.len() / n;
                let x_slice = &x[r0 * k..(r0 + r_cnt) * k];
                s.spawn(move || {
                    matmul_nt_f32_block(x_slice, r_cnt, k, w, n, bias, out_chunk);
                });
            }
        });
    } else if rows == 1 && n >= 256 && n_threads > 1 {
        let chunk_n = n.div_ceil(n_threads);
        std::thread::scope(|s| {
            for (ti, out_chunk) in out.chunks_mut(chunk_n).enumerate() {
                let j0 = ti * chunk_n;
                let j_cnt = out_chunk.len();
                let w_slice = &w[j0 * k..(j0 + j_cnt) * k];
                let b_slice = bias.map(|b| &b[j0..j0 + j_cnt]);
                s.spawn(move || {
                    for j in 0..j_cnt {
                        let wrow = &w_slice[j * k..(j + 1) * k];
                        let mut acc = b_slice.map_or(0.0_f32, |b| b[j]);
                        acc += dot_f32_unrolled(x, wrow);
                        out_chunk[j] = acc;
                    }
                });
            }
        });
    } else {
        matmul_nt_f32_block(x, rows, k, w, n, bias, &mut out);
    }
    out
}

fn matmul_nt_f32_block(
    x: &[f32],
    rows: usize,
    k: usize,
    w: &[f32],
    n: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    // 4-row register-friendly blocking gives LLVM clean AVX2/NEON vectorization with safe Rust.
    let mut r = 0;
    while r + 4 <= rows {
        let x0 = &x[r * k..(r + 1) * k];
        let x1 = &x[(r + 1) * k..(r + 2) * k];
        let x2 = &x[(r + 2) * k..(r + 3) * k];
        let x3 = &x[(r + 3) * k..(r + 4) * k];
        for j in 0..n {
            let wrow = &w[j * k..(j + 1) * k];
            let b = bias.map_or(0.0_f32, |bv| bv[j]);
            let (mut a0, mut a1, mut a2, mut a3) = (b, b, b, b);
            let mut i = 0;
            while i + 4 <= k {
                let (w0, w1, w2, w3) = (wrow[i], wrow[i + 1], wrow[i + 2], wrow[i + 3]);
                a0 += x0[i] * w0 + x0[i + 1] * w1 + x0[i + 2] * w2 + x0[i + 3] * w3;
                a1 += x1[i] * w0 + x1[i + 1] * w1 + x1[i + 2] * w2 + x1[i + 3] * w3;
                a2 += x2[i] * w0 + x2[i + 1] * w1 + x2[i + 2] * w2 + x2[i + 3] * w3;
                a3 += x3[i] * w0 + x3[i + 1] * w1 + x3[i + 2] * w2 + x3[i + 3] * w3;
                i += 4;
            }
            while i < k {
                let wv = wrow[i];
                a0 += x0[i] * wv;
                a1 += x1[i] * wv;
                a2 += x2[i] * wv;
                a3 += x3[i] * wv;
                i += 1;
            }
            out[r * n + j] = a0;
            out[(r + 1) * n + j] = a1;
            out[(r + 2) * n + j] = a2;
            out[(r + 3) * n + j] = a3;
        }
        r += 4;
    }
    while r < rows {
        let xr = &x[r * k..(r + 1) * k];
        for j in 0..n {
            let wrow = &w[j * k..(j + 1) * k];
            let b = bias.map_or(0.0_f32, |bv| bv[j]);
            out[r * n + j] = b + dot_f32_unrolled(xr, wrow);
        }
        r += 1;
    }
}

#[inline]
fn dot_f32_unrolled(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    let mut i = 0;
    while i + 4 <= len {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < len {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// Multi-threaded INT8 GEMM reusing `ultra-engine`'s AVX2/AVX-512/NEON `PackedI8` kernels!
fn linear_int8_mt(
    x: &[f32],
    rows: usize,
    k: usize,
    n: usize,
    packed: &PackedI8,
    isa: Isa,
    threads: usize,
) -> Vec<f32> {
    let kp = packed.kp();
    let mut a_q = vec![0i8; rows * kp];
    let mut sa = vec![0.0_f32; rows];
    let mut ca = vec![0.0_f32; rows];
    for r in 0..rows {
        let (s, c) = quantize_row(isa, &x[r * k..(r + 1) * k], &mut a_q[r * kp..r * kp + k]);
        sa[r] = s;
        ca[r] = c;
    }
    let mut out = vec![0.0_f32; rows * n];
    let n_threads = threads.clamp(1, 32);
    if rows >= 4 && n_threads > 1 {
        let chunk_rows = rows.div_ceil(n_threads);
        std::thread::scope(|s| {
            for (ti, out_chunk) in out.chunks_mut(chunk_rows * n).enumerate() {
                let r0 = ti * chunk_rows;
                let r_cnt = out_chunk.len() / n;
                let a_slice = &a_q[r0 * kp..(r0 + r_cnt) * kp];
                let sa_slice = &sa[r0..r0 + r_cnt];
                let ca_slice = &ca[r0..r0 + r_cnt];
                s.spawn(move || {
                    gemm_i8(isa, packed, a_slice, sa_slice, ca_slice, r_cnt, out_chunk);
                });
            }
        });
    } else {
        gemm_i8(isa, packed, &a_q, &sa, &ca, rows, &mut out);
    }
    out
}

/// LayerNorm over the last dimension `[rows, dim]` with eps = `1e-5`.
pub fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], rows: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let mut mean = 0.0_f64;
        for &v in xr {
            mean += f64::from(v);
        }
        mean /= dim as f64;
        let mut var = 0.0_f64;
        for &v in xr {
            let d = f64::from(v) - mean;
            var += d * d;
        }
        let inv_std = (1.0 / (var / (dim as f64) + 1e-5).sqrt()) as f32;
        let mean_f = mean as f32;
        let or = &mut out[r * dim..(r + 1) * dim];
        for i in 0..dim {
            or[i] = (xr[i] - mean_f) * inv_std * weight[i] + bias[i];
        }
    }
    out
}

/// Exact Gaussian Error Linear Unit `0.5 * x * (1 + erf(x / sqrt(2)))` (PyTorch default `gelu`).
#[inline]
pub fn gelu_exact(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 erf approximation (max abs error < 1.5e-7).
    let z = f64::from(x) * std::f64::consts::FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let a = z.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = sign * (1.0 - poly * (-a * a).exp());
    (0.5 * f64::from(x) * (1.0 + erf)) as f32
}

/// 1D convolution with `kernel_size=3`, `padding=1`, `stride` (`1` or `2`):
/// input `[in_ch, in_len]`, weight `[out_ch, in_ch, 3]`, bias `[out_ch]` -> `[out_ch, out_len]`.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_k3_p1(
    input: &[f32],
    in_ch: usize,
    in_len: usize,
    weight: &[f32],
    bias: &[f32],
    out_ch: usize,
    stride: usize,
    threads: usize,
) -> Vec<f32> {
    let out_len = (in_len + 2 - 3) / stride + 1;
    let mut out = vec![0.0_f32; out_ch * out_len];
    let n_threads = threads.clamp(1, 32);
    let chunk_c = out_ch.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (ti, out_chunk) in out.chunks_mut(chunk_c * out_len).enumerate() {
            let oc0 = ti * chunk_c;
            let oc_cnt = out_chunk.len() / out_len;
            s.spawn(move || {
                for local_oc in 0..oc_cnt {
                    let oc = oc0 + local_oc;
                    let b = bias[oc];
                    let w_oc = &weight[oc * in_ch * 3..(oc + 1) * in_ch * 3];
                    let dst = &mut out_chunk[local_oc * out_len..(local_oc + 1) * out_len];
                    dst.fill(b);
                    for ic in 0..in_ch {
                        let in_row = &input[ic * in_len..(ic + 1) * in_len];
                        let (w0, w1, w2) = (w_oc[ic * 3], w_oc[ic * 3 + 1], w_oc[ic * 3 + 2]);
                        for (t, dst_v) in dst.iter_mut().enumerate() {
                            let center = t * stride;
                            let v0 = if center > 0 { in_row[center - 1] } else { 0.0 };
                            let v1 = in_row[center];
                            let v2 = if center + 1 < in_len {
                                in_row[center + 1]
                            } else {
                                0.0
                            };
                            *dst_v += v0 * w0 + v1 * w1 + v2 * w2;
                        }
                    }
                }
            });
        }
    });
    out
}

/// Numerically stable log-softmax returning `(log_probs, argmax_idx, max_prob)`.
pub fn log_softmax_argmax(logits: &[f32]) -> (Vec<f32>, usize, f32) {
    let mut max_v = f32::NEG_INFINITY;
    let mut argmax = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > max_v {
            max_v = v;
            argmax = i;
        }
    }
    let mut sum_exp = 0.0_f64;
    for &v in logits {
        sum_exp += f64::from(v - max_v).exp();
    }
    let lse = f64::from(max_v) + sum_exp.ln();
    let log_probs: Vec<f32> = logits
        .iter()
        .map(|&v| (f64::from(v) - lse) as f32)
        .collect();
    let max_prob = log_probs[argmax].exp().clamp(0.0, 1.0);
    (log_probs, argmax, max_prob)
}
