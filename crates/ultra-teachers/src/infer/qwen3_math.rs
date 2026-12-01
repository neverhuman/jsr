//! Pure-Rust math primitives for `Qwen3ASRForConditionalGeneration`:
//! Conv2d (`k=3, s=2, p=1` + GELU), `SinusoidsPositionEmbedding`, RMSNorm, NeoX RoPE,
//! SwiGLU (`silu(gate) * up`), and exact `cu_seqlens` audio attention windowing.
#![forbid(unsafe_code)]

use crate::math::gelu_exact;

/// 2D convolution (`kernel=3x3, stride=2, padding=1`) + bias + exact GELU.
/// Input: `[in_c, h, w]`, weight: `[out_c, in_c, 3, 3]`, bias: `[out_c]`.
/// Returns `(output [out_c, oh, ow], oh, ow)`.
#[allow(clippy::too_many_arguments)]
pub fn conv2d_3x3_s2_p1_gelu(
    input: &[f32],
    in_c: usize,
    h: usize,
    w: usize,
    weight: &[f32],
    bias: &[f32],
    out_c: usize,
    threads: usize,
) -> (Vec<f32>, usize, usize) {
    let oh = (h + 2 - 3) / 2 + 1;
    let ow = (w + 2 - 3) / 2 + 1;
    let out_plane = oh * ow;
    let in_plane = h * w;
    let mut out = vec![0.0_f32; out_c * out_plane];
    let n_threads = threads.clamp(1, 32);
    let chunk_oc = out_c.div_ceil(n_threads);

    std::thread::scope(|s| {
        for (ti, out_chunk) in out.chunks_mut(chunk_oc * out_plane).enumerate() {
            let oc0 = ti * chunk_oc;
            let oc_cnt = out_chunk.len() / out_plane;
            s.spawn(move || {
                for local_oc in 0..oc_cnt {
                    let oc = oc0 + local_oc;
                    let w_oc = &weight[oc * in_c * 9..(oc + 1) * in_c * 9];
                    let dst = &mut out_chunk[local_oc * out_plane..(local_oc + 1) * out_plane];
                    dst.fill(bias[oc]);
                    for ic in 0..in_c {
                        let in_ch = &input[ic * in_plane..(ic + 1) * in_plane];
                        let k = &w_oc[ic * 9..(ic + 1) * 9];
                        for oy in 0..oh {
                            let iy_base = (oy * 2) as isize - 1;
                            let dst_row = &mut dst[oy * ow..(oy + 1) * ow];
                            for ky in 0..3isize {
                                let iy = iy_base + ky;
                                if iy < 0 || (iy as usize) >= h {
                                    continue;
                                }
                                let in_row = &in_ch[(iy as usize) * w..(iy as usize + 1) * w];
                                let k0 = k[(ky as usize) * 3];
                                let k1 = k[(ky as usize) * 3 + 1];
                                let k2 = k[(ky as usize) * 3 + 2];
                                for (ox, dst_v) in dst_row.iter_mut().enumerate() {
                                    let ix_c = ox * 2;
                                    let mut acc = in_row[ix_c] * k1;
                                    if ix_c > 0 {
                                        acc += in_row[ix_c - 1] * k0;
                                    }
                                    if ix_c + 1 < w {
                                        acc += in_row[ix_c + 1] * k2;
                                    }
                                    *dst_v += acc;
                                }
                            }
                        }
                    }
                    for v in dst.iter_mut() {
                        *v = gelu_exact(*v);
                    }
                }
            });
        }
    });

    (out, oh, ow)
}

/// Exact `SinusoidsPositionEmbedding` matching Hugging Face `modeling_qwen3_asr.py`:
/// `[sin(t * inv_timescale), cos(t * inv_timescale)]` of shape `[length, channels]`.
pub fn sinusoidal_pe(length: usize, channels: usize, max_timescale: f64) -> Vec<f32> {
    let half = channels / 2;
    let denom = (half.saturating_sub(1)).max(1) as f64;
    let log_inc = max_timescale.ln() / denom;
    let inv_scales: Vec<f64> = (0..half).map(|i| (-log_inc * (i as f64)).exp()).collect();
    let mut out = vec![0.0_f32; length * channels];
    for t in 0..length {
        let tf = t as f64;
        let row = &mut out[t * channels..(t + 1) * channels];
        for (i, &inv) in inv_scales.iter().enumerate() {
            let angle = tf * inv;
            row[i] = angle.sin() as f32;
            row[half + i] = angle.cos() as f32;
        }
    }
    out
}

/// Length after 3 stride-2 `(k=3, s=2, p=1)` convolutions; zero stays zero.
#[inline]
pub fn post_cnn_len(mut len: usize) -> usize {
    for _ in 0..3 {
        if len > 0 {
            len = (len - 1) / 2 + 1;
        }
    }
    len
}

/// Exact `_get_feat_extract_output_lengths` matching `modeling_qwen3_asr.py:271-278`.
pub fn feat_extract_output_len(input_frames: usize, n_window: usize) -> usize {
    let chunk_len = n_window * 2;
    let full_chunks = input_frames / chunk_len;
    let rem = input_frames % chunk_len;
    full_chunks * post_cnn_len(chunk_len) + post_cnn_len(rem)
}

/// Exact `get_audio_cu_seqlens` for single-clip inference (`modeling_qwen3_asr.py:281-320`).
pub fn compute_audio_cu_seqlens(
    valid_frames: usize,
    n_window_infer: usize,
    n_window: usize,
) -> Vec<usize> {
    let chunk_len = n_window * 2;
    let aftercnn = feat_extract_output_len(valid_frames, n_window);
    if aftercnn == 0 {
        return vec![0];
    }
    let full_chunks = valid_frames / chunk_len;
    let rem = valid_frames % chunk_len;
    let max_chunk_after = if full_chunks > 0 {
        post_cnn_len(chunk_len)
    } else {
        post_cnn_len(rem)
    };
    let ratio = (n_window_infer / chunk_len).max(1);
    let window = (max_chunk_after * ratio).max(1);

    let mut cu = vec![0usize];
    let mut pos = 0usize;
    while pos < aftercnn {
        pos = (pos + window).min(aftercnn);
        cu.push(pos);
    }
    cu
}

/// RMSNorm over the last dimension `[rows, dim]` (`x * rsqrt(mean(x^2) + eps) * weight`).
pub fn rms_norm_rows(x: &[f32], weight: &[f32], rows: usize, dim: usize, eps: f64) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let mut ss = 0.0_f64;
        for &v in xr {
            let vf = f64::from(v);
            ss += vf * vf;
        }
        let inv = (1.0 / (ss / (dim as f64) + eps).sqrt()) as f32;
        let or = &mut out[r * dim..(r + 1) * dim];
        for i in 0..dim {
            or[i] = xr[i] * inv * weight[i];
        }
    }
    out
}

/// In-place RMSNorm on a single vector `[dim]` (used for Qwen3 per-head `q_norm` & `k_norm`).
#[inline]
pub fn rms_norm_inplace(v: &mut [f32], weight: &[f32], eps: f64) {
    let mut ss = 0.0_f64;
    for &x in v.iter() {
        let xf = f64::from(x);
        ss += xf * xf;
    }
    let inv = (1.0 / (ss / (v.len() as f64) + eps).sqrt()) as f32;
    for (x, &w) in v.iter_mut().zip(weight.iter()) {
        *x = *x * inv * w;
    }
}

/// In-place GPT-NeoX / Qwen3 rotary positional embedding on one head vector `[head_dim]`.
#[inline]
pub fn apply_rope_neox_inplace(head: &mut [f32], pos: usize, rope_theta: f64) {
    let dim = head.len();
    let half = dim / 2;
    let p = pos as f64;
    for i in 0..half {
        let freq = 1.0 / rope_theta.powf((2 * i) as f64 / (dim as f64));
        let angle = p * freq;
        let cos = angle.cos() as f32;
        let sin = angle.sin() as f32;
        let x0 = head[i];
        let x1 = head[i + half];
        head[i] = x0 * cos - x1 * sin;
        head[i + half] = x1 * cos + x0 * sin;
    }
}

/// SwiGLU elementwise activation `silu(gate) * up` written into `gate`.
#[inline]
pub fn silu_mul_inplace(gate: &mut [f32], up: &[f32]) {
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let gv = *g;
        let sig = 1.0 / (1.0 + (-gv).exp());
        *g = (gv * sig) * u;
    }
}
