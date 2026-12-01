//! Multi-head self-attention (encoder & causal KV-cached decoder) and cross-attention helpers
//! for pure-Rust SafeTensors Whisper inference (`#![forbid(unsafe_code)]`).
#![forbid(unsafe_code)]

use serde::Deserialize;

use crate::math::{Linear, PrecisionMode};
use crate::safetensors_io::SafeTensorsStore;
use crate::TeacherError;

#[derive(Debug, Clone, Deserialize)]
pub struct WhisperConfig {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub decoder_layers: usize,
    pub decoder_attention_heads: usize,
    pub num_mel_bins: usize,
    pub vocab_size: usize,
    pub max_target_positions: usize,
    #[serde(default = "default_sot")]
    pub decoder_start_token_id: u32,
    #[serde(default = "default_eos")]
    pub eos_token_id: u32,
}

fn default_sot() -> u32 {
    50258
}
fn default_eos() -> u32 {
    50257
}

pub struct LayerNormWeights {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

pub fn load_ln(st: &SafeTensorsStore, prefix: &str) -> Result<LayerNormWeights, TeacherError> {
    let (_, weight) = st.read_f32(&format!("{prefix}.weight"))?;
    let (_, bias) = st.read_f32(&format!("{prefix}.bias"))?;
    Ok(LayerNormWeights { weight, bias })
}

pub fn load_lin(
    st: &SafeTensorsStore,
    prefix: &str,
    has_bias: bool,
    mode: PrecisionMode,
) -> Result<Linear, TeacherError> {
    let (shape, weight) = st.read_f32(&format!("{prefix}.weight"))?;
    if shape.len() != 2 {
        return Err(TeacherError::Format(format!(
            "expected 2D linear weight for {prefix}, got {shape:?}"
        )));
    }
    let bias = if has_bias {
        Some(st.read_f32(&format!("{prefix}.bias"))?.1)
    } else {
        None
    };
    Ok(Linear::from_f32(shape[0], shape[1], weight, bias, mode))
}

/// Reusable per-layer KV cache for Whisper autoregressive decoding (`self_attn` + `cross_attn`).
#[derive(Debug, Clone, Default)]
pub struct LayerKvCache {
    pub self_k: Vec<f32>,
    pub self_v: Vec<f32>,
    pub self_len: usize,
    pub cross_k: Vec<f32>,
    pub cross_v: Vec<f32>,
    pub cross_len: usize,
}

/// Full bidirectional multi-head self-attention for Whisper encoder (`[t, d_model] -> [t, d_model]`).
#[allow(clippy::too_many_arguments)]
pub fn encoder_self_attention(
    x: &[f32],
    t: usize,
    d_model: usize,
    n_heads: usize,
    q_proj: &Linear,
    k_proj: &Linear,
    v_proj: &Linear,
    out_proj: &Linear,
    threads: usize,
) -> Vec<f32> {
    let q = q_proj.forward(x, t, threads);
    let k = k_proj.forward(x, t, threads);
    let v = v_proj.forward(x, t, threads);
    let head_dim = d_model / n_heads;
    let scale = (head_dim as f32).sqrt().recip();

    let mut ctx = vec![0.0_f32; t * d_model];
    let n_threads = threads.clamp(1, n_heads.max(1));
    let heads_per = n_heads.div_ceil(n_threads);

    // Parallelize across attention heads (zero contention on disjoint head slices via per-head output).
    let mut head_outs: Vec<Vec<f32>> = vec![Vec::new(); n_heads];
    std::thread::scope(|s| {
        for (ti, chunk) in head_outs.chunks_mut(heads_per).enumerate() {
            let h0 = ti * heads_per;
            let q_ref = &q;
            let k_ref = &k;
            let v_ref = &v;
            s.spawn(move || {
                let mut scores = vec![0.0_f32; t];
                for (lh, slot) in chunk.iter_mut().enumerate() {
                    let h = h0 + lh;
                    let off = h * head_dim;
                    let mut hout = vec![0.0_f32; t * head_dim];
                    for qi in 0..t {
                        let qrow = &q_ref[qi * d_model + off..qi * d_model + off + head_dim];
                        let mut max_s = f32::NEG_INFINITY;
                        for ki in 0..t {
                            let krow = &k_ref[ki * d_model + off..ki * d_model + off + head_dim];
                            let mut dot = 0.0_f32;
                            for d in 0..head_dim {
                                dot += qrow[d] * krow[d];
                            }
                            let sc = dot * scale;
                            scores[ki] = sc;
                            if sc > max_s {
                                max_s = sc;
                            }
                        }
                        let mut sum_e = 0.0_f32;
                        for s_v in &mut scores {
                            let e = (*s_v - max_s).exp();
                            *s_v = e;
                            sum_e += e;
                        }
                        let inv = sum_e.recip();
                        let dst = &mut hout[qi * head_dim..(qi + 1) * head_dim];
                        for (ki, &w) in scores.iter().enumerate() {
                            let p = w * inv;
                            let vrow = &v_ref[ki * d_model + off..ki * d_model + off + head_dim];
                            for d in 0..head_dim {
                                dst[d] += p * vrow[d];
                            }
                        }
                    }
                    *slot = hout;
                }
            });
        }
    });

    for (h, hout) in head_outs.into_iter().enumerate() {
        let off = h * head_dim;
        for qi in 0..t {
            ctx[qi * d_model + off..qi * d_model + off + head_dim]
                .copy_from_slice(&hout[qi * head_dim..(qi + 1) * head_dim]);
        }
    }
    out_proj.forward(&ctx, t, threads)
}

/// Incremental single-step causal self-attention for Whisper decoder (`[1, d_model] -> [1, d_model]`).
#[allow(clippy::too_many_arguments)]
pub fn decoder_self_attention_step(
    x: &[f32],
    d_model: usize,
    n_heads: usize,
    q_proj: &Linear,
    k_proj: &Linear,
    v_proj: &Linear,
    out_proj: &Linear,
    cache: &mut LayerKvCache,
    threads: usize,
) -> Vec<f32> {
    let q = q_proj.forward(x, 1, threads);
    let k = k_proj.forward(x, 1, threads);
    let v = v_proj.forward(x, 1, threads);
    cache.self_k.extend_from_slice(&k);
    cache.self_v.extend_from_slice(&v);
    cache.self_len += 1;
    let ctx = single_query_mha(
        &q,
        &cache.self_k,
        &cache.self_v,
        cache.self_len,
        d_model,
        n_heads,
    );
    out_proj.forward(&ctx, 1, threads)
}

/// Cross-attention for Whisper decoder (`[1, d_model]` attending over cached encoder K/V).
#[allow(clippy::too_many_arguments)]
pub fn decoder_cross_attention_step(
    x: &[f32],
    enc_out: &[f32],
    enc_len: usize,
    d_model: usize,
    n_heads: usize,
    q_proj: &Linear,
    k_proj: &Linear,
    v_proj: &Linear,
    out_proj: &Linear,
    cache: &mut LayerKvCache,
    threads: usize,
) -> Vec<f32> {
    if cache.cross_len == 0 {
        cache.cross_k = k_proj.forward(enc_out, enc_len, threads);
        cache.cross_v = v_proj.forward(enc_out, enc_len, threads);
        cache.cross_len = enc_len;
    }
    let q = q_proj.forward(x, 1, threads);
    let ctx = single_query_mha(
        &q,
        &cache.cross_k,
        &cache.cross_v,
        cache.cross_len,
        d_model,
        n_heads,
    );
    out_proj.forward(&ctx, 1, threads)
}

fn single_query_mha(
    q: &[f32],
    k_all: &[f32],
    v_all: &[f32],
    kv_len: usize,
    d_model: usize,
    n_heads: usize,
) -> Vec<f32> {
    let head_dim = d_model / n_heads;
    let scale = (head_dim as f32).sqrt().recip();
    let mut ctx = vec![0.0_f32; d_model];
    let mut scores = vec![0.0_f32; kv_len];

    for h in 0..n_heads {
        let off = h * head_dim;
        let qh = &q[off..off + head_dim];
        let mut max_s = f32::NEG_INFINITY;
        for ki in 0..kv_len {
            let kh = &k_all[ki * d_model + off..ki * d_model + off + head_dim];
            let mut dot = 0.0_f32;
            for d in 0..head_dim {
                dot += qh[d] * kh[d];
            }
            let sc = dot * scale;
            scores[ki] = sc;
            if sc > max_s {
                max_s = sc;
            }
        }
        let mut sum_e = 0.0_f32;
        for sv in &mut scores {
            let e = (*sv - max_s).exp();
            *sv = e;
            sum_e += e;
        }
        let inv = sum_e.recip();
        let dst = &mut ctx[off..off + head_dim];
        for (ki, &w) in scores.iter().enumerate() {
            let p = w * inv;
            let vh = &v_all[ki * d_model + off..ki * d_model + off + head_dim];
            for d in 0..head_dim {
                dst[d] += p * vh[d];
            }
        }
    }
    ctx
}
