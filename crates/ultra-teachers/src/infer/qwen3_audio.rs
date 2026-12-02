//! Pure-Rust SafeTensors `Qwen3ASREncoder` + `Qwen3ASRMultiModalProjector`:
//! 3× Conv2d downsampling stem (`480` ch), `conv_out`, `SinusoidsPositionEmbedding`,
//! 24-layer windowed bidirectional Transformer encoder, `ln_post`, and 2-layer GELU projector.
#![forbid(unsafe_code)]

use serde::Deserialize;

use crate::infer::qwen3_math::{
    compute_audio_cu_seqlens, conv2d_3x3_s2_p1_gelu, post_cnn_len, sinusoidal_pe,
};
use crate::infer::whisper_attn::{load_lin, load_ln, LayerNormWeights};
use crate::math::{gelu_exact, layer_norm, Linear, PrecisionMode};
use crate::safetensors_io::SafeTensorsStore;
use crate::TeacherError;

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3AudioConfig {
    pub d_model: usize,
    pub downsample_hidden_size: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub encoder_layers: usize,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_n_window")]
    pub n_window: usize,
    #[serde(default = "default_n_window_infer")]
    pub n_window_infer: usize,
    #[serde(default = "default_mel_bins")]
    pub num_mel_bins: usize,
    pub output_dim: usize,
}

fn default_max_pos() -> usize {
    13
}
fn default_n_window() -> usize {
    50
}
fn default_n_window_infer() -> usize {
    800
}
fn default_mel_bins() -> usize {
    128
}

struct AudioEncoderLayer {
    self_attn_ln: LayerNormWeights,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    final_ln: LayerNormWeights,
    fc1: Linear,
    fc2: Linear,
}

/// Complete `model.audio_tower` + `model.multi_modal_projector` in pure Rust.
pub struct Qwen3AudioEncoder {
    cfg: Qwen3AudioConfig,
    conv1_w: Vec<f32>,
    conv1_b: Vec<f32>,
    conv2_w: Vec<f32>,
    conv2_b: Vec<f32>,
    conv3_w: Vec<f32>,
    conv3_b: Vec<f32>,
    conv_out: Linear,
    pos_emb: Vec<f32>,
    layers: Vec<AudioEncoderLayer>,
    ln_post: LayerNormWeights,
    proj_l1: Linear,
    proj_l2: Linear,
}

impl Qwen3AudioEncoder {
    pub fn load(
        st: &SafeTensorsStore,
        cfg: Qwen3AudioConfig,
        precision: PrecisionMode,
    ) -> Result<Self, TeacherError> {
        let (_, conv1_w) = st.read_f32("model.audio_tower.conv2d1.weight")?;
        let (_, conv1_b) = st.read_f32("model.audio_tower.conv2d1.bias")?;
        let (_, conv2_w) = st.read_f32("model.audio_tower.conv2d2.weight")?;
        let (_, conv2_b) = st.read_f32("model.audio_tower.conv2d2.bias")?;
        let (_, conv3_w) = st.read_f32("model.audio_tower.conv2d3.weight")?;
        let (_, conv3_b) = st.read_f32("model.audio_tower.conv2d3.bias")?;
        let conv_out = load_lin(st, "model.audio_tower.conv_out", false, precision)?;
        let ln_post = load_ln(st, "model.audio_tower.ln_post")?;
        let proj_l1 = load_lin(st, "model.multi_modal_projector.linear_1", true, precision)?;
        let proj_l2 = load_lin(st, "model.multi_modal_projector.linear_2", true, precision)?;

        let mut layers = Vec::with_capacity(cfg.encoder_layers);
        for i in 0..cfg.encoder_layers {
            let p = format!("model.audio_tower.layers.{i}");
            layers.push(AudioEncoderLayer {
                self_attn_ln: load_ln(st, &format!("{p}.self_attn_layer_norm"))?,
                q_proj: load_lin(st, &format!("{p}.self_attn.q_proj"), true, precision)?,
                k_proj: load_lin(st, &format!("{p}.self_attn.k_proj"), true, precision)?,
                v_proj: load_lin(st, &format!("{p}.self_attn.v_proj"), true, precision)?,
                out_proj: load_lin(st, &format!("{p}.self_attn.out_proj"), true, precision)?,
                final_ln: load_ln(st, &format!("{p}.final_layer_norm"))?,
                fc1: load_lin(st, &format!("{p}.fc1"), true, precision)?,
                fc2: load_lin(st, &format!("{p}.fc2"), true, precision)?,
            });
        }
        let pos_len = cfg
            .max_position_embeddings
            .max(post_cnn_len(cfg.n_window * 2));
        let pos_emb = sinusoidal_pe(pos_len, cfg.d_model, 10_000.0);

        Ok(Self {
            cfg,
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            conv3_w,
            conv3_b,
            conv_out,
            pos_emb,
            layers,
            ln_post,
            proj_l1,
            proj_l2,
        })
    }

    pub fn cfg(&self) -> &Qwen3AudioConfig {
        &self.cfg
    }

    /// Encode `[num_mel_bins, padded_frames]` row-major log-Mel features into projected
    /// `[num_audio_tokens, output_dim]` embeddings ready for the Qwen3 text decoder.
    pub fn forward(
        &self,
        mel: &[f32],
        valid_frames: usize,
        padded_frames: usize,
        threads: usize,
    ) -> Result<(Vec<f32>, usize), TeacherError> {
        let chunk_len = self.cfg.n_window * 2;
        if padded_frames == 0 || !padded_frames.is_multiple_of(chunk_len) {
            return Err(TeacherError::Format(format!(
                "Qwen3AudioEncoder expected padded_frames multiple of {chunk_len}, got {padded_frames}"
            )));
        }
        let num_chunks = padded_frames / chunk_len;
        let n_mels = self.cfg.num_mel_bins;
        let d_model = self.cfg.d_model;
        let ds_ch = self.cfg.downsample_hidden_size;

        let mut hidden = Vec::new();
        let mut total_tokens = 0usize;
        for c in 0..num_chunks {
            let chunk_start = c * chunk_len;
            let valid_in_chunk = valid_frames.saturating_sub(chunk_start).min(chunk_len);
            let keep_steps = post_cnn_len(valid_in_chunk);
            if keep_steps == 0 {
                continue;
            }
            let mut chunk_in = vec![0.0_f32; n_mels * chunk_len];
            for m in 0..n_mels {
                let src = &mel
                    [m * padded_frames + chunk_start..m * padded_frames + chunk_start + chunk_len];
                chunk_in[m * chunk_len..(m + 1) * chunk_len].copy_from_slice(src);
            }
            let (x1, h1, w1) = conv2d_3x3_s2_p1_gelu(
                &chunk_in,
                1,
                n_mels,
                chunk_len,
                &self.conv1_w,
                &self.conv1_b,
                ds_ch,
                threads,
            );
            let (x2, h2, w2) = conv2d_3x3_s2_p1_gelu(
                &x1,
                ds_ch,
                h1,
                w1,
                &self.conv2_w,
                &self.conv2_b,
                ds_ch,
                threads,
            );
            let (x3, freq_bins, time_steps) = conv2d_3x3_s2_p1_gelu(
                &x2,
                ds_ch,
                h2,
                w2,
                &self.conv3_w,
                &self.conv3_b,
                ds_ch,
                threads,
            );
            // Permute [ds_ch, freq_bins, time_steps] -> [time_steps, ds_ch * freq_bins]
            // (matching `conv_out.permute(0, 3, 1, 2).contiguous().view(..., conv_channels * freq_bins)`).
            let flat_dim = ds_ch * freq_bins;
            let mut flat = vec![0.0_f32; time_steps * flat_dim];
            let plane = freq_bins * time_steps;
            for t in 0..time_steps {
                let dst_t = &mut flat[t * flat_dim..(t + 1) * flat_dim];
                for ch in 0..ds_ch {
                    let ch_off = ch * plane;
                    let dst_ch = &mut dst_t[ch * freq_bins..(ch + 1) * freq_bins];
                    for f in 0..freq_bins {
                        dst_ch[f] = x3[ch_off + f * time_steps + t];
                    }
                }
            }
            let mut proj = self.conv_out.forward(&flat, time_steps, threads);
            for t in 0..time_steps {
                let pe = &self.pos_emb[t * d_model..(t + 1) * d_model];
                let dst = &mut proj[t * d_model..(t + 1) * d_model];
                for j in 0..d_model {
                    dst[j] += pe[j];
                }
            }
            let keep = keep_steps.min(time_steps);
            hidden.extend_from_slice(&proj[..keep * d_model]);
            total_tokens += keep;
        }

        let cu_seqlens =
            compute_audio_cu_seqlens(valid_frames, self.cfg.n_window_infer, self.cfg.n_window);
        let n_heads = self.cfg.encoder_attention_heads;
        let head_dim = d_model / n_heads;

        for layer in &self.layers {
            let norm1 = layer_norm(
                &hidden,
                &layer.self_attn_ln.weight,
                &layer.self_attn_ln.bias,
                total_tokens,
                d_model,
            );
            let q = layer.q_proj.forward(&norm1, total_tokens, threads);
            let k = layer.k_proj.forward(&norm1, total_tokens, threads);
            let v = layer.v_proj.forward(&norm1, total_tokens, threads);
            let ctx = windowed_bidir_attention(
                &q,
                &k,
                &v,
                &cu_seqlens,
                total_tokens,
                d_model,
                n_heads,
                head_dim,
                threads,
            );
            let attn_out = layer.out_proj.forward(&ctx, total_tokens, threads);
            for (h, a) in hidden.iter_mut().zip(attn_out.iter()) {
                *h += *a;
            }
            let norm2 = layer_norm(
                &hidden,
                &layer.final_ln.weight,
                &layer.final_ln.bias,
                total_tokens,
                d_model,
            );
            let mut ffn = layer.fc1.forward(&norm2, total_tokens, threads);
            for x in &mut ffn {
                *x = gelu_exact(*x);
            }
            let ffn_out = layer.fc2.forward(&ffn, total_tokens, threads);
            for (h, f) in hidden.iter_mut().zip(ffn_out.iter()) {
                *h += *f;
            }
        }

        let normed = layer_norm(
            &hidden,
            &self.ln_post.weight,
            &self.ln_post.bias,
            total_tokens,
            d_model,
        );
        let mut mid = self.proj_l1.forward(&normed, total_tokens, threads);
        for x in &mut mid {
            *x = gelu_exact(*x);
        }
        let projected = self.proj_l2.forward(&mid, total_tokens, threads);
        Ok((projected, total_tokens))
    }
}

/// Bidirectional multi-head self-attention independently inside each `[cu[i], cu[i+1])` window.
#[allow(clippy::too_many_arguments)]
fn windowed_bidir_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    cu_seqlens: &[usize],
    total_len: usize,
    d_model: usize,
    n_heads: usize,
    head_dim: usize,
    threads: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; total_len * d_model];
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let n_threads = threads.clamp(1, n_heads.max(1));

    for win in cu_seqlens.windows(2) {
        let start = win[0].min(total_len);
        let end = win[1].min(total_len);
        let wlen = end.saturating_sub(start);
        if wlen == 0 {
            continue;
        }
        let chunk_h = n_heads.div_ceil(n_threads);
        let mut head_outs = vec![vec![0.0_f32; wlen * head_dim]; n_heads];
        std::thread::scope(|s| {
            for (ti, h_chunk) in head_outs.chunks_mut(chunk_h).enumerate() {
                let h0 = ti * chunk_h;
                s.spawn(move || {
                    let mut scores = vec![0.0_f32; wlen];
                    for (local_h, h_out) in h_chunk.iter_mut().enumerate() {
                        let h = h0 + local_h;
                        let h_off = h * head_dim;
                        for qi in 0..wlen {
                            let q_row = &q[(start + qi) * d_model + h_off
                                ..(start + qi) * d_model + h_off + head_dim];
                            let mut max_s = f32::NEG_INFINITY;
                            for ki in 0..wlen {
                                let k_row = &k[(start + ki) * d_model + h_off
                                    ..(start + ki) * d_model + h_off + head_dim];
                                let mut dot = 0.0_f32;
                                for d in 0..head_dim {
                                    dot += q_row[d] * k_row[d];
                                }
                                let sv = dot * scale;
                                scores[ki] = sv;
                                if sv > max_s {
                                    max_s = sv;
                                }
                            }
                            let mut sum_e = 0.0_f32;
                            for sc in &mut scores {
                                *sc = (*sc - max_s).exp();
                                sum_e += *sc;
                            }
                            let inv = 1.0 / sum_e.max(1e-20);
                            let dst = &mut h_out[qi * head_dim..(qi + 1) * head_dim];
                            dst.fill(0.0);
                            for ki in 0..wlen {
                                let p = scores[ki] * inv;
                                let v_row = &v[(start + ki) * d_model + h_off
                                    ..(start + ki) * d_model + h_off + head_dim];
                                for d in 0..head_dim {
                                    dst[d] += p * v_row[d];
                                }
                            }
                        }
                    }
                });
            }
        });
        for (h, src_h) in head_outs.iter().enumerate().take(n_heads) {
            let h_off = h * head_dim;
            for qi in 0..wlen {
                out[(start + qi) * d_model + h_off..(start + qi) * d_model + h_off + head_dim]
                    .copy_from_slice(&src_h[qi * head_dim..(qi + 1) * head_dim]);
            }
        }
    }
    out
}
