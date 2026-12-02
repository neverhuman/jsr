//! Pure-Rust SafeTensors `Qwen3` causal decoder (`28L, d=2048, 16Q/8KV GQA, hd=128`,
//! per-head QK-RMSNorm, NeoX RoPE `θ=1e6`, SwiGLU MLP, KV-cache, and 8-way sharded tied LM head).
#![forbid(unsafe_code)]

use serde::Deserialize;

use crate::infer::qwen3_math::{
    apply_rope_neox_inplace, rms_norm_inplace, rms_norm_rows, silu_mul_inplace,
};
use crate::infer::whisper_attn::load_lin;
use crate::math::{Linear, PrecisionMode};
use crate::safetensors_io::{bf16_to_f32, f16_to_f32, f32_to_bf16, SafeTensorsStore, StDtype};
use crate::TeacherError;

const LM_HEAD_SHARDS: usize = 8;

#[derive(Debug, Clone, Deserialize, Default)]
pub struct RopeParams {
    #[serde(default)]
    pub rope_theta: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub rope_parameters: Option<RopeParams>,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
}

fn default_rms_eps() -> f64 {
    1e-6
}
fn default_true() -> bool {
    true
}

impl Qwen3TextConfig {
    pub fn effective_rope_theta(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .and_then(|r| r.rope_theta)
            .or(self.rope_theta)
            .unwrap_or(1_000_000.0)
    }
}

struct Qwen3Layer {
    input_ln: Vec<f32>,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_ln: Vec<f32>,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

#[derive(Default)]
struct LayerKv {
    /// Cached keys: `[seq_len, n_kv_heads * head_dim]`
    k: Vec<f32>,
    /// Cached values: `[seq_len, n_kv_heads * head_dim]`
    v: Vec<f32>,
    len: usize,
}

/// Per-clip KV cache across all `num_hidden_layers`.
pub struct Qwen3KvCache {
    layers: Vec<LayerKv>,
}

impl Qwen3KvCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: (0..num_layers).map(|_| LayerKv::default()).collect(),
        }
    }
}

/// Pure-Rust `model.language_model` decoder with BF16 embedding table + sharded tied LM head.
pub struct Qwen3Decoder {
    cfg: Qwen3TextConfig,
    /// Compact `[vocab_size, hidden_size]` BF16 token embedding table (`~622 MiB` for 151k × 2048).
    embed_bf16: Vec<u16>,
    layers: Vec<Qwen3Layer>,
    final_norm: Vec<f32>,
    /// Tied or untied LM head split into `<= 8` output-row shards for multi-threaded `rows=1` decode.
    lm_head_shards: Vec<(usize, Linear)>,
}

impl Qwen3Decoder {
    pub fn load(
        st: &SafeTensorsStore,
        cfg: Qwen3TextConfig,
        precision: PrecisionMode,
    ) -> Result<Self, TeacherError> {
        let embed_bf16 = load_tensor_as_bf16(st, "model.language_model.embed_tokens.weight")?;
        let (_, final_norm) = st.read_f32("model.language_model.norm.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.language_model.layers.{i}");
            let (_, input_ln) = st.read_f32(&format!("{p}.input_layernorm.weight"))?;
            let (_, post_ln) = st.read_f32(&format!("{p}.post_attention_layernorm.weight"))?;
            let (_, q_norm) = st.read_f32(&format!("{p}.self_attn.q_norm.weight"))?;
            let (_, k_norm) = st.read_f32(&format!("{p}.self_attn.k_norm.weight"))?;
            layers.push(Qwen3Layer {
                input_ln,
                q_proj: load_lin(st, &format!("{p}.self_attn.q_proj"), false, precision)?,
                k_proj: load_lin(st, &format!("{p}.self_attn.k_proj"), false, precision)?,
                v_proj: load_lin(st, &format!("{p}.self_attn.v_proj"), false, precision)?,
                o_proj: load_lin(st, &format!("{p}.self_attn.o_proj"), false, precision)?,
                q_norm,
                k_norm,
                post_ln,
                gate_proj: load_lin(st, &format!("{p}.mlp.gate_proj"), false, precision)?,
                up_proj: load_lin(st, &format!("{p}.mlp.up_proj"), false, precision)?,
                down_proj: load_lin(st, &format!("{p}.mlp.down_proj"), false, precision)?,
            });
        }

        let lm_bf16 = if !cfg.tie_word_embeddings && st.tensors.contains_key("lm_head.weight") {
            Some(load_tensor_as_bf16(st, "lm_head.weight")?)
        } else {
            None
        };
        let head_src = lm_bf16.as_deref().unwrap_or(&embed_bf16);
        let lm_head_shards =
            build_lm_head_shards(head_src, cfg.vocab_size, cfg.hidden_size, precision);

        Ok(Self {
            cfg,
            embed_bf16,
            layers,
            final_norm,
            lm_head_shards,
        })
    }

    pub fn cfg(&self) -> &Qwen3TextConfig {
        &self.cfg
    }

    /// Look up one token's `[hidden_size]` embedding vector decoded from compact BF16.
    pub fn embed_token(&self, id: u32) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let idx = (id as usize).min(self.cfg.vocab_size.saturating_sub(1));
        let row = &self.embed_bf16[idx * h..(idx + 1) * h];
        row.iter().map(|&b| bf16_to_f32(b)).collect()
    }

    /// Forward `seq_len` input embeddings `[seq_len, hidden_size]` through all 28 layers,
    /// updating `cache`, and return final-token logits `[vocab_size]`.
    pub fn forward_and_logits(
        &self,
        embeds: &[f32],
        seq_len: usize,
        cache: &mut Qwen3KvCache,
        threads: usize,
    ) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let n_q = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let q_dim = n_q * hd;
        let kv_dim = n_kv * hd;
        let eps = self.cfg.rms_norm_eps;
        let rope_theta = self.cfg.effective_rope_theta();

        let mut hidden = embeds.to_vec();

        for (li, layer) in self.layers.iter().enumerate() {
            let kv = &mut cache.layers[li];
            let pos0 = kv.len;

            let norm1 = rms_norm_rows(&hidden, &layer.input_ln, seq_len, h, eps);
            let mut q = layer.q_proj.forward(&norm1, seq_len, threads);
            let mut k = layer.k_proj.forward(&norm1, seq_len, threads);
            let v = layer.v_proj.forward(&norm1, seq_len, threads);

            // Qwen3 per-head QK-RMSNorm followed by NeoX RoPE.
            for t in 0..seq_len {
                let pos = pos0 + t;
                let qt = &mut q[t * q_dim..(t + 1) * q_dim];
                for head in 0..n_q {
                    let sl = &mut qt[head * hd..(head + 1) * hd];
                    rms_norm_inplace(sl, &layer.q_norm, eps);
                    apply_rope_neox_inplace(sl, pos, rope_theta);
                }
                let kt = &mut k[t * kv_dim..(t + 1) * kv_dim];
                for head in 0..n_kv {
                    let sl = &mut kt[head * hd..(head + 1) * hd];
                    rms_norm_inplace(sl, &layer.k_norm, eps);
                    apply_rope_neox_inplace(sl, pos, rope_theta);
                }
            }

            kv.k.extend_from_slice(&k);
            kv.v.extend_from_slice(&v);
            kv.len += seq_len;

            let ctx = gqa_causal_attention(
                &q, &kv.k, &kv.v, seq_len, pos0, kv.len, n_q, n_kv, hd, threads,
            );
            let attn_out = layer.o_proj.forward(&ctx, seq_len, threads);
            for (dst, a) in hidden.iter_mut().zip(attn_out.iter()) {
                *dst += *a;
            }

            let norm2 = rms_norm_rows(&hidden, &layer.post_ln, seq_len, h, eps);
            let mut gate = layer.gate_proj.forward(&norm2, seq_len, threads);
            let up = layer.up_proj.forward(&norm2, seq_len, threads);
            silu_mul_inplace(&mut gate, &up);
            let mlp_out = layer.down_proj.forward(&gate, seq_len, threads);
            for (dst, m) in hidden.iter_mut().zip(mlp_out.iter()) {
                *dst += *m;
            }
        }

        let last_row = &hidden[(seq_len - 1) * h..seq_len * h];
        let normed_last = rms_norm_rows(last_row, &self.final_norm, 1, h, eps);
        self.project_lm_head(&normed_last, threads)
    }

    fn project_lm_head(&self, normed_last: &[f32], threads: usize) -> Vec<f32> {
        let vocab = self.cfg.vocab_size;
        let mut logits = vec![0.0_f32; vocab];
        if threads > 1 && self.lm_head_shards.len() > 1 {
            let shard_outs: Vec<(usize, Vec<f32>)> = std::thread::scope(|s| {
                let handles: Vec<_> = self
                    .lm_head_shards
                    .iter()
                    .map(|(offset, lin)| {
                        let off = *offset;
                        s.spawn(move || (off, lin.forward(normed_last, 1, 1)))
                    })
                    .collect();
                handles.into_iter().filter_map(|h| h.join().ok()).collect()
            });
            for (off, chunk) in shard_outs {
                logits[off..off + chunk.len()].copy_from_slice(&chunk);
            }
        } else {
            for (off, lin) in &self.lm_head_shards {
                let chunk = lin.forward(normed_last, 1, 1);
                logits[*off..*off + chunk.len()].copy_from_slice(&chunk);
            }
        }
        logits
    }
}

/// Multi-threaded grouped-query causal self-attention supporting both prefill and 1-step decode.
#[allow(clippy::too_many_arguments)]
fn gqa_causal_attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    seq_len: usize,
    pos0: usize,
    kv_len: usize,
    n_q: usize,
    n_kv: usize,
    hd: usize,
    threads: usize,
) -> Vec<f32> {
    let q_dim = n_q * hd;
    let kv_dim = n_kv * hd;
    let kv_rep = (n_q / n_kv).max(1);
    let scale = 1.0_f32 / (hd as f32).sqrt();
    let n_threads = threads.clamp(1, n_q.max(1));
    let chunk_h = n_q.div_ceil(n_threads);
    let mut head_outs = vec![vec![0.0_f32; seq_len * hd]; n_q];

    std::thread::scope(|s| {
        for (ti, h_chunk) in head_outs.chunks_mut(chunk_h).enumerate() {
            let h0 = ti * chunk_h;
            s.spawn(move || {
                let mut scores = vec![0.0_f32; kv_len];
                for (local_h, h_out) in h_chunk.iter_mut().enumerate() {
                    let h = h0 + local_h;
                    let kv_h = h / kv_rep;
                    let q_off = h * hd;
                    let kv_off = kv_h * hd;
                    for qi in 0..seq_len {
                        let valid_k = (pos0 + qi + 1).min(kv_len);
                        let q_row = &q[qi * q_dim + q_off..qi * q_dim + q_off + hd];
                        let mut max_s = f32::NEG_INFINITY;
                        for ki in 0..valid_k {
                            let k_row = &k_cache[ki * kv_dim + kv_off..ki * kv_dim + kv_off + hd];
                            let mut dot = 0.0_f32;
                            for d in 0..hd {
                                dot += q_row[d] * k_row[d];
                            }
                            let sv = dot * scale;
                            scores[ki] = sv;
                            if sv > max_s {
                                max_s = sv;
                            }
                        }
                        let mut sum_e = 0.0_f32;
                        for sc in &mut scores[..valid_k] {
                            *sc = (*sc - max_s).exp();
                            sum_e += *sc;
                        }
                        let inv = 1.0 / sum_e.max(1e-20);
                        let dst = &mut h_out[qi * hd..(qi + 1) * hd];
                        dst.fill(0.0);
                        for ki in 0..valid_k {
                            let p = scores[ki] * inv;
                            let v_row = &v_cache[ki * kv_dim + kv_off..ki * kv_dim + kv_off + hd];
                            for d in 0..hd {
                                dst[d] += p * v_row[d];
                            }
                        }
                    }
                }
            });
        }
    });

    let mut out = vec![0.0_f32; seq_len * q_dim];
    for (h, src_h) in head_outs.iter().enumerate().take(n_q) {
        let q_off = h * hd;
        for qi in 0..seq_len {
            out[qi * q_dim + q_off..qi * q_dim + q_off + hd]
                .copy_from_slice(&src_h[qi * hd..(qi + 1) * hd]);
        }
    }
    out
}

fn load_tensor_as_bf16(st: &SafeTensorsStore, name: &str) -> Result<Vec<u16>, TeacherError> {
    let (info, raw) = st.read_raw(name)?;
    let out = match info.dtype {
        StDtype::BF16 => raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect(),
        StDtype::F32 => raw
            .chunks_exact(4)
            .map(|c| f32_to_bf16(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect(),
        StDtype::F16 => raw
            .chunks_exact(2)
            .map(|c| f32_to_bf16(f16_to_f32(u16::from_le_bytes([c[0], c[1]]))))
            .collect(),
        other => {
            return Err(TeacherError::Format(format!(
                "tensor '{name}' has dtype {}, expected float",
                other.as_str()
            )));
        }
    };
    Ok(out)
}

fn build_lm_head_shards(
    bf16_weights: &[u16],
    vocab_size: usize,
    hidden_size: usize,
    precision: PrecisionMode,
) -> Vec<(usize, Linear)> {
    let n_shards = LM_HEAD_SHARDS.min(vocab_size.max(1));
    let rows_per_shard = vocab_size.div_ceil(n_shards);
    let mut shards = Vec::with_capacity(n_shards);
    let mut row0 = 0usize;
    while row0 < vocab_size {
        let rows = (vocab_size - row0).min(rows_per_shard);
        let slice = &bf16_weights[row0 * hidden_size..(row0 + rows) * hidden_size];
        let w_f32: Vec<f32> = slice.iter().map(|&b| bf16_to_f32(b)).collect();
        let lin = Linear::from_f32(rows, hidden_size, w_f32, None, precision);
        shards.push((row0, lin));
        row0 += rows;
    }
    shards
}
