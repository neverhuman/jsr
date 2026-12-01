//! Pure-Rust SafeTensors `WhisperForConditionalGeneration` engine supporting
//! `#2 TheStageAI/thewhisper-large-v3-turbo` (`32E / 4D`, 128-bin Mel, KV-cached autoregressive
//! decoder, exact calibrated per-token/word log-probs, and `no_speech_prob`).
#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::infer::whisper_attn::{
    decoder_cross_attention_step, decoder_self_attention_step, encoder_self_attention, load_lin,
    load_ln, LayerKvCache, LayerNormWeights, WhisperConfig,
};
use crate::infer::{estimate_compression_ratio, TeacherEngine, TeacherOutput};
use crate::math::{
    conv1d_k3_p1, gelu_exact, layer_norm, linear_f32_mt, log_softmax_argmax, Linear, PrecisionMode,
};
use crate::mel::{WhisperMelFrontend, WHISPER_FRAMES};
use crate::safetensors_io::SafeTensorsStore;
use crate::tokenizer::{HfBpeTokenizer, ScoredToken};
use crate::TeacherError;

struct EncoderLayer {
    self_attn_ln: LayerNormWeights,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    final_ln: LayerNormWeights,
    fc1: Linear,
    fc2: Linear,
}

struct DecoderLayer {
    self_attn_ln: LayerNormWeights,
    self_q: Linear,
    self_k: Linear,
    self_v: Linear,
    self_out: Linear,
    cross_attn_ln: LayerNormWeights,
    cross_q: Linear,
    cross_k: Linear,
    cross_v: Linear,
    cross_out: Linear,
    final_ln: LayerNormWeights,
    fc1: Linear,
    fc2: Linear,
}

/// Complete pure-Rust SafeTensors Whisper teacher engine.
pub struct WhisperTeacher {
    model_id: String,
    model_rev: String,
    precision: PrecisionMode,
    threads: usize,
    cfg: WhisperConfig,
    mel: WhisperMelFrontend,
    tokenizer: HfBpeTokenizer,
    // Special token IDs resolved from tokenizer.json
    sot_id: u32,
    en_id: Option<u32>,
    transcribe_id: Option<u32>,
    notimestamps_id: Option<u32>,
    nospeech_id: Option<u32>,
    eos_id: u32,
    // Encoder weights
    conv1_w: Vec<f32>,
    conv1_b: Vec<f32>,
    conv2_w: Vec<f32>,
    conv2_b: Vec<f32>,
    enc_pos: Vec<f32>,
    enc_layers: Vec<EncoderLayer>,
    enc_ln: LayerNormWeights,
    // Decoder weights (embed_tokens tied with LM head)
    dec_embed_tokens: Vec<f32>,
    dec_embed_positions: Vec<f32>,
    dec_layers: Vec<DecoderLayer>,
    dec_ln: LayerNormWeights,
}

impl WhisperTeacher {
    pub fn load(
        model_id: &str,
        model_rev: &str,
        model_dir: &Path,
        precision: PrecisionMode,
        threads: usize,
    ) -> Result<Self, TeacherError> {
        let cfg_raw = fs::read_to_string(model_dir.join("config.json"))?;
        let cfg: WhisperConfig = serde_json::from_str(&cfg_raw)?;
        let tokenizer = HfBpeTokenizer::from_model_dir(model_dir)?;
        let st = SafeTensorsStore::open(model_dir)?;

        let (_, conv1_w) = st.read_f32("model.encoder.conv1.weight")?;
        let (_, conv1_b) = st.read_f32("model.encoder.conv1.bias")?;
        let (_, conv2_w) = st.read_f32("model.encoder.conv2.weight")?;
        let (_, conv2_b) = st.read_f32("model.encoder.conv2.bias")?;
        let (_, enc_pos) = st.read_f32("model.encoder.embed_positions.weight")?;
        let enc_ln = load_ln(&st, "model.encoder.layer_norm")?;

        let mut enc_layers = Vec::with_capacity(cfg.encoder_layers);
        for i in 0..cfg.encoder_layers {
            let p = format!("model.encoder.layers.{i}");
            enc_layers.push(EncoderLayer {
                self_attn_ln: load_ln(&st, &format!("{p}.self_attn_layer_norm"))?,
                q_proj: load_lin(&st, &format!("{p}.self_attn.q_proj"), true, precision)?,
                k_proj: load_lin(&st, &format!("{p}.self_attn.k_proj"), false, precision)?,
                v_proj: load_lin(&st, &format!("{p}.self_attn.v_proj"), true, precision)?,
                out_proj: load_lin(&st, &format!("{p}.self_attn.out_proj"), true, precision)?,
                final_ln: load_ln(&st, &format!("{p}.final_layer_norm"))?,
                fc1: load_lin(&st, &format!("{p}.fc1"), true, precision)?,
                fc2: load_lin(&st, &format!("{p}.fc2"), true, precision)?,
            });
        }

        let (_, dec_embed_tokens) = st.read_f32("model.decoder.embed_tokens.weight")?;
        let (_, dec_embed_positions) = st.read_f32("model.decoder.embed_positions.weight")?;
        let dec_ln = load_ln(&st, "model.decoder.layer_norm")?;

        let mut dec_layers = Vec::with_capacity(cfg.decoder_layers);
        for i in 0..cfg.decoder_layers {
            let p = format!("model.decoder.layers.{i}");
            dec_layers.push(DecoderLayer {
                self_attn_ln: load_ln(&st, &format!("{p}.self_attn_layer_norm"))?,
                self_q: load_lin(&st, &format!("{p}.self_attn.q_proj"), true, precision)?,
                self_k: load_lin(&st, &format!("{p}.self_attn.k_proj"), false, precision)?,
                self_v: load_lin(&st, &format!("{p}.self_attn.v_proj"), true, precision)?,
                self_out: load_lin(&st, &format!("{p}.self_attn.out_proj"), true, precision)?,
                cross_attn_ln: load_ln(&st, &format!("{p}.encoder_attn_layer_norm"))?,
                cross_q: load_lin(&st, &format!("{p}.encoder_attn.q_proj"), true, precision)?,
                cross_k: load_lin(&st, &format!("{p}.encoder_attn.k_proj"), false, precision)?,
                cross_v: load_lin(&st, &format!("{p}.encoder_attn.v_proj"), true, precision)?,
                cross_out: load_lin(&st, &format!("{p}.encoder_attn.out_proj"), true, precision)?,
                final_ln: load_ln(&st, &format!("{p}.final_layer_norm"))?,
                fc1: load_lin(&st, &format!("{p}.fc1"), true, precision)?,
                fc2: load_lin(&st, &format!("{p}.fc2"), true, precision)?,
            });
        }

        let sot_id = tokenizer
            .token_id("<|startoftranscript|>")
            .unwrap_or(cfg.decoder_start_token_id);
        let eos_id = tokenizer
            .token_id("<|endoftext|>")
            .unwrap_or(cfg.eos_token_id);
        let en_id = tokenizer.token_id("<|en|>");
        let transcribe_id = tokenizer.token_id("<|transcribe|>");
        let notimestamps_id = tokenizer.token_id("<|notimestamps|>");
        let nospeech_id = tokenizer.token_id("<|nospeech|>");
        let mel = WhisperMelFrontend::new(cfg.num_mel_bins);

        Ok(Self {
            model_id: model_id.to_owned(),
            model_rev: model_rev.to_owned(),
            precision,
            threads: threads.max(1),
            cfg,
            mel,
            tokenizer,
            sot_id,
            en_id,
            transcribe_id,
            notimestamps_id,
            nospeech_id,
            eos_id,
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            enc_pos,
            enc_layers,
            enc_ln,
            dec_embed_tokens,
            dec_embed_positions,
            dec_layers,
            dec_ln,
        })
    }

    /// Encode `[num_mel_bins, n_frames]` log-Mel features -> `[n_frames / 2, d_model]`.
    pub fn encode_mel(&self, mel: &[f32], n_frames: usize) -> Vec<f32> {
        let d = self.cfg.d_model;
        let mut h1 = conv1d_k3_p1(
            mel,
            self.cfg.num_mel_bins,
            n_frames,
            &self.conv1_w,
            &self.conv1_b,
            d,
            1,
            self.threads,
        );
        for v in &mut h1 {
            *v = gelu_exact(*v);
        }
        let mut h2 = conv1d_k3_p1(
            &h1,
            d,
            n_frames,
            &self.conv2_w,
            &self.conv2_b,
            d,
            2,
            self.threads,
        );
        for v in &mut h2 {
            *v = gelu_exact(*v);
        }
        let t = n_frames / 2;
        // Transpose `[d, t]` -> `[t, d]` and add sinusoidal positional embeddings.
        let mut x = vec![0.0_f32; t * d];
        for pos in 0..t {
            for ch in 0..d {
                x[pos * d + ch] = h2[ch * t + pos] + self.enc_pos[pos * d + ch];
            }
        }
        for layer in &self.enc_layers {
            let normed = layer_norm(
                &x,
                &layer.self_attn_ln.weight,
                &layer.self_attn_ln.bias,
                t,
                d,
            );
            let attn = encoder_self_attention(
                &normed,
                t,
                d,
                self.cfg.encoder_attention_heads,
                &layer.q_proj,
                &layer.k_proj,
                &layer.v_proj,
                &layer.out_proj,
                self.threads,
            );
            for (xv, av) in x.iter_mut().zip(attn.iter()) {
                *xv += *av;
            }
            let normed2 = layer_norm(&x, &layer.final_ln.weight, &layer.final_ln.bias, t, d);
            let mut ff = layer.fc1.forward(&normed2, t, self.threads);
            for v in &mut ff {
                *v = gelu_exact(*v);
            }
            let ff2 = layer.fc2.forward(&ff, t, self.threads);
            for (xv, fv) in x.iter_mut().zip(ff2.iter()) {
                *xv += *fv;
            }
        }
        layer_norm(&x, &self.enc_ln.weight, &self.enc_ln.bias, t, d)
    }

    /// Run one incremental decoder step for `token_id` at `pos`, returning `[vocab_size]` logits.
    fn decode_step(
        &self,
        token_id: u32,
        pos: usize,
        enc_out: &[f32],
        enc_len: usize,
        caches: &mut [LayerKvCache],
    ) -> Vec<f32> {
        let d = self.cfg.d_model;
        let tid = (token_id as usize).min(self.cfg.vocab_size - 1);
        let mut x = vec![0.0_f32; d];
        let tok_emb = &self.dec_embed_tokens[tid * d..(tid + 1) * d];
        let pos_emb = &self.dec_embed_positions[pos * d..(pos + 1) * d];
        for i in 0..d {
            x[i] = tok_emb[i] + pos_emb[i];
        }

        for (layer, cache) in self.dec_layers.iter().zip(caches.iter_mut()) {
            let n1 = layer_norm(
                &x,
                &layer.self_attn_ln.weight,
                &layer.self_attn_ln.bias,
                1,
                d,
            );
            let sa = decoder_self_attention_step(
                &n1,
                d,
                self.cfg.decoder_attention_heads,
                &layer.self_q,
                &layer.self_k,
                &layer.self_v,
                &layer.self_out,
                cache,
                self.threads,
            );
            for (xv, sv) in x.iter_mut().zip(sa.iter()) {
                *xv += *sv;
            }
            let n2 = layer_norm(
                &x,
                &layer.cross_attn_ln.weight,
                &layer.cross_attn_ln.bias,
                1,
                d,
            );
            let ca = decoder_cross_attention_step(
                &n2,
                enc_out,
                enc_len,
                d,
                self.cfg.decoder_attention_heads,
                &layer.cross_q,
                &layer.cross_k,
                &layer.cross_v,
                &layer.cross_out,
                cache,
                self.threads,
            );
            for (xv, cv) in x.iter_mut().zip(ca.iter()) {
                *xv += *cv;
            }
            let n3 = layer_norm(&x, &layer.final_ln.weight, &layer.final_ln.bias, 1, d);
            let mut ff = layer.fc1.forward(&n3, 1, self.threads);
            for v in &mut ff {
                *v = gelu_exact(*v);
            }
            let ff2 = layer.fc2.forward(&ff, 1, self.threads);
            for (xv, fv) in x.iter_mut().zip(ff2.iter()) {
                *xv += *fv;
            }
        }
        let final_h = layer_norm(&x, &self.dec_ln.weight, &self.dec_ln.bias, 1, d);
        linear_f32_mt(
            &final_h,
            1,
            d,
            &self.dec_embed_tokens,
            self.cfg.vocab_size,
            None,
            self.threads,
        )
    }

    /// Mask special/timestamp tokens (matching HF Whisper `notimestamps` + `begin_suppress_tokens`).
    fn mask_decode_logits(&self, logits: &mut [f32], step: usize) {
        let suppress_from = self.sot_id as usize;
        for (id, val) in logits.iter_mut().enumerate().skip(suppress_from) {
            if id as u32 != self.eos_id {
                *val = f32::NEG_INFINITY;
            }
        }
        if step == 0 && logits.len() > 220 {
            logits[220] = f32::NEG_INFINITY;
        }
    }

    /// Decode precomputed encoder features `[enc_len, d_model]` into text + calibrated probabilities.
    pub fn decode_encoder_features(
        &self,
        enc_out: &[f32],
        enc_len: usize,
        started: Instant,
    ) -> TeacherOutput {
        let mut caches = vec![LayerKvCache::default(); self.cfg.decoder_layers];
        let mut prefix = vec![self.sot_id];
        if let Some(en) = self.en_id {
            prefix.push(en);
        }
        if let Some(tr) = self.transcribe_id {
            prefix.push(tr);
        }
        if let Some(nt) = self.notimestamps_id {
            prefix.push(nt);
        }

        let mut no_speech_prob = None;
        let mut last_logits = Vec::new();
        for (pos, &tok) in prefix.iter().enumerate() {
            last_logits = self.decode_step(tok, pos, enc_out, enc_len, &mut caches);
            if pos == 0 {
                if let Some(nsp_id) = self.nospeech_id {
                    let (lps, _, _) = log_softmax_argmax(&last_logits);
                    if let Some(&lp) = lps.get(nsp_id as usize) {
                        no_speech_prob = Some(lp.exp().clamp(0.0, 1.0));
                    }
                }
            }
        }

        let max_new = self
            .cfg
            .max_target_positions
            .saturating_sub(prefix.len())
            .min(224);
        let mut emitted: Vec<ScoredToken> = Vec::new();
        for (step, pos) in (0..max_new).zip(prefix.len()..) {
            self.mask_decode_logits(&mut last_logits, step);
            let (lps, argmax, prob) = log_softmax_argmax(&last_logits);
            let next_id = argmax as u32;
            if next_id == self.eos_id {
                break;
            }
            emitted.push(ScoredToken {
                id: next_id,
                prob,
                logprob: lps[argmax],
            });
            if step + 1 >= max_new || pos + 1 >= self.cfg.max_target_positions {
                break;
            }
            last_logits = self.decode_step(next_id, pos, enc_out, enc_len, &mut caches);
        }

        let (text, word_scores) = self.tokenizer.decode_with_word_scores(&emitted);
        let (avg_logprob, mean_token_prob, min_token_prob) = summarize_tokens(&emitted);
        let compression_ratio = estimate_compression_ratio(&text);

        TeacherOutput {
            text,
            tokens: emitted,
            word_scores,
            mean_token_prob,
            min_token_prob,
            avg_logprob,
            no_speech_prob,
            compression_ratio,
            infer_ms: started.elapsed().as_millis() as u64,
        }
    }
}

impl TeacherEngine for WhisperTeacher {
    fn model_id(&self) -> &str {
        &self.model_id
    }
    fn model_rev(&self) -> &str {
        &self.model_rev
    }
    fn precision(&self) -> PrecisionMode {
        self.precision
    }

    fn transcribe_pcm16k(&mut self, pcm_16k: &[i16]) -> Result<TeacherOutput, TeacherError> {
        let started = Instant::now();
        let chunk_samples = 480_000;
        if pcm_16k.len() <= chunk_samples {
            let mel = self.mel.compute_30s(pcm_16k);
            let enc_out = self.encode_mel(&mel, WHISPER_FRAMES);
            return Ok(self.decode_encoder_features(&enc_out, WHISPER_FRAMES / 2, started));
        }
        let mut texts = Vec::new();
        let mut tokens = Vec::new();
        let mut word_scores = Vec::new();
        let mut max_nsp: Option<f32> = None;
        for chunk in pcm_16k.chunks(chunk_samples) {
            let mel = self.mel.compute_30s(chunk);
            let enc_out = self.encode_mel(&mel, WHISPER_FRAMES);
            let out = self.decode_encoder_features(&enc_out, WHISPER_FRAMES / 2, started);
            if !out.text.is_empty() {
                texts.push(out.text);
            }
            tokens.extend(out.tokens);
            word_scores.extend(out.word_scores);
            if let Some(nsp) = out.no_speech_prob {
                max_nsp = Some(max_nsp.map_or(nsp, |cur| cur.max(nsp)));
            }
        }
        let text = texts.join(" ");
        let (avg_logprob, mean_token_prob, min_token_prob) = summarize_tokens(&tokens);
        let compression_ratio = estimate_compression_ratio(&text);
        Ok(TeacherOutput {
            text,
            tokens,
            word_scores,
            mean_token_prob,
            min_token_prob,
            avg_logprob,
            no_speech_prob: max_nsp,
            compression_ratio,
            infer_ms: started.elapsed().as_millis() as u64,
        })
    }
}

fn summarize_tokens(emitted: &[ScoredToken]) -> (f32, f32, f32) {
    if emitted.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let sum_lp: f64 = emitted.iter().map(|t| f64::from(t.logprob)).sum();
    let avg_lp = (sum_lp / emitted.len() as f64) as f32;
    let min_p = emitted.iter().map(|t| t.prob).fold(1.0_f32, f32::min);
    (avg_lp, avg_lp.exp().clamp(0.0, 1.0), min_p)
}
