//! Pure-Rust SafeTensors `Qwen3ASRForConditionalGeneration` offline teacher engine supporting
//! `#3 Musci-ASR-qwen-1019-hf`, `Oruk Fourier 2B`, `#5 OrukQwen-ASR-1.7B`, and `#9 Qwen3-ASR-1.7B`.
#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;
use std::time::Instant;

use serde::Deserialize;

use crate::infer::qwen3_audio::{Qwen3AudioConfig, Qwen3AudioEncoder};
use crate::infer::qwen3_llm::{Qwen3Decoder, Qwen3KvCache, Qwen3TextConfig};
use crate::infer::{estimate_compression_ratio, TeacherEngine, TeacherOutput};
use crate::math::{log_softmax_argmax, PrecisionMode};
use crate::mel::WhisperMelFrontend;
use crate::safetensors_io::SafeTensorsStore;
use crate::tokenizer::{HfBpeTokenizer, ScoredToken};
use crate::TeacherError;

const MIN_AUDIO_SAMPLES: usize = 8_000;
const MAX_DECODE_TOKENS: usize = 256;

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum EosSpec {
    One(u32),
    Many(Vec<u32>),
}

impl EosSpec {
    fn into_vec(self) -> Vec<u32> {
        match self {
            Self::One(v) => vec![v],
            Self::Many(vs) => vs,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3AsrConfig {
    pub audio_config: Qwen3AudioConfig,
    pub text_config: Qwen3TextConfig,
    #[serde(default = "default_audio_token_id")]
    pub audio_token_id: u32,
    #[serde(default)]
    eos_token_id: Option<EosSpec>,
}

fn default_audio_token_id() -> u32 {
    151_676
}

/// Complete pure-Rust SafeTensors `Qwen3-ASR` teacher engine.
pub struct Qwen3AsrTeacher {
    model_id: String,
    model_rev: String,
    precision: PrecisionMode,
    threads: usize,
    mel: WhisperMelFrontend,
    tokenizer: HfBpeTokenizer,
    audio_encoder: Qwen3AudioEncoder,
    decoder: Qwen3Decoder,
    prompt_prefix: Vec<u32>,
    prompt_suffix: Vec<u32>,
    eos_ids: Vec<u32>,
    asr_text_id: Option<u32>,
}

impl Qwen3AsrTeacher {
    pub fn load(
        model_id: &str,
        model_rev: &str,
        model_dir: &Path,
        precision: PrecisionMode,
        threads: usize,
    ) -> Result<Self, TeacherError> {
        let cfg_raw = fs::read_to_string(model_dir.join("config.json"))?;
        let cfg: Qwen3AsrConfig = serde_json::from_str(&cfg_raw)?;
        let tokenizer = HfBpeTokenizer::from_model_dir(model_dir)?;
        let st = SafeTensorsStore::open(model_dir)?;

        let mel = WhisperMelFrontend::new(cfg.audio_config.num_mel_bins);
        let audio_encoder = Qwen3AudioEncoder::load(&st, cfg.audio_config, precision)?;
        let decoder = Qwen3Decoder::load(&st, cfg.text_config, precision)?;

        let im_start = tokenizer.token_id("<|im_start|>").unwrap_or(151_644);
        let im_end = tokenizer.token_id("<|im_end|>").unwrap_or(151_645);
        let audio_start = tokenizer.token_id("<|audio_start|>").unwrap_or(151_669);
        let audio_end = tokenizer.token_id("<|audio_end|>").unwrap_or(151_670);
        let asr_text_id = tokenizer.token_id("<asr_text>");
        let tok_system = tokenizer.token_id("system").unwrap_or(8_948);
        let tok_user = tokenizer.token_id("user").unwrap_or(872);
        let tok_assistant = tokenizer.token_id("assistant").unwrap_or(77_091);
        let tok_nl = tokenizer.token_id("Ċ").unwrap_or(198);

        // Exact Qwen3-ASR chat_template.jinja prompt:
        // `<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>`
        // + [audio_embeds] +
        // `<|audio_end|><|im_end|>\n<|im_start|>assistant\n`
        let prompt_prefix = vec![
            im_start,
            tok_system,
            tok_nl,
            im_end,
            tok_nl,
            im_start,
            tok_user,
            tok_nl,
            audio_start,
        ];
        let prompt_suffix = vec![audio_end, im_end, tok_nl, im_start, tok_assistant, tok_nl];

        let mut eos_ids = cfg
            .eos_token_id
            .map(EosSpec::into_vec)
            .unwrap_or_else(|| vec![151_643, im_end]);
        if !eos_ids.contains(&im_end) {
            eos_ids.push(im_end);
        }

        Ok(Self {
            model_id: model_id.to_owned(),
            model_rev: model_rev.to_owned(),
            precision,
            threads: threads.max(1),
            mel,
            tokenizer,
            audio_encoder,
            decoder,
            prompt_prefix,
            prompt_suffix,
            eos_ids,
            asr_text_id,
        })
    }

    fn build_prefill_embeddings(
        &self,
        audio_embeds: &[f32],
        audio_tokens: usize,
    ) -> (Vec<f32>, usize) {
        let h = self.decoder.cfg().hidden_size;
        let total_len = self.prompt_prefix.len() + audio_tokens + self.prompt_suffix.len();
        let mut out = Vec::with_capacity(total_len * h);
        for &id in &self.prompt_prefix {
            out.extend_from_slice(&self.decoder.embed_token(id));
        }
        out.extend_from_slice(audio_embeds);
        for &id in &self.prompt_suffix {
            out.extend_from_slice(&self.decoder.embed_token(id));
        }
        (out, total_len)
    }
}

impl TeacherEngine for Qwen3AsrTeacher {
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
        let t0 = Instant::now();
        let chunk_len = self.audio_encoder.cfg().n_window * 2;
        let (mel, valid_frames, padded_frames) =
            self.mel
                .compute_variable_len(pcm_16k, MIN_AUDIO_SAMPLES, chunk_len);
        let (audio_embeds, audio_tokens) =
            self.audio_encoder
                .forward(&mel, valid_frames, padded_frames, self.threads)?;

        let (prefill_embeds, prefill_len) =
            self.build_prefill_embeddings(&audio_embeds, audio_tokens);
        let mut cache = Qwen3KvCache::new(self.decoder.cfg().num_hidden_layers);
        let mut logits =
            self.decoder
                .forward_and_logits(&prefill_embeds, prefill_len, &mut cache, self.threads);

        let mut all_generated: Vec<ScoredToken> = Vec::new();
        for _ in 0..MAX_DECODE_TOKENS {
            let (log_probs, best_idx, best_prob) = log_softmax_argmax(&logits);
            let next_id = best_idx as u32;
            if self.eos_ids.contains(&next_id) {
                break;
            }
            all_generated.push(ScoredToken {
                id: next_id,
                prob: best_prob,
                logprob: log_probs[best_idx],
            });
            // Guard against pathological 8-token repetition loops.
            if all_generated.len() >= 12 {
                let tail = &all_generated[all_generated.len() - 6..];
                if tail.iter().all(|t| t.id == next_id) {
                    break;
                }
            }
            let next_emb = self.decoder.embed_token(next_id);
            logits = self
                .decoder
                .forward_and_logits(&next_emb, 1, &mut cache, self.threads);
        }

        let (prefix_text, speech_tokens) =
            split_qwen3_asr_tokens(&self.tokenizer, &all_generated, self.asr_text_id);
        let (raw_text, word_scores) = self.tokenizer.decode_with_word_scores(&speech_tokens);
        let (text, is_empty_lang) = parse_qwen3_asr_text(&prefix_text, &raw_text);
        let no_speech_prob = Some(if is_empty_lang || text.is_empty() {
            0.95_f32
        } else {
            0.01_f32
        });

        let (mean_prob, min_prob, avg_lp) = if speech_tokens.is_empty() {
            (0.0, 0.0, -10.0)
        } else {
            let sum_p: f32 = speech_tokens.iter().map(|t| t.prob).sum();
            let min_p = speech_tokens.iter().map(|t| t.prob).fold(1.0_f32, f32::min);
            let sum_lp: f32 = speech_tokens.iter().map(|t| t.logprob).sum();
            let n = speech_tokens.len() as f32;
            (sum_p / n, min_p, sum_lp / n)
        };
        let compression_ratio = estimate_compression_ratio(&text);

        Ok(TeacherOutput {
            text,
            tokens: speech_tokens,
            word_scores,
            mean_token_prob: mean_prob,
            min_token_prob: min_prob,
            avg_logprob: avg_lp,
            no_speech_prob,
            compression_ratio,
            infer_ms: t0.elapsed().as_millis() as u64,
        })
    }
}

/// Split Qwen3-ASR's `language <LANG><asr_text><transcript>` token stream at `<asr_text>`.
pub(crate) fn split_qwen3_asr_tokens(
    tokenizer: &HfBpeTokenizer,
    generated: &[ScoredToken],
    asr_text_id: Option<u32>,
) -> (String, Vec<ScoredToken>) {
    if let Some(marker_id) = asr_text_id {
        if let Some(pos) = generated.iter().position(|t| t.id == marker_id) {
            let pre_ids: Vec<u32> = generated[..pos].iter().map(|t| t.id).collect();
            let prefix = tokenizer.decode_skip_special(&pre_ids);
            return (prefix, generated[pos + 1..].to_vec());
        }
    }
    (String::new(), generated.to_vec())
}

/// Extract clean spoken transcript and detect `"language None"` non-speech sentinel.
pub(crate) fn parse_qwen3_asr_text(prefix: &str, body: &str) -> (String, bool) {
    if !prefix.is_empty() {
        let is_none = prefix.trim().eq_ignore_ascii_case("language none");
        return (body.trim().to_owned(), is_none);
    }
    if let Some((pre, rest)) = body.split_once("<asr_text>") {
        let is_none = pre.trim().eq_ignore_ascii_case("language none");
        return (rest.trim().to_owned(), is_none);
    }
    (body.trim().to_owned(), false)
}

#[cfg(test)]
#[path = "qwen3_asr_tests.rs"]
mod tests;
