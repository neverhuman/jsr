//! Reference-blind open-weight ASR teacher inference trait and native pure-Rust backends.
//!
//! Boundary invariant (`docs/boundaries.md`): inference engines accept ONLY 16 kHz mono PCM16
//! audio and never receive reference prompts or labels.
#![forbid(unsafe_code)]

pub mod qwen3_asr;
mod qwen3_audio;
mod qwen3_llm;
pub(crate) mod qwen3_math;
pub mod whisper;
mod whisper_attn;

use std::path::Path;

use ultra_personal::TeacherWordScore;

use crate::math::PrecisionMode;
use crate::registry::{ArchFamily, TeacherModelSpec};
use crate::tokenizer::ScoredToken;
use crate::TeacherError;

/// Reference-blind transcription result plus calibrated token/word confidence metrics.
#[derive(Debug, Clone)]
pub struct TeacherOutput {
    pub text: String,
    pub tokens: Vec<ScoredToken>,
    pub word_scores: Vec<TeacherWordScore>,
    pub mean_token_prob: f32,
    pub min_token_prob: f32,
    pub avg_logprob: f32,
    pub no_speech_prob: Option<f32>,
    pub compression_ratio: f32,
    pub infer_ms: u64,
}

/// Strictly reference-blind ASR teacher engine contract.
pub trait TeacherEngine {
    fn model_id(&self) -> &str;
    fn model_rev(&self) -> &str;
    fn precision(&self) -> PrecisionMode;
    fn transcribe_pcm16k(&mut self, pcm_16k: &[i16]) -> Result<TeacherOutput, TeacherError>;
}

/// Load a native pure-Rust SafeTensors teacher engine from a verified downloaded directory.
pub fn load_teacher_engine(
    spec: &TeacherModelSpec,
    model_dir: &Path,
    rev: &str,
    precision: PrecisionMode,
    threads: usize,
) -> Result<Box<dyn TeacherEngine>, TeacherError> {
    match spec.arch {
        ArchFamily::Whisper => {
            let engine =
                whisper::WhisperTeacher::load(spec.alias, rev, model_dir, precision, threads)?;
            Ok(Box::new(engine))
        }
        ArchFamily::Qwen3Asr => {
            let engine =
                qwen3_asr::Qwen3AsrTeacher::load(spec.alias, rev, model_dir, precision, threads)?;
            Ok(Box::new(engine))
        }
        other => Err(TeacherError::Config(format!(
            "native Rust inference for architecture '{}' ({}) is scheduled for Phase 3; currently supported: whisper, qwen3_asr",
            other.as_str(),
            spec.alias
        ))),
    }
}

/// Estimate text zlib-like repetition/compression ratio without external crates (catches
/// Whisper hallucination loops such as repeated phrases cleanly).
pub fn estimate_compression_ratio(text: &str) -> f32 {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() < 6 {
        return 1.0;
    }
    let mut bigrams = std::collections::BTreeSet::new();
    let total_bi = words.len() - 1;
    for w in words.windows(2) {
        bigrams.insert((w[0].to_ascii_lowercase(), w[1].to_ascii_lowercase()));
    }
    let unique_bi = bigrams.len().max(1);
    (total_bi as f32) / (unique_bi as f32)
}
