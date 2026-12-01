//! 4-tier rapid-read prompt bank, deterministic leak-proof train/dev/seal splitting,
//! local personal corpus importer, and active error-weighted + 20% random probe scheduler.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::text::{
    extract_subword_units, normalise_text, normalise_words, sha256_hex, word_six_grams,
};

/// Stratified dataset split assigned deterministically by `family_id`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DataSplit {
    Train,
    Dev,
    Seal,
}

/// Prompt tier in the 4-tier rapid-read curriculum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PromptTier {
    /// Tier 1: Phonetic & BPE-500 core short single-breath sentences.
    CorePhonetic = 1,
    /// Tier 2: Fast-speech contractions, minimal pairs, numbers/versions, CLI drills.
    FastStress = 2,
    /// Tier 3: User-ingested local domain text (notes, markdown, git commits).
    PersonalDomain = 3,
    /// Tier 4: Error-targeted active drills.
    ErrorDrill = 4,
}

impl PromptTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::CorePhonetic => "Tier 1: Core",
            Self::FastStress => "Tier 2: Stress",
            Self::PersonalDomain => "Tier 3: Mine",
            Self::ErrorDrill => "Tier 4: Drill",
        }
    }
}

/// How the scheduler selected a prompt (separates unbiased random probes from active picks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SamplingKind {
    Active,
    RandomProbe,
}

/// One readable prompt with decoupled display and unambiguous spoken form.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptItem {
    pub id: String,
    pub tier: PromptTier,
    pub family_id: String,
    pub source: String,
    pub display_text: String,
    /// Unambiguous spoken form aligned against ASR output (e.g. "version five point zero").
    pub spoken_text: String,
    /// 0-based word indices of critical tokens (negations, numbers, proper nouns, flags).
    #[serde(default)]
    pub critical_spans: Vec<usize>,
    pub split: DataSplit,
    #[serde(default)]
    pub sampling: Option<SamplingKind>,
}

impl PromptItem {
    pub fn new(
        tier: PromptTier,
        source: impl Into<String>,
        display_text: impl Into<String>,
        spoken_text: impl Into<String>,
        family_hint: Option<&str>,
    ) -> Self {
        let display_text = display_text.into();
        let spoken_text = spoken_text.into();
        let norm = normalise_text(&spoken_text);
        let id = format!("p_{}", &sha256_hex(norm.as_bytes())[..12]);
        let family_key = family_hint.unwrap_or(&norm);
        let family_id = format!("fam_{}", &sha256_hex(family_key.as_bytes())[..10]);
        let split = assign_split(&family_id);
        let critical_spans = detect_critical_spans(&spoken_text);
        Self {
            id,
            tier,
            family_id,
            source: source.into(),
            display_text,
            spoken_text,
            critical_spans,
            split,
            sampling: None,
        }
    }

    pub fn word_count(&self) -> usize {
        normalise_words(&self.spoken_text).len()
    }
}

/// Deterministic split assignment from `family_id`: 0..15 Dev, 15..25 Seal, 25..100 Train.
pub fn assign_split(family_id: &str) -> DataSplit {
    let hex = sha256_hex(family_id.as_bytes());
    let byte = u8::from_str_radix(&hex[..2], 16).unwrap_or(0);
    let bucket = (u16::from(byte) * 100) / 256;
    if bucket < 15 {
        DataSplit::Dev
    } else if bucket < 25 {
        DataSplit::Seal
    } else {
        DataSplit::Train
    }
}

/// Existing active error drills intentionally override their family's held-out
/// bucket. Other prompt families retain their deterministic stored partition.
pub fn valid_prompt_split(tier: PromptTier, family: &str, split: DataSplit) -> bool {
    split == assign_split(family) || (tier == PromptTier::ErrorDrill && split == DataSplit::Train)
}

fn detect_critical_spans(spoken_text: &str) -> Vec<usize> {
    const CRITICAL: &[&str] = &[
        "not",
        "no",
        "never",
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "fifteen",
        "fifty",
        "thirteen",
        "thirty",
        "fourteen",
        "forty",
        "sixteen",
        "sixty",
        "seventeen",
        "seventy",
        "eighteen",
        "eighty",
        "nineteen",
        "ninety",
        "hundred",
        "thousand",
        "million",
    ];
    normalise_words(spoken_text)
        .iter()
        .enumerate()
        .filter_map(|(i, w)| {
            if CRITICAL.contains(&w.as_str()) || w.chars().any(|c| c.is_ascii_digit()) {
                Some(i)
            } else {
                None
            }
        })
        .collect()
}

#[path = "bank_import.rs"]
mod import;
#[path = "bank_prompts.rs"]
mod prompts;
pub use continuous::{ordinal_from_id, ContinuousPrompts, GENERATOR_CAPACITY};
pub(crate) use import::parse_personal_prompt_json;
pub use import::{extract_personal_prompts, import_text_file, load_personal_bank_jsonl_verified};
pub use prompts::builtin_starter_prompts;
mod continuous;

#[path = "bank_scheduler.rs"]
mod scheduler;
pub use scheduler::PromptScheduler;

#[cfg(test)]
#[path = "bank_tests.rs"]
mod tests;
