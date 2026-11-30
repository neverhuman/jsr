//! 4-tier rapid-read prompt bank, deterministic leak-proof train/dev/seal splitting,
//! local personal corpus importer, and active error-weighted + 20% random probe scheduler.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::bank_gen::{PromptCategory, PromptGenerator};
use crate::rate::RateBucket;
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
pub use import::{extract_personal_prompts, import_text_file, load_personal_bank_jsonl};
pub use prompts::builtin_starter_prompts;

const REFILL_LOW_WATER: usize = 24;
const REFILL_BATCH_SIZE: usize = 64;
const MAX_POOL_LEN: usize = 512;

/// Active curriculum scheduler prioritizing uncovered subword units + recent error heat,
/// while preserving a 20% uniform random probe rate and endless leak-proof prompt synthesis.
#[derive(Debug, Clone)]
pub struct PromptScheduler {
    pool: Vec<PromptItem>,
    completed_ids: BTreeSet<String>,
    skipped_ids: BTreeSet<String>,
    covered_units: BTreeMap<String, u32>,
    error_word_heat: BTreeMap<String, f32>,
    seen_ids: BTreeSet<String>,
    seen_six_grams: BTreeSet<String>,
    category_focus: PromptCategory,
    target_rate: RateBucket,
    generator: PromptGenerator,
    picks_issued: u64,
    rng_state: u64,
}

impl PromptScheduler {
    pub fn new(pool: Vec<PromptItem>, seed: u64) -> Self {
        let mut seen_ids = BTreeSet::new();
        let mut seen_six_grams = BTreeSet::new();
        for p in &pool {
            seen_ids.insert(p.id.clone());
            seen_six_grams.extend(word_six_grams(&p.spoken_text));
        }
        Self {
            pool,
            completed_ids: BTreeSet::new(),
            skipped_ids: BTreeSet::new(),
            covered_units: BTreeMap::new(),
            error_word_heat: BTreeMap::new(),
            seen_ids,
            seen_six_grams,
            category_focus: PromptCategory::AutoMix,
            target_rate: RateBucket::Normal,
            generator: PromptGenerator::new(seed ^ 0x6a09_e667_f3bc_c909),
            picks_issued: 0,
            rng_state: seed.max(1),
        }
    }

    pub fn is_endless(&self) -> bool {
        self.category_focus.allows_endless_generation()
    }

    pub fn category_focus(&self) -> PromptCategory {
        self.category_focus
    }

    pub fn set_category_focus(&mut self, cat: PromptCategory) {
        self.category_focus = cat;
    }

    pub fn set_target_rate(&mut self, rate: RateBucket) {
        self.target_rate = rate;
    }

    pub fn add_prompts(&mut self, items: Vec<PromptItem>) {
        for item in items {
            if self.seen_ids.insert(item.id.clone()) {
                self.seen_six_grams
                    .extend(word_six_grams(&item.spoken_text));
                self.pool.push(item);
            }
        }
    }

    pub fn mark_completed(&mut self, prompt: &PromptItem) {
        self.completed_ids.insert(prompt.id.clone());
        self.seen_ids.insert(prompt.id.clone());
        self.seen_six_grams
            .extend(word_six_grams(&prompt.spoken_text));
        for unit in extract_subword_units(&prompt.spoken_text) {
            *self.covered_units.entry(unit).or_insert(0) += 1;
        }
    }

    pub fn mark_uncompleted(&mut self, prompt_id: &str) {
        self.completed_ids.remove(prompt_id);
        self.skipped_ids.remove(prompt_id);
    }

    pub fn mark_skipped(&mut self, prompt_id: &str) {
        self.skipped_ids.insert(prompt_id.to_owned());
    }

    /// Record missed words from an utterance so upcoming active picks target real failures.
    pub fn record_missed_words(&mut self, words: &[String]) {
        for w in words {
            let entry = self.error_word_heat.entry(w.clone()).or_insert(0.0);
            *entry = (*entry + 1.0).min(6.0);
        }
    }

    pub fn remaining_count(&self) -> usize {
        self.pool
            .iter()
            .filter(|p| {
                !self.completed_ids.contains(&p.id)
                    && !self.skipped_ids.contains(&p.id)
                    && self.category_focus.matches_item(p)
            })
            .count()
    }

    fn ensure_refill(&mut self, in_queue_ids: &BTreeSet<String>) {
        if !self.is_endless() {
            return;
        }
        let avail = self
            .pool
            .iter()
            .filter(|p| {
                !self.completed_ids.contains(&p.id)
                    && !self.skipped_ids.contains(&p.id)
                    && !in_queue_ids.contains(&p.id)
                    && self.category_focus.matches_item(p)
            })
            .count();
        if avail >= REFILL_LOW_WATER {
            return;
        }
        if self.pool.len() > MAX_POOL_LEN {
            let completed = &self.completed_ids;
            let skipped = &self.skipped_ids;
            self.pool
                .retain(|p| !completed.contains(&p.id) && !skipped.contains(&p.id));
        }
        let fresh = self.generator.generate_batch(
            REFILL_BATCH_SIZE,
            self.category_focus,
            self.target_rate,
            &self.error_word_heat,
            &mut self.seen_ids,
            &mut self.seen_six_grams,
        );
        self.pool.extend(fresh);
    }

    /// Select the next prompt, excluding any `in_queue_ids` already visible in the lookahead queue.
    pub fn next_prompt(&mut self, in_queue_ids: &BTreeSet<String>) -> Option<PromptItem> {
        self.ensure_refill(in_queue_ids);
        let candidates: Vec<usize> = self
            .pool
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                !self.completed_ids.contains(&p.id)
                    && !self.skipped_ids.contains(&p.id)
                    && !in_queue_ids.contains(&p.id)
                    && self.category_focus.matches_item(p)
            })
            .map(|(idx, _)| idx)
            .collect();

        if candidates.is_empty() {
            return None;
        }

        self.picks_issued += 1;
        // Every 5th prompt (20%) is a uniform random probe for unbiased live prequential WER.
        if self.picks_issued.is_multiple_of(5) {
            let r = self.next_rand() as usize;
            let idx = candidates[r % candidates.len()];
            let mut item = self.pool[idx].clone();
            item.sampling = Some(SamplingKind::RandomProbe);
            return Some(item);
        }

        let mut best_idx = candidates[0];
        let mut best_score = f32::NEG_INFINITY;
        for &idx in &candidates {
            let score = self.score_prompt(&self.pool[idx]);
            if score > best_score {
                best_score = score;
                best_idx = idx;
            }
        }
        let mut item = self.pool[best_idx].clone();
        item.sampling = Some(SamplingKind::Active);
        Some(item)
    }

    fn score_prompt(&self, p: &PromptItem) -> f32 {
        let units = extract_subword_units(&p.spoken_text);
        let mut coverage_gain = 0.0_f32;
        for u in &units {
            let c = self.covered_units.get(u).copied().unwrap_or(0);
            coverage_gain += 1.0 / (1.0 + c as f32);
        }
        let words = normalise_words(&p.spoken_text);
        let mut err_heat = 0.0_f32;
        for w in &words {
            err_heat += self.error_word_heat.get(w).copied().unwrap_or(0.0);
        }
        let tier_bonus = match p.tier {
            PromptTier::ErrorDrill => 3.0,
            PromptTier::PersonalDomain => 2.0,
            PromptTier::FastStress => 1.5,
            PromptTier::CorePhonetic => 1.0,
        };
        let est_cost = (words.len().max(3) as f32).sqrt();
        (coverage_gain * 0.4 + err_heat * 8.0 + tier_bonus) / est_cost
    }

    fn next_rand(&mut self) -> u64 {
        // SplitMix64 deterministic step.
        self.rng_state = self.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

#[cfg(test)]
#[path = "bank_tests.rs"]
mod tests;
