//! Virtually unlimited (`>250,000` combinations), leak-proof, phonetically & error-guided
//! personal ASR prompt generator for `F7 SELF-TRAIN`.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::bank::{DataSplit, PromptItem, PromptTier};
use crate::rate::RateBucket;
use crate::text::{normalise_words, word_six_grams};

#[path = "bank_gen_drills.rs"]
mod drills;
#[path = "bank_gen_lexicon.rs"]
mod lexicon;
#[path = "bank_gen_numbers.rs"]
pub mod numbers;
#[path = "bank_gen_questions.rs"]
mod questions;

pub use numbers::expand_inline_numbers;

/// User-selectable prompt focus category in `F7 SELF-TRAIN` (`[e]` cycles) and CLI `bank-generate`.
#[derive(
    Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum PromptCategory {
    /// Balanced adaptive mix across questions, core, minimal pairs, contractions, numbers, tech
    /// — automatically weaving in live Error Drills whenever the model mishears words.
    #[default]
    AutoMix,
    /// Rising-intonation yes/no and wh- conversational questions.
    Questions,
    /// Everyday descriptive & narrative sentences for broad triphone coverage.
    CoreEveryday,
    /// Phonetic minimal-pair & fricative/stop/vowel contrasts.
    MinimalPairs,
    /// Fast-speech contractions, negations & function-word clusters.
    Contractions,
    /// Procedural spoken numbers, versions, dates, times, currency & HTTP/latency specs.
    NumbersAndDates,
    /// Engineering, CLI, git, Rust/Python & voice-dictation workflows.
    TechAndDictation,
    /// Active drills targeting recently missed/misheard words (falls back to minimal pairs).
    ErrorDrills,
    /// Strictly user-imported prompts from `personal_bank.jsonl` + built-in starters (no auto-gen).
    PersonalOnly,
}

impl PromptCategory {
    pub const ALL: [Self; 9] = [
        Self::AutoMix,
        Self::Questions,
        Self::CoreEveryday,
        Self::MinimalPairs,
        Self::Contractions,
        Self::NumbersAndDates,
        Self::TechAndDictation,
        Self::ErrorDrills,
        Self::PersonalOnly,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::AutoMix => "auto",
            Self::Questions => "questions",
            Self::CoreEveryday => "core",
            Self::MinimalPairs => "minimal_pairs",
            Self::Contractions => "contractions",
            Self::NumbersAndDates => "numbers",
            Self::TechAndDictation => "tech",
            Self::ErrorDrills => "error_drills",
            Self::PersonalOnly => "personal_only",
        }
    }

    pub fn display_badge(self) -> &'static str {
        match self {
            Self::AutoMix => "Auto Mix",
            Self::Questions => "Questions",
            Self::CoreEveryday => "Core",
            Self::MinimalPairs => "Minimal Pairs",
            Self::Contractions => "Contractions",
            Self::NumbersAndDates => "Numbers",
            Self::TechAndDictation => "Tech & CLI",
            Self::ErrorDrills => "Error Drills",
            Self::PersonalOnly => "Personal Only",
        }
    }

    pub fn cycle(self) -> Self {
        match self {
            Self::AutoMix => Self::Questions,
            Self::Questions => Self::MinimalPairs,
            Self::MinimalPairs => Self::NumbersAndDates,
            Self::NumbersAndDates => Self::Contractions,
            Self::Contractions => Self::TechAndDictation,
            Self::TechAndDictation => Self::CoreEveryday,
            Self::CoreEveryday => Self::ErrorDrills,
            Self::ErrorDrills => Self::PersonalOnly,
            Self::PersonalOnly => Self::AutoMix,
        }
    }

    pub fn allows_endless_generation(self) -> bool {
        self != Self::PersonalOnly
    }

    /// True if `item` matches this active prompt focus filter.
    pub fn matches_item(self, item: &PromptItem) -> bool {
        match self {
            Self::AutoMix => true,
            Self::PersonalOnly => {
                !item.source.starts_with("gen_")
                    && !item.source.starts_with("generated_reading_v1:")
            }
            Self::Questions => {
                item.source == "gen_questions" || item.display_text.trim_end().ends_with('?')
            }
            Self::CoreEveryday => {
                item.source == "gen_core" || item.tier == PromptTier::CorePhonetic
            }
            Self::MinimalPairs => item.source == "gen_minimal_pairs",
            Self::Contractions => item.source == "gen_contractions",
            Self::NumbersAndDates => item.source == "gen_numbers",
            Self::TechAndDictation => item.source == "gen_tech",
            Self::ErrorDrills => {
                item.tier == PromptTier::ErrorDrill || item.source == "gen_minimal_pairs"
            }
        }
    }
}

impl fmt::Display for PromptCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PromptCategory {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "auto" | "auto_mix" | "mix" | "all" => Ok(Self::AutoMix),
            "questions" | "question" | "qa" | "q" => Ok(Self::Questions),
            "core" | "core_everyday" | "everyday" => Ok(Self::CoreEveryday),
            "minimal" | "minimal_pairs" | "pairs" | "phonetic" => Ok(Self::MinimalPairs),
            "contractions" | "fast" | "stress" => Ok(Self::Contractions),
            "numbers" | "numbers_and_dates" | "numeric" | "dates" => Ok(Self::NumbersAndDates),
            "tech" | "tech_and_dictation" | "cli" | "code" => Ok(Self::TechAndDictation),
            "drills" | "error_drills" | "errors" => Ok(Self::ErrorDrills),
            "personal" | "personal_only" | "imported" => Ok(Self::PersonalOnly),
            other => Err(format!(
                "invalid prompt category '{other}'; expected auto|questions|core|minimal_pairs|contractions|numbers|tech|error_drills|personal_only"
            )),
        }
    }
}

/// Deterministic, offline, zero-dependency prompt synthesizer with anti-leakage 6-gram filtering.
#[derive(Debug, Clone)]
pub struct PromptGenerator {
    rng_state: u64,
    generated_count: u64,
}

impl PromptGenerator {
    pub fn new(seed: u64) -> Self {
        Self {
            rng_state: seed.max(1),
            generated_count: 0,
        }
    }

    pub fn generated_count(&self) -> u64 {
        self.generated_count
    }

    /// Generate up to `count` novel, deduplicated, leak-proof prompts for `category` & `rate`.
    /// Registers every emitted prompt's `id` and 6-grams into `excluded_ids` / `excluded_six_grams`.
    pub fn generate_batch(
        &mut self,
        count: usize,
        category: PromptCategory,
        rate: RateBucket,
        error_word_heat: &BTreeMap<String, f32>,
        excluded_ids: &mut BTreeSet<String>,
        excluded_six_grams: &mut BTreeSet<String>,
    ) -> Vec<PromptItem> {
        if count == 0 || !category.allows_endless_generation() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count);
        let max_attempts = count.saturating_mul(16).max(64);
        let has_errors = error_word_heat.values().any(|&h| h > 0.0);

        for _ in 0..max_attempts {
            if out.len() >= count {
                break;
            }
            let effective = self.resolve_category(category, has_errors);
            let (tier, source, disp, spoken, fam_stem, force_train) =
                self.synthesize_one(effective, rate, error_word_heat);

            let wc = normalise_words(&spoken).len();
            if !(5..=18).contains(&wc) {
                continue;
            }
            let mut item = PromptItem::new(tier, source, disp, spoken, Some(&fam_stem));
            if force_train {
                // Active error-targeted drills must never contaminate held-out Dev/Seal splits.
                item.split = DataSplit::Train;
            }
            if excluded_ids.contains(&item.id) {
                continue;
            }
            let grams = word_six_grams(&item.spoken_text);
            if grams.iter().any(|g| excluded_six_grams.contains(g)) {
                continue;
            }
            excluded_ids.insert(item.id.clone());
            excluded_six_grams.extend(grams);
            self.generated_count += 1;
            out.push(item);
        }
        out
    }

    fn resolve_category(&mut self, requested: PromptCategory, has_errors: bool) -> PromptCategory {
        if requested != PromptCategory::AutoMix {
            return requested;
        }
        let r = (self.next_u64() % 100) as usize;
        if has_errors && r < 22 {
            return PromptCategory::ErrorDrills;
        }
        match r % 100 {
            0..=26 => PromptCategory::Questions,
            27..=41 => PromptCategory::CoreEveryday,
            42..=57 => PromptCategory::MinimalPairs,
            58..=70 => PromptCategory::Contractions,
            71..=86 => PromptCategory::NumbersAndDates,
            _ => PromptCategory::TechAndDictation,
        }
    }

    fn synthesize_one(
        &mut self,
        cat: PromptCategory,
        rate: RateBucket,
        error_word_heat: &BTreeMap<String, f32>,
    ) -> (PromptTier, &'static str, String, String, String, bool) {
        match cat {
            PromptCategory::Questions => {
                let (d, s, f) = questions::gen_question_prompt(&mut self.rng_state, rate);
                (PromptTier::CorePhonetic, "gen_questions", d, s, f, false)
            }
            PromptCategory::CoreEveryday => {
                let (d, s, f) = lexicon::gen_everyday_prompt(&mut self.rng_state, rate);
                (PromptTier::CorePhonetic, "gen_core", d, s, f, false)
            }
            PromptCategory::MinimalPairs => {
                let (d, s, f) = lexicon::gen_minimal_pair_prompt(&mut self.rng_state, rate);
                (PromptTier::FastStress, "gen_minimal_pairs", d, s, f, false)
            }
            PromptCategory::Contractions => {
                let (d, s, f) = lexicon::gen_contraction_prompt(&mut self.rng_state, rate);
                (PromptTier::FastStress, "gen_contractions", d, s, f, false)
            }
            PromptCategory::NumbersAndDates => {
                let (d, s, f) = numbers::gen_number_prompt(&mut self.rng_state, rate);
                (PromptTier::FastStress, "gen_numbers", d, s, f, false)
            }
            PromptCategory::TechAndDictation => {
                let (d, s, f) = lexicon::gen_tech_prompt(&mut self.rng_state, rate);
                (PromptTier::FastStress, "gen_tech", d, s, f, false)
            }
            PromptCategory::ErrorDrills => {
                if let Some((d, s, f)) =
                    drills::gen_error_drill_prompt(&mut self.rng_state, error_word_heat, rate)
                {
                    (PromptTier::ErrorDrill, "gen_error_drill", d, s, f, true)
                } else {
                    let (d, s, f) = lexicon::gen_minimal_pair_prompt(&mut self.rng_state, rate);
                    (PromptTier::FastStress, "gen_minimal_pairs", d, s, f, false)
                }
            }
            PromptCategory::AutoMix | PromptCategory::PersonalOnly => {
                let (d, s, f) = questions::gen_question_prompt(&mut self.rng_state, rate);
                (PromptTier::CorePhonetic, "gen_questions", d, s, f, false)
            }
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.rng_state = self.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

#[cfg(test)]
#[path = "bank_gen_tests.rs"]
mod tests;
