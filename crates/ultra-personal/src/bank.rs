//! 4-tier rapid-read prompt bank, deterministic leak-proof train/dev/seal splitting,
//! local personal corpus importer, and active error-weighted + 20% random probe scheduler.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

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

/// Built-in Apache-2.0 starter prompt bank designed for crisp, single-breath rapid reading
/// (5–14 words each, covering English consonant clusters, vowels, fast contractions, minimal
/// pairs, spoken numbers/versions, and modern engineering/CLI speech).
pub fn builtin_starter_prompts() -> Vec<PromptItem> {
    let tier1: &[(&str, &str)] = &[
        (
            "Bright clouds drifted past the quiet harbor before sunrise.",
            "Bright clouds drifted past the quiet harbor before sunrise.",
        ),
        (
            "Fresh coffee steamed beside the wooden keyboard all morning.",
            "Fresh coffee steamed beside the wooden keyboard all morning.",
        ),
        (
            "Sharp glass glinted along the wet gravel trail.",
            "Sharp glass glinted along the wet gravel trail.",
        ),
        (
            "Three brisk runners crossed the narrow wooden bridge together.",
            "Three brisk runners crossed the narrow wooden bridge together.",
        ),
        (
            "Heavy rain drummed steadily on the copper skylight.",
            "Heavy rain drummed steadily on the copper skylight.",
        ),
        (
            "Cold winds swept through the tall spruce valley.",
            "Cold winds swept through the tall spruce valley.",
        ),
        (
            "Quick sparks flashed when the thick cable snapped.",
            "Quick sparks flashed when the thick cable snapped.",
        ),
        (
            "Smooth pebbles rattled under the shallow clear stream.",
            "Smooth pebbles rattled under the shallow clear stream.",
        ),
        (
            "Yellow lamps glowed softly across the empty courtyard.",
            "Yellow lamps glowed softly across the empty courtyard.",
        ),
        (
            "Silver trains glided north past the brick station.",
            "Silver trains glided north past the brick station.",
        ),
        (
            "Warm cedar smoke curled above the stone chimney.",
            "Warm cedar smoke curled above the stone chimney.",
        ),
        (
            "Small finches perched near the mossy garden fence.",
            "Small finches perched near the mossy garden fence.",
        ),
        (
            "Clean linen dried quickly in the crisp breeze.",
            "Clean linen dried quickly in the crisp breeze.",
        ),
        (
            "Dark thunder rumbled beyond the jagged granite ridge.",
            "Dark thunder rumbled beyond the jagged granite ridge.",
        ),
        (
            "Golden leaves tumbled down the steep paved lane.",
            "Golden leaves tumbled down the steep paved lane.",
        ),
        (
            "Soft moss covered every damp boulder near camp.",
            "Soft moss covered every damp boulder near camp.",
        ),
        (
            "Green apples tasted tart after the first frost.",
            "Green apples tasted tart after the first frost.",
        ),
        (
            "Clear bells rang twice from the tall tower.",
            "Clear bells rang twice from the tall tower.",
        ),
        (
            "Thick fog veiled the distant ferry landing.",
            "Thick fog veiled the distant ferry landing.",
        ),
        (
            "Brave pilots guided the craft through rough gusts.",
            "Brave pilots guided the craft through rough gusts.",
        ),
        (
            "Sweet basil grew beside ripe tomatoes in pots.",
            "Sweet basil grew beside ripe tomatoes in pots.",
        ),
        (
            "Blue ink stained the corner of his notebook.",
            "Blue ink stained the corner of his notebook.",
        ),
        (
            "Swift hawks circled high over the dry mesa.",
            "Swift hawks circled high over the dry mesa.",
        ),
        (
            "Loose bolts rattled inside the rusty steel toolbox.",
            "Loose bolts rattled inside the rusty steel toolbox.",
        ),
        (
            "Fine snow dusted the parked bikes along main street.",
            "Fine snow dusted the parked bikes along main street.",
        ),
        (
            "Deep drums echoed across the crowded outdoor plaza.",
            "Deep drums echoed across the crowded outdoor plaza.",
        ),
        (
            "Plump figs ripened slowly under the warm trellis.",
            "Plump figs ripened slowly under the warm trellis.",
        ),
        (
            "Plain oak shelves held stacks of folded maps.",
            "Plain oak shelves held stacks of folded maps.",
        ),
        (
            "Narrow alleys twisted behind the old brass foundry.",
            "Narrow alleys twisted behind the old brass foundry.",
        ),
        (
            "Wild thyme scented the rocky hillside path.",
            "Wild thyme scented the rocky hillside path.",
        ),
        (
            "Strong tides lifted the painted skiff off sand.",
            "Strong tides lifted the painted skiff off sand.",
        ),
        (
            "Gentle waves lapped against the weathered cedar pier.",
            "Gentle waves lapped against the weathered cedar pier.",
        ),
        (
            "Crisp toast smelled great with butter and honey.",
            "Crisp toast smelled great with butter and honey.",
        ),
        (
            "Short shadows stretched east across the soccer pitch.",
            "Short shadows stretched east across the soccer pitch.",
        ),
        (
            "Zebras grazed calmly near the shallow watering hole.",
            "Zebras grazed calmly near the shallow watering hole.",
        ),
        (
            "Jolly jazz players warmed up before the evening show.",
            "Jolly jazz players warmed up before the evening show.",
        ),
        (
            "Very few guests noticed the hidden side door.",
            "Very few guests noticed the hidden side door.",
        ),
        (
            "Both chefs chopped ginger, garlic, and green onions.",
            "Both chefs chopped ginger, garlic, and green onions.",
        ),
        (
            "Thick velvet curtains muted noise from the avenue.",
            "Thick velvet curtains muted noise from the avenue.",
        ),
        (
            "Young foxes darted quickly into the birch thicket.",
            "Young foxes darted quickly into the birch thicket.",
        ),
        (
            "Please pack five dozen sturdy cardboard moving boxes.",
            "Please pack five dozen sturdy cardboard moving boxes.",
        ),
        (
            "Watch how smooth phrasing helps rapid voice capture.",
            "Watch how smooth phrasing helps rapid voice capture.",
        ),
        (
            "Just breath in once and read at steady pace.",
            "Just breath in once and read at steady pace.",
        ),
        (
            "Every clear consonant counts when speaking very fast.",
            "Every clear consonant counts when speaking very fast.",
        ),
        (
            "Switch microphones only after locking a fresh profile.",
            "Switch microphones only after locking a fresh profile.",
        ),
        (
            "Measure latency carefully before pushing the release branch.",
            "Measure latency carefully before pushing the release branch.",
        ),
        (
            "Check the quiet noise floor before starting calibration.",
            "Check the quiet noise floor before starting calibration.",
        ),
        (
            "Simple short lines let you train without fatigue.",
            "Simple short lines let you train without fatigue.",
        ),
    ];

    let tier2: &[(&str, &str)] = &[
        // Fast-speech contractions & function-word clusters
        ("I'd've thought they're already done with the build.", "I would have thought they are already done with the build."),
        ("We shouldn't've skipped that last safety check.", "We should not have skipped that last safety check."),
        ("Don't forget to check if it's in the queue or on the stack.", "Do not forget to check if it is in the queue or on the stack."),
        ("She won't be able to join unless we're ready by noon.", "She will not be able to join unless we are ready by noon."),
        ("I'm going to push the branch right after lunch.", "I am going to push the branch right after lunch."),
        ("You'll notice it's much faster when you don't pause.", "You will notice it is much faster when you do not pause."),
        ("They've got a new mic in the studio and it's crisp.", "They have got a new mic in the studio and it is crisp."),
        ("Can you tell whether he's here or there right now?", "Can you tell whether he is here or there right now?"),
        // Minimal pairs & acoustic stress
        ("Pat the bat and pack the back bag quickly.", "Pat the bat and pack the back bag quickly."),
        ("Sip the zip slowly while thin fins spin fast.", "Sip the zip slowly while thin fins spin fast."),
        ("Did he say fifteen frames or fifty frames per second?", "Did he say fifteen frames or fifty frames per second?"),
        ("We can ship today, we cannot ship with broken tests.", "We can ship today, we can not ship with broken tests."),
        ("Coat the goat's gate before the cold gold rain.", "Coat the goat's gate before the cold gold rain."),
        ("Feel the fill and pull the pool cover tight.", "Feel the fill and pull the pool cover tight."),
        ("Run to the rung and ring the right bell.", "Run to the rung and ring the right bell."),
        ("Ship the chip cheap while sheep sleep nearby.", "Ship the chip cheap while sheep sleep nearby."),
        // Spoken numbers, versions & technical CLI phrases
        ("Deploy version 5.0.0 to staging before Friday.", "Deploy version five point zero point zero to staging before Friday."),
        ("Set the sample rate to 16000 hertz mono.", "Set the sample rate to sixteen thousand hertz mono."),
        ("The server returned HTTP 503 for 12 seconds.", "The server returned H T T P five zero three for twelve seconds."),
        ("Run cargo test on the ultra personal crate now.", "Run cargo test on the ultra personal crate now."),
        ("Check git status before merging the feature branch.", "Check git status before merging the feature branch."),
        ("Export the checkpoint to safetensors and quantize to int8.", "Export the checkpoint to safetensors and quantize to int eight."),
        ("Our target is under 40 milliseconds p95 latency.", "Our target is under forty milliseconds p ninety five latency."),
        ("Press backspace to undo a stumble within four seconds.", "Press backspace to undo a stumble within four seconds."),
        ("Switch to turbo mode when reading past 265 words per minute.", "Switch to turbo mode when reading past two hundred sixty five words per minute."),
        ("Compare normal rate against very fast rate on held out dev.", "Compare normal rate against very fast rate on held out dev."),
        ("Keep microphone profiles strictly isolated per audio device.", "Keep microphone profiles strictly isolated per audio device."),
        ("Verify the SHA-256 manifest before activating the bundle.", "Verify the sha two fifty six manifest before activating the bundle."),
        ("Reserve GPU memory cleanly and never block live capture.", "Reserve G P U memory cleanly and never block live capture."),
        ("Log every handoff clearly in the shared agent chat file.", "Log every handoff clearly in the shared agent chat file."),
        ("The total invoice came to $4,250 on March 14.", "The total invoice came to four thousand two hundred fifty dollars on March fourteenth."),
        ("Update the beam width from 12 to 16 for final commit.", "Update the beam width from twelve to sixteen for final commit."),
    ];

    let mut out = Vec::with_capacity(tier1.len() + tier2.len());
    for (disp, spoken) in tier1 {
        out.push(PromptItem::new(
            PromptTier::CorePhonetic,
            "builtin_tier1",
            *disp,
            *spoken,
            None,
        ));
    }
    for (disp, spoken) in tier2 {
        out.push(PromptItem::new(
            PromptTier::FastStress,
            "builtin_tier2",
            *disp,
            *spoken,
            None,
        ));
    }
    out
}

/// Import Tier-3 personal domain sentences from local plain-text / markdown files.
/// Filters out code blocks, URLs, secret-looking tokens, and sentences outside 4..=16 words,
/// and deduplicates against `existing_six_grams` to prevent split leakage.
pub fn import_text_file(
    path: &Path,
    source_tag: &str,
    existing_six_grams: &mut BTreeSet<String>,
    max_sentences: usize,
) -> Result<Vec<PromptItem>, std::io::Error> {
    let raw = fs::read_to_string(path)?;
    Ok(extract_personal_prompts(
        &raw,
        source_tag,
        existing_six_grams,
        max_sentences,
    ))
}

/// Extract clean speakable Tier-3 prompts from raw text/markdown.
pub fn extract_personal_prompts(
    raw: &str,
    source_tag: &str,
    existing_six_grams: &mut BTreeSet<String>,
    max_sentences: usize,
) -> Vec<PromptItem> {
    let mut cleaned = String::with_capacity(raw.len());
    let mut in_fence = false;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence || trimmed.starts_with('#') || trimmed.starts_with('|') {
            continue;
        }
        let line = trimmed.trim_start_matches(['-', '*', '>', ' ']);
        cleaned.push_str(line);
        cleaned.push(' ');
    }

    let mut out = Vec::new();
    for raw_sent in cleaned.split(['.', '!', '?', '\n']) {
        if out.len() >= max_sentences {
            break;
        }
        let s = raw_sent.trim();
        if s.is_empty()
            || s.contains("http://")
            || s.contains("https://")
            || s.contains("://")
            || s.contains("sk-")
            || s.contains("ghp_")
            || s.contains("AKIA")
            || s.contains('@')
        {
            continue;
        }
        // Reject lines with long hex/hash blobs or backticks.
        if s.contains('`')
            || s.split_whitespace().any(|tok| {
                tok.len() >= 16 && tok.chars().all(|c| c.is_ascii_hexdigit() || c == '-')
            })
        {
            continue;
        }
        let words = normalise_words(s);
        if !(4..=16).contains(&words.len()) {
            continue;
        }
        // Skip sentences with unresolved digits in automatic text import (prefer explicit Tier 2).
        if words.iter().any(|w| w.chars().any(|c| c.is_ascii_digit())) {
            continue;
        }
        let grams = word_six_grams(s);
        if grams.iter().any(|g| existing_six_grams.contains(g)) {
            continue;
        }
        existing_six_grams.extend(grams);
        let disp = format!("{s}.");
        out.push(PromptItem::new(
            PromptTier::PersonalDomain,
            source_tag,
            disp.clone(),
            disp,
            Some(source_tag),
        ));
    }
    out
}

/// Active curriculum scheduler prioritizing uncovered subword units + recent error heat,
/// while preserving a 20% uniform random probe rate for unbiased live prequential WER.
#[derive(Debug, Clone)]
pub struct PromptScheduler {
    pool: Vec<PromptItem>,
    completed_ids: BTreeSet<String>,
    skipped_ids: BTreeSet<String>,
    covered_units: BTreeMap<String, u32>,
    error_word_heat: BTreeMap<String, f32>,
    picks_issued: u64,
    rng_state: u64,
}

impl PromptScheduler {
    pub fn new(pool: Vec<PromptItem>, seed: u64) -> Self {
        Self {
            pool,
            completed_ids: BTreeSet::new(),
            skipped_ids: BTreeSet::new(),
            covered_units: BTreeMap::new(),
            error_word_heat: BTreeMap::new(),
            picks_issued: 0,
            rng_state: seed.max(1),
        }
    }

    pub fn add_prompts(&mut self, items: Vec<PromptItem>) {
        let mut seen: BTreeSet<String> = self.pool.iter().map(|p| p.id.clone()).collect();
        for item in items {
            if seen.insert(item.id.clone()) {
                self.pool.push(item);
            }
        }
    }

    pub fn mark_completed(&mut self, prompt: &PromptItem) {
        self.completed_ids.insert(prompt.id.clone());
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
            .filter(|p| !self.completed_ids.contains(&p.id) && !self.skipped_ids.contains(&p.id))
            .count()
    }

    /// Select the next prompt, excluding any `in_queue_ids` already visible in the lookahead queue.
    pub fn next_prompt(&mut self, in_queue_ids: &BTreeSet<String>) -> Option<PromptItem> {
        let candidates: Vec<usize> = self
            .pool
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                !self.completed_ids.contains(&p.id)
                    && !self.skipped_ids.contains(&p.id)
                    && !in_queue_ids.contains(&p.id)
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
mod tests {
    use super::*;

    #[test]
    fn starter_prompts_cover_tiers_and_deterministic_splits() {
        let bank = builtin_starter_prompts();
        assert!(bank.len() >= 70);
        let train = bank.iter().filter(|p| p.split == DataSplit::Train).count();
        let dev = bank.iter().filter(|p| p.split == DataSplit::Dev).count();
        let seal = bank.iter().filter(|p| p.split == DataSplit::Seal).count();
        assert!(train > dev && dev > 0 && seal > 0);
        // Same family always gets identical split.
        for p in &bank {
            assert_eq!(assign_split(&p.family_id), p.split);
        }
    }

    #[test]
    fn personal_importer_redacts_secrets_and_deduplicates_six_grams() {
        let raw = r#"
# Heading skipped
Visit https://example.com for details.
Never commit sk-secret1234567890 tokens to git.
This clean sentence is great for voice training.
This clean sentence is great for voice training.
```rust
let code = 1;
```
Short.
"#;
        let mut seen = BTreeSet::new();
        let items = extract_personal_prompts(raw, "notes_doc", &mut seen, 100);
        assert_eq!(items.len(), 1);
        assert_eq!(
            items[0].display_text,
            "This clean sentence is great for voice training."
        );
    }

    #[test]
    fn scheduler_boosts_error_words_and_emits_random_probes() {
        let bank = builtin_starter_prompts();
        let mut sched = PromptScheduler::new(bank, 42);
        sched.record_missed_words(&["staging".into(), "friday".into(), "deploy".into()]);
        let in_q = BTreeSet::new();
        let first = sched.next_prompt(&in_q).unwrap();
        assert_eq!(first.sampling, Some(SamplingKind::Active));
        assert!(first.spoken_text.to_ascii_lowercase().contains("staging"));

        let mut saw_probe = false;
        for _ in 0..5 {
            if let Some(p) = sched.next_prompt(&in_q) {
                if p.sampling == Some(SamplingKind::RandomProbe) {
                    saw_probe = true;
                }
                sched.mark_completed(&p);
            }
        }
        assert!(saw_probe);
    }
}
