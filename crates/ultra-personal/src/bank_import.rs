//! Local plain-text, markdown, and JSONL prompt importers for Tier-3 personal domain banks.
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::bank::{PromptItem, PromptTier};
use crate::bank_gen::expand_inline_numbers;
use crate::text::{normalise_words, word_six_grams};

/// Import Tier-3 personal domain sentences from local plain-text / markdown files.
/// Filters out code blocks, URLs, secret-looking tokens, and sentences outside 4..=16 words,
/// expands inline numbers, and deduplicates against `existing_six_grams` to prevent split leakage.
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
        let expanded = expand_inline_numbers(s);
        let words = normalise_words(&expanded);
        if !(4..=16).contains(&words.len()) {
            continue;
        }
        // Skip sentences with unresolved digits (e.g. serial codes) after number expansion.
        if words.iter().any(|w| w.chars().any(|c| c.is_ascii_digit())) {
            continue;
        }
        let grams = word_six_grams(&expanded);
        if grams.iter().any(|g| existing_six_grams.contains(g)) {
            continue;
        }
        existing_six_grams.extend(grams);
        let disp = format!("{s}.");
        let spoken = format!("{expanded}.");
        out.push(PromptItem::new(
            PromptTier::PersonalDomain,
            source_tag,
            disp,
            spoken,
            Some(source_tag),
        ));
    }
    out
}

/// Lightweight JSONL row accepted alongside full `PromptItem` rows in `personal_bank.jsonl`.
#[derive(Deserialize)]
struct CustomPromptRow {
    display_text: String,
    #[serde(default)]
    spoken_text: Option<String>,
    #[serde(default)]
    source: Option<String>,
}

/// Load persisted Tier-3 prompts from `<profile_dir>/personal_bank.jsonl` (supports both full
/// `PromptItem` rows and minimal `{display_text, spoken_text?}` JSONL rows).
pub fn load_personal_bank_jsonl(path: &Path) -> Vec<PromptItem> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(item) = serde_json::from_str::<PromptItem>(trimmed) {
            out.push(item);
            continue;
        }
        if let Ok(row) = serde_json::from_str::<CustomPromptRow>(trimmed) {
            let spoken = match row.spoken_text {
                Some(s) if !s.trim().is_empty() => s,
                _ => expand_inline_numbers(&row.display_text),
            };
            let src = match row.source {
                Some(s) if !s.trim().is_empty() => s,
                _ => "personal_jsonl".to_owned(),
            };
            out.push(PromptItem::new(
                PromptTier::PersonalDomain,
                src,
                row.display_text,
                spoken,
                None,
            ));
        }
    }
    out
}
