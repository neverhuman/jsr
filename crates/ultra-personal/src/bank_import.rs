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
    #[serde(default, deserialize_with = "deserialize_source")]
    source: Option<String>,
}

fn deserialize_source<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let source = String::deserialize(deserializer).map_err(|error| {
        <D::Error as serde::de::Error>::custom(format!(
            "personal prompt source must be a nonempty string: {error}"
        ))
    })?;
    if source.trim().is_empty() {
        return Err(<D::Error as serde::de::Error>::custom(
            "personal prompt source must be a nonempty string",
        ));
    }
    Ok(Some(source))
}

/// Parse one complete full or lightweight authored prompt row without dropping malformed input.
pub(crate) fn parse_personal_prompt_json(line: &str) -> Result<PromptItem, serde_json::Error> {
    // Validate authored fields before either representation can be accepted.
    let row: CustomPromptRow = serde_json::from_str(line)?;
    if let Ok(item) = serde_json::from_str::<PromptItem>(line) {
        return Ok(item);
    }
    let spoken = match row.spoken_text {
        Some(text) if !text.trim().is_empty() => text,
        _ => expand_inline_numbers(&row.display_text),
    };
    let source = match row.source {
        Some(source) => source,
        None => "personal_jsonl".into(), // Only an absent optional field receives this default.
    };
    Ok(PromptItem::new(
        PromptTier::PersonalDomain,
        source,
        row.display_text,
        spoken,
        None,
    ))
}

/// Strict read-only loader for callers that must not hide corrupt user banks.
pub fn load_personal_bank_jsonl_verified(path: &Path) -> std::io::Result<Vec<PromptItem>> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = path
        .file_name()
        .ok_or_else(|| crate::storage::invalid("bank path requires a filename"))?;
    let path = crate::storage::confined_path(parent, Path::new(name))?;
    let raw = match fs::read_to_string(path) {
        Ok(raw) => raw,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error),
    };
    raw.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(index, line)| {
            let prompt = parse_personal_prompt_json(line).map_err(|error| {
                crate::storage::invalid(format!("personal bank line {}: {error}", index + 1))
            })?;
            if !crate::bank::valid_prompt_split(prompt.tier, &prompt.family_id, prompt.split) {
                return Err(crate::storage::invalid(
                    "personal bank has inconsistent family partition",
                ));
            }
            Ok(prompt)
        })
        .collect()
}
