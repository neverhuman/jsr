//! Pinned `ultra-en-wer-norm/v1`-compatible text normalization, word/character Levenshtein
//! alignment, live karaoke stable-prefix matching, and English syllable estimation.
#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const APOSTROPHE_VARIANTS: &[char] = &['\u{2019}', '\u{2018}', '\u{02BC}', '`', '\u{FF07}'];

const WHOLE_WORD_EXPANSIONS: &[(&str, &str)] = &[
    ("can't", "can not"),
    ("cannot", "can not"),
    ("won't", "will not"),
    ("shan't", "shall not"),
    ("let's", "let us"),
    ("it's", "it is"),
    ("that's", "that is"),
    ("what's", "what is"),
    ("there's", "there is"),
    ("here's", "here is"),
    ("he's", "he is"),
    ("she's", "she is"),
    ("who's", "who is"),
    ("where's", "where is"),
    ("how's", "how is"),
    ("y'all", "you all"),
];

const SUFFIX_EXPANSIONS: &[(&str, &str)] = &[
    ("n't", " not"),
    ("'re", " are"),
    ("'ve", " have"),
    ("'ll", " will"),
    ("'m", " am"),
    ("'d", " would"),
];

fn expand_token(token: &str, out: &mut Vec<String>) {
    if let Some((_, rep)) = WHOLE_WORD_EXPANSIONS.iter().find(|(w, _)| *w == token) {
        out.extend(rep.split(' ').map(str::to_owned));
        return;
    }
    for (suf, rep) in SUFFIX_EXPANSIONS {
        if let Some(stem) = token.strip_suffix(suf) {
            if !stem.is_empty() {
                out.push(stem.to_owned());
                out.extend(rep.split_whitespace().map(str::to_owned));
                return;
            }
        }
    }
    out.push(token.to_owned());
}

/// Normalise text into words using the exact `ultra-en-wer-norm/v1` rules.
pub fn normalise_words(text: &str) -> Vec<String> {
    let lowered: Vec<char> = text
        .chars()
        .flat_map(char::to_lowercase)
        .map(|c| {
            if APOSTROPHE_VARIANTS.contains(&c) {
                '\''
            } else {
                c
            }
        })
        .collect();

    let mut cleaned = String::with_capacity(lowered.len());
    for (i, &c) in lowered.iter().enumerate() {
        let keep = c.is_alphanumeric()
            || (c == '\''
                && i > 0
                && i + 1 < lowered.len()
                && lowered[i - 1].is_alphanumeric()
                && lowered[i + 1].is_alphanumeric());
        cleaned.push(if keep { c } else { ' ' });
    }

    let mut out = Vec::new();
    for tok in cleaned.split_whitespace() {
        expand_token(tok, &mut out);
    }
    out
}

/// Normalised space-joined text.
pub fn normalise_text(text: &str) -> String {
    normalise_words(text).join(" ")
}

/// Word-level edit counts (`S`, `D`, `I`, `M`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WordEdits {
    pub ref_words: usize,
    pub hyp_words: usize,
    pub matches: usize,
    pub substitutions: usize,
    pub deletions: usize,
    pub insertions: usize,
}

impl WordEdits {
    pub fn errors(&self) -> usize {
        self.substitutions + self.deletions + self.insertions
    }

    pub fn wer(&self) -> f64 {
        if self.ref_words == 0 {
            if self.hyp_words == 0 {
                0.0
            } else {
                1.0
            }
        } else {
            self.errors() as f64 / self.ref_words as f64
        }
    }

    /// Clamped `[0.0, 1.0]` similarity `1 - WER`.
    pub fn similarity(&self) -> f64 {
        if self.ref_words == 0 {
            if self.hyp_words == 0 {
                1.0
            } else {
                0.0
            }
        } else {
            self.ref_words.saturating_sub(self.errors()) as f64 / self.ref_words as f64
        }
    }
}

/// Highlight state for each displayed word of the active top prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WordMatchState {
    Matched,
    Mismatch,
    Pending,
}

/// Alignment summary between reference and hypothesis word sequences.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordAlignment {
    pub edits: WordEdits,
    /// Per-reference-word match status (`Matched`, `Mismatch`, or `Pending` for trailing deletions).
    pub ref_states: Vec<WordMatchState>,
    /// Number of trailing reference words deleted (0 means the reader reached the end of the prompt).
    pub trailing_deletions: usize,
}

/// Minimum-edit word alignment returning exact S/D/I counts and per-word highlight states.
pub fn align_words<S: AsRef<str>, T: AsRef<str>>(
    reference: &[S],
    hypothesis: &[T],
) -> WordAlignment {
    let n = reference.len();
    let m = hypothesis.len();
    let w = m + 1;
    let mut dir = vec![0u8; (n + 1) * w]; // 0 = diag, 1 = up (del), 2 = left (ins)
    let mut prev: Vec<u32> = (0..=m as u32).collect();
    let mut cur = vec![0u32; w];
    for d in dir.iter_mut().take(m + 1).skip(1) {
        *d = 2;
    }

    for i in 1..=n {
        cur[0] = i as u32;
        dir[i * w] = 1;
        let rw = reference[i - 1].as_ref();
        for j in 1..=m {
            let cost_sub = u32::from(rw != hypothesis[j - 1].as_ref());
            let diag = prev[j - 1] + cost_sub;
            let del = prev[j] + 1;
            let ins = cur[j - 1] + 1;
            let (best, d) = if diag <= del && diag <= ins {
                (diag, 0u8)
            } else if del <= ins {
                (del, 1u8)
            } else {
                (ins, 2u8)
            };
            cur[j] = best;
            dir[i * w + j] = d;
        }
        std::mem::swap(&mut prev, &mut cur);
    }

    let mut edits = WordEdits {
        ref_words: n,
        hyp_words: m,
        ..WordEdits::default()
    };
    let mut ref_states = vec![WordMatchState::Pending; n];
    let mut i = n;
    let mut j = m;
    let mut seen_matched_or_sub = false;
    let mut trailing_deletions = 0usize;

    while i > 0 || j > 0 {
        match dir[i * w + j] {
            0 => {
                i -= 1;
                j -= 1;
                seen_matched_or_sub = true;
                if reference[i].as_ref() == hypothesis[j].as_ref() {
                    edits.matches += 1;
                    ref_states[i] = WordMatchState::Matched;
                } else {
                    edits.substitutions += 1;
                    ref_states[i] = WordMatchState::Mismatch;
                }
            }
            1 => {
                i -= 1;
                edits.deletions += 1;
                if !seen_matched_or_sub {
                    trailing_deletions += 1;
                    ref_states[i] = WordMatchState::Pending;
                } else {
                    ref_states[i] = WordMatchState::Mismatch;
                }
            }
            _ => {
                j -= 1;
                edits.insertions += 1;
            }
        }
    }

    WordAlignment {
        edits,
        ref_states,
        trailing_deletions,
    }
}

/// Character-level Levenshtein edit distance on normalized text.
pub fn char_edit_distance(a: &str, b: &str) -> usize {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let n = ac.len();
    let m = bc.len();
    if n == 0 {
        return m;
    }
    if m == 0 {
        return n;
    }
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut cur = vec![0usize; m + 1];
    for i in 1..=n {
        cur[0] = i;
        for j in 1..=m {
            let cost = usize::from(ac[i - 1] != bc[j - 1]);
            cur[j] = (prev[j - 1] + cost).min(prev[j] + 1).min(cur[j - 1] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[m]
}

/// Character similarity `1 - CER` clamped to `[0.0, 1.0]` on normalized strings.
pub fn char_similarity(reference: &str, hypothesis: &str) -> f64 {
    let r = normalise_text(reference);
    let h = normalise_text(hypothesis);
    let r_len = r.chars().count();
    if r_len == 0 {
        return if h.is_empty() { 1.0 } else { 0.0 };
    }
    let dist = char_edit_distance(&r, &h);
    r_len.saturating_sub(dist) as f64 / r_len as f64
}

/// Deterministic English syllable estimator for real-time speaking-rate telemetry (SPS).
pub fn estimate_word_syllables(word: &str) -> usize {
    let letters: Vec<char> = word
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if letters.is_empty() {
        return usize::from(word.chars().any(|c| c.is_ascii_digit()));
    }
    if letters.len() <= 3 {
        return 1;
    }
    let is_vowel = |c: char| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y');
    let mut count = 0usize;
    let mut prev_vowel = false;
    for &c in &letters {
        let v = is_vowel(c);
        if v && !prev_vowel {
            count += 1;
        }
        prev_vowel = v;
    }
    // Silent trailing 'e' when preceded by a consonant (not vowel pairs like "canoe" or "-le" like "table").
    let n = letters.len();
    if letters[n - 1] == 'e'
        && count > 1
        && !is_vowel(letters[n - 2])
        && !(letters[n - 2] == 'l' && n >= 3 && !is_vowel(letters[n - 3]))
    {
        count -= 1;
    }
    count.max(1)
}

/// Estimate total syllables in an utterance after normalization.
pub fn estimate_syllables(text: &str) -> usize {
    normalise_words(text)
        .iter()
        .map(|w| estimate_word_syllables(w))
        .sum()
}

/// Approximate 500-piece BPE token count for 25 Hz encoder CTC feasibility estimation.
/// Empirically on R0 BPE-500 English, words average ~1.45 pieces + extra pieces for rare/long words.
pub fn estimate_bpe500_tokens(text: &str) -> usize {
    normalise_words(text)
        .iter()
        .map(|w| {
            let len = w.chars().count();
            if len <= 4 {
                1
            } else if len <= 7 {
                2
            } else {
                (len / 3).max(2)
            }
        })
        .sum()
}

/// Extract character-bigram ("pseudo-diphone") set over normalized words for phonetic/subword coverage.
pub fn extract_subword_units(text: &str) -> BTreeSet<String> {
    let mut units = BTreeSet::new();
    for w in normalise_words(text) {
        let padded = format!("^{w}$");
        let chars: Vec<char> = padded.chars().collect();
        for pair in chars.windows(2) {
            units.insert(format!("{}{}", pair[0], pair[1]));
        }
    }
    units
}

/// Extract 6-word shingles (or full text if shorter) for near-duplicate / split-leakage filtering.
pub fn word_six_grams(text: &str) -> BTreeSet<String> {
    let words = normalise_words(text);
    let mut out = BTreeSet::new();
    if words.len() <= 6 {
        if !words.is_empty() {
            out.insert(words.join(" "));
        }
        return out;
    }
    for win in words.windows(6) {
        out.insert(win.join(" "));
    }
    out
}

/// Lower-case hex SHA-256 helper.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normaliser_matches_ultra_en_wer_norm_v1() {
        assert_eq!(
            normalise_text("Don't stop — it's well-known, isn\u{2019}t it?"),
            "do not stop it is well known is not it"
        );
        assert_eq!(
            normalise_text("John's can't y'all"),
            "john's can not you all"
        );
        assert_eq!(normalise_text("5 five"), "5 five");
    }

    #[test]
    fn word_alignment_tracks_matches_mismatches_and_trailing_pending() {
        let r = normalise_words("the birch canoe slid on the smooth planks");
        let h = normalise_words("the birch can new slid on");
        let al = align_words(&r, &h);
        assert_eq!(al.edits.matches, 4);
        assert_eq!(al.trailing_deletions, 3);
        assert_eq!(al.ref_states[0], WordMatchState::Matched);
        assert_eq!(al.ref_states[2], WordMatchState::Mismatch);
        assert_eq!(al.ref_states[5], WordMatchState::Pending);
        assert_eq!(al.ref_states[7], WordMatchState::Pending);
    }

    #[test]
    fn char_similarity_and_syllables_are_sensible() {
        assert!(char_similarity("the birch canoe", "the birch canew") > 0.85);
        assert_eq!(estimate_word_syllables("table"), 2);
        assert_eq!(estimate_word_syllables("smooth"), 1);
        assert_eq!(estimate_word_syllables("canary"), 3);
        assert!(estimate_syllables("The birch canoe slid on the smooth planks.") >= 9);
    }
}
