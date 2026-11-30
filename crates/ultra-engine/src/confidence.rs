//! Honest per-word acoustic + N-best beam posterior confidence estimation (opt-in, zero hot-path cost when off).
#![forbid(unsafe_code)]

use ultra_gp::TokenTable;

/// Calibrated per-word confidence breakdown for a single decoded word.
#[derive(Debug, Clone, PartialEq)]
pub struct WordConfidence {
    pub word: String,
    /// Combined word confidence in `[0.0, 1.0]` (`beam_posterior * acoustic`).
    pub confidence: f32,
    /// RNN-T joiner acoustic emission posterior (min-blended geometric mean over BPE pieces).
    pub acoustic: f32,
    /// N-best beam Levenshtein-aligned word posterior (`sum_{h agrees} softmax(score_h)`).
    pub beam_posterior: f32,
}

/// Quantize a probability in `[0.0, 1.0]` to `u16` (`0..=65535`).
#[inline]
pub fn quantize_prob_u16(p: f32) -> u16 {
    if !p.is_finite() {
        return 0;
    }
    (p.clamp(0.0, 1.0) * 65_535.0).round() as u16
}

/// Dequantize a `u16` probability code back to `[0.0, 1.0]`.
#[inline]
pub fn dequantize_prob_u16(q: u16) -> f32 {
    f32::from(q) / 65_535.0
}

fn aggregate_piece_probs(probs: &[f32]) -> f32 {
    if probs.is_empty() {
        return 1.0;
    }
    let mut sum_ln = 0.0_f64;
    let mut min_p = 1.0_f32;
    for &raw in probs {
        let p = raw.clamp(1e-4, 1.0);
        sum_ln += f64::from(p).ln();
        if p < min_p {
            min_p = p;
        }
    }
    let geo = (sum_ln / probs.len() as f64).exp() as f32;
    (0.65 * geo + 0.35 * min_p).clamp(0.0, 1.0)
}

/// Map BPE token IDs and optional per-token quantized probabilities to `(word, acoustic_conf)`.
pub fn acoustic_word_scores(
    tokens: &[u32],
    token_p_q16: &[u16],
    table: &TokenTable,
) -> Vec<(String, f32)> {
    let has_probs = token_p_q16.len() == tokens.len();
    let mut out: Vec<(String, f32)> = Vec::new();
    let mut cur_word = String::new();
    let mut cur_probs: Vec<f32> = Vec::new();

    for (idx, &tok) in tokens.iter().enumerate() {
        let id = tok as usize;
        if id == 0 {
            continue;
        }
        let Some(piece) = table.piece(id) else {
            continue;
        };
        let p = if has_probs {
            dequantize_prob_u16(token_p_q16[idx])
        } else {
            1.0
        };
        let normalized = piece.replace('\u{2581}', " ");
        for ch in normalized.chars() {
            if ch.is_whitespace() {
                if !cur_word.is_empty() {
                    let score = aggregate_piece_probs(&cur_probs);
                    out.push((std::mem::take(&mut cur_word), score));
                    cur_probs.clear();
                }
            } else {
                cur_word.push(ch);
                cur_probs.push(p);
            }
        }
    }
    if !cur_word.is_empty() {
        out.push((cur_word, aggregate_piece_probs(&cur_probs)));
    }
    out
}

/// Exact word-level Levenshtein alignment marking which indices of `winner` match `other`.
fn matched_winner_indices(winner: &[String], other: &[String]) -> Vec<bool> {
    let n = winner.len();
    let m = other.len();
    let mut matched = vec![false; n];
    if n == 0 || m == 0 {
        return matched;
    }
    if n == m
        && winner
            .iter()
            .zip(other)
            .all(|(a, b)| a.eq_ignore_ascii_case(b))
    {
        matched.fill(true);
        return matched;
    }
    let cols = m + 1;
    let mut dp = vec![0usize; (n + 1) * cols];
    for i in 0..=n {
        dp[i * cols] = i;
    }
    for (j, slot) in dp.iter_mut().enumerate().take(m + 1) {
        *slot = j;
    }
    for i in 1..=n {
        for j in 1..=m {
            let eq = winner[i - 1].eq_ignore_ascii_case(&other[j - 1]);
            let sub = dp[(i - 1) * cols + (j - 1)] + usize::from(!eq);
            let del = dp[(i - 1) * cols + j] + 1;
            let ins = dp[i * cols + (j - 1)] + 1;
            dp[i * cols + j] = sub.min(del).min(ins);
        }
    }
    let (mut i, mut j) = (n, m);
    while i > 0 && j > 0 {
        let cur = dp[i * cols + j];
        let eq = winner[i - 1].eq_ignore_ascii_case(&other[j - 1]);
        let diag = dp[(i - 1) * cols + (j - 1)] + usize::from(!eq);
        if cur == diag {
            if eq {
                matched[i - 1] = true;
            }
            i -= 1;
            j -= 1;
        } else if cur == dp[(i - 1) * cols + j] + 1 {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    matched
}

/// Compute N-best Levenshtein-aligned word posteriors across `(words, log_score)` hypotheses.
pub fn align_beam_word_posteriors(
    winner_words: &[String],
    hyps: &[(Vec<String>, f32)],
) -> Vec<f32> {
    if winner_words.is_empty() {
        return Vec::new();
    }
    let max_s = hyps
        .iter()
        .map(|(_, s)| *s)
        .filter(|s| s.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_s.is_finite() || hyps.len() <= 1 {
        return vec![1.0; winner_words.len()];
    }
    let mut probs = Vec::with_capacity(hyps.len());
    let mut sum_p = 0.0_f64;
    for (_, s) in hyps {
        let p = if s.is_finite() {
            f64::from(*s - max_s).exp()
        } else {
            0.0
        };
        probs.push(p);
        sum_p += p;
    }
    if sum_p <= 0.0 {
        return vec![1.0; winner_words.len()];
    }
    let mut acc = vec![0.0_f64; winner_words.len()];
    for ((words, _), p) in hyps.iter().zip(probs) {
        if p <= 0.0 {
            continue;
        }
        let weight = p / sum_p;
        let matches = matched_winner_indices(winner_words, words);
        for (slot, hit) in acc.iter_mut().zip(matches) {
            if hit {
                *slot += weight;
            }
        }
    }
    acc.into_iter()
        .map(|v| (v as f32).clamp(0.0, 1.0))
        .collect()
}

/// Compute combined per-word confidence from the winning token sequence, optional per-token
/// acoustic probabilities, and optional N-best beam hypotheses `(tokens, log_score)`.
pub fn compute_word_confidences(
    table: &TokenTable,
    winner_tokens: &[u32],
    winner_token_p_q16: &[u16],
    beam_hyps: Option<&[(Vec<u32>, f32)]>,
) -> Vec<WordConfidence> {
    let ac_words = acoustic_word_scores(winner_tokens, winner_token_p_q16, table);
    if ac_words.is_empty() {
        return Vec::new();
    }
    let winner_words: Vec<String> = ac_words.iter().map(|(w, _)| w.clone()).collect();
    let beam_post = match beam_hyps {
        Some(hyps) if hyps.len() >= 2 => {
            let decoded: Vec<(Vec<String>, f32)> = hyps
                .iter()
                .map(|(toks, score)| {
                    let ids: Vec<i64> = toks.iter().map(|&t| i64::from(t)).collect();
                    let words: Vec<String> = table
                        .decode_ids(&ids)
                        .split_whitespace()
                        .map(str::to_owned)
                        .collect();
                    (words, *score)
                })
                .collect();
            align_beam_word_posteriors(&winner_words, &decoded)
        }
        _ => vec![1.0; ac_words.len()],
    };
    ac_words
        .into_iter()
        .zip(beam_post)
        .map(|((word, acoustic), beam_posterior)| WordConfidence {
            word,
            confidence: (beam_posterior * acoustic).clamp(0.0, 1.0),
            acoustic,
            beam_posterior,
        })
        .collect()
}

#[cfg(test)]
#[path = "confidence_tests.rs"]
mod tests;
