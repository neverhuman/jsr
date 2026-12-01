//! 3-Zone rapid-read fuzzy prompt matcher (with 2-prompt lookahead), flicker-free live
//! stable-prefix word highlighting, and the default-save Undo Grace Queue.
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::bank::PromptItem;
use crate::rate::{measure_rate, RateBucket, RateMetrics};
use crate::text::{align_words, char_similarity, normalise_words, WordAlignment, WordMatchState};

/// A spoken match strictly above this score advances with an Undo grace window.
pub const AUTO_ACCEPT_MIN_SCORE: f64 = 0.30;
/// Reject accidental blips using real voiced audio, independently of the selected speaking rate.
pub const MIN_CAPTURE_VOICED_SEC: f32 = 0.25;

/// Shared score for displayed live matches and final acceptance.
pub fn acceptance_score(word_sim: f64, char_sim: f64) -> f64 {
    word_sim.max(char_sim).clamp(0.0, 1.0)
}

/// Configurable acceptance & default-save grace-window timings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MatcherConfig {
    /// Default-save undo countdown (ms) for Zone A clean matches (default 4000 ms).
    pub undo_window_clean_ms: u64,
    /// Slightly longer undo countdown (ms) for Zone B close/high-value error matches (default 5000 ms).
    pub undo_window_close_ms: u64,
    /// Clean word similarity threshold (`1 - WER`).
    pub zone_a_word_sim: f64,
    /// Clean character similarity threshold (`1 - CER`).
    pub zone_a_char_sim: f64,
    /// Maximum tolerated digital clipping fraction before hard reject.
    pub max_clip_frac: f32,
}

impl Default for MatcherConfig {
    fn default() -> Self {
        Self {
            undo_window_clean_ms: 4_000,
            undo_window_close_ms: 5_000,
            zone_a_word_sim: 0.80,
            zone_a_char_sim: 0.85,
            max_clip_frac: 0.005,
        }
    }
}

/// Which prompt in the lookahead window matched and why.
#[derive(Debug, Clone, PartialEq)]
pub enum MatchDecision {
    /// Zone A: clean match — immediately advance and queue default-save (`undo_window_clean_ms`).
    AcceptClean {
        queue_index: usize,
        word_sim: f64,
        char_sim: f64,
        rate: RateMetrics,
        missed_words: Vec<String>,
    },
    /// Zone B: close / high-value error — immediately advance and queue default-save (`undo_window_close_ms`).
    AcceptCloseHighValue {
        queue_index: usize,
        word_sim: f64,
        char_sim: f64,
        rate: RateMetrics,
        missed_words: Vec<String>,
        reason: String,
    },
    /// Zone C: stumble / clipping / too short — stay on top prompt, do not save garbage.
    RejectHold {
        reason: String,
        word_sim: f64,
        char_sim: f64,
        rate: RateMetrics,
    },
}

/// Compute digital clipping fraction (`|sample| >= 32440`, i.e. >=99% full scale).
pub fn clipping_fraction(pcm_16k: &[i16]) -> f32 {
    if pcm_16k.is_empty() {
        return 0.0;
    }
    let clipped = pcm_16k
        .iter()
        .filter(|&&s| s.unsigned_abs() >= 32_440)
        .count();
    clipped as f32 / pcm_16k.len() as f32
}

/// Evaluate the strongest of the visibly frozen top prompt and two lookahead prompts.
pub fn evaluate_attempt(
    queue: &[PromptItem],
    hypothesis: &str,
    pcm_16k: &[i16],
    _target_rate: RateBucket,
    cfg: &MatcherConfig,
) -> MatchDecision {
    let Some(top) = queue.first() else {
        return MatchDecision::RejectHold {
            reason: "prompt queue empty".into(),
            word_sim: 0.0,
            char_sim: 0.0,
            rate: measure_rate("", pcm_16k),
        };
    };

    let top_rate = measure_rate(&top.spoken_text, pcm_16k);

    // Pre-flight audio quality gates.
    let clip = clipping_fraction(pcm_16k);
    if clip > cfg.max_clip_frac {
        return MatchDecision::RejectHold {
            reason: format!("audio clipped ({:.1}%) — lower mic gain", clip * 100.0),
            word_sim: 0.0,
            char_sim: 0.0,
            rate: top_rate,
        };
    }
    if top_rate.voiced_sec < MIN_CAPTURE_VOICED_SEC {
        return MatchDecision::RejectHold {
            reason: format!(
                "too brief ({:.2}s voiced) — read again",
                top_rate.voiced_sec
            ),
            word_sim: 0.0,
            char_sim: 0.0,
            rate: top_rate,
        };
    }
    // Pick the strongest visibly frozen prompt, retaining the top prompt on equal scores.
    // This matters with a permissive threshold: a weak top match must not steal a clear read-ahead.
    let mut best = None;
    for (queue_index, prompt) in queue.iter().enumerate().take(3) {
        let (alignment, char_sim) = score_pair(&prompt.spoken_text, hypothesis);
        let word_sim = alignment.edits.similarity();
        let score = acceptance_score(word_sim, char_sim);
        if best
            .as_ref()
            .is_none_or(|(_, _, _, _, previous)| score > *previous)
        {
            best = Some((queue_index, alignment, word_sim, char_sim, score));
        }
    }
    let (queue_index, alignment, word_sim, char_sim, score) = best.expect("nonempty prompt queue");
    let prompt = &queue[queue_index];
    let rate = measure_rate(&prompt.spoken_text, pcm_16k);
    if score <= AUTO_ACCEPT_MIN_SCORE {
        return MatchDecision::RejectHold {
            reason: format!(
                "{:.0}% match — auto-accept needs above 30%; [k] keep or read again",
                score * 100.0
            ),
            word_sim,
            char_sim,
            rate,
        };
    }
    let missed_words = missed_ref_words(&prompt.spoken_text, &alignment);
    if word_sim >= cfg.zone_a_word_sim || char_sim >= cfg.zone_a_char_sim {
        MatchDecision::AcceptClean {
            queue_index,
            word_sim,
            char_sim,
            rate,
            missed_words,
        }
    } else {
        MatchDecision::AcceptCloseHighValue {
            queue_index,
            word_sim,
            char_sim,
            rate,
            missed_words,
            reason: format!("{:.0}% match — accepted with [u] Undo", score * 100.0),
        }
    }
}

fn score_pair(spoken_target: &str, hypothesis: &str) -> (WordAlignment, f64) {
    let ref_w = normalise_words(spoken_target);
    let hyp_w = normalise_words(hypothesis);
    let al = align_words(&ref_w, &hyp_w);
    let csim = char_similarity(spoken_target, hypothesis);
    (al, csim)
}

fn missed_ref_words(spoken_target: &str, al: &WordAlignment) -> Vec<String> {
    let ref_w = normalise_words(spoken_target);
    ref_w
        .into_iter()
        .zip(al.ref_states.iter())
        .filter_map(|(w, st)| (*st != WordMatchState::Matched).then_some(w))
        .collect()
}

/// Flicker-free live karaoke tracker: promotes a displayed word to `Matched` only after
/// surviving at least 2 consecutive partial updates (or exact end-of-utterance match).
#[derive(Debug, Default, Clone)]
pub struct StablePrefixTracker {
    prompt_id: String,
    prev_states: Vec<WordMatchState>,
    stable_states: Vec<WordMatchState>,
    live_match_score: f64,
    reached_tail: bool,
}

impl StablePrefixTracker {
    pub fn reset(&mut self, prompt: &PromptItem) {
        let n = prompt.word_count();
        self.prompt_id = prompt.id.clone();
        self.prev_states = vec![WordMatchState::Pending; n];
        self.stable_states = vec![WordMatchState::Pending; n];
        self.live_match_score = 0.0;
        self.reached_tail = false;
    }

    pub fn update(&mut self, prompt: &PromptItem, live_partial: &str) {
        if self.prompt_id != prompt.id {
            self.reset(prompt);
        }
        let ref_w = normalise_words(&prompt.spoken_text);
        let hyp_w = normalise_words(live_partial);
        let al = align_words(&ref_w, &hyp_w);
        self.live_match_score = acceptance_score(
            al.edits.similarity(),
            char_similarity(&prompt.spoken_text, live_partial),
        );
        self.reached_tail = al.trailing_deletions <= 1 && !hyp_w.is_empty();

        if self.stable_states.len() != al.ref_states.len() {
            self.prev_states = al.ref_states.clone();
            self.stable_states = vec![WordMatchState::Pending; al.ref_states.len()];
            return;
        }
        for i in 0..al.ref_states.len() {
            let cur = al.ref_states[i];
            if cur == self.prev_states[i] && cur != WordMatchState::Pending {
                self.stable_states[i] = cur;
            }
            self.prev_states[i] = cur;
        }
    }

    pub fn states(&self) -> &[WordMatchState] {
        &self.stable_states
    }

    pub fn live_similarity(&self) -> f64 {
        self.live_match_score
    }

    pub fn reached_tail(&self) -> bool {
        self.reached_tail
    }
}

/// An accepted take waiting out its default-save undo grace window before durable commit.
#[derive(Debug, Clone)]
pub struct PendingSave {
    pub attempt_id: u64,
    pub prompt: PromptItem,
    pub live_hyp: String,
    pub final_hyp: Option<String>,
    pub pcm_16k: Vec<i16>,
    pub word_sim: f64,
    pub char_sim: f64,
    pub rate: RateMetrics,
    pub target_rate: RateBucket,
    pub high_value_error: bool,
    pub acoustic_drift: bool,
    pub note: String,
    pub captured_at_ms: u64,
    pub commit_deadline_ms: u64,
}

impl PendingSave {
    /// Remaining undo grace time in milliseconds at `now_ms`.
    pub fn remaining_ms(&self, now_ms: u64) -> u64 {
        self.commit_deadline_ms.saturating_sub(now_ms)
    }

    /// Fraction `[0.0, 1.0]` of grace time remaining (1.0 = freshly captured, 0.0 = saving now).
    pub fn remaining_fraction(&self, now_ms: u64) -> f64 {
        let total = self
            .commit_deadline_ms
            .saturating_sub(self.captured_at_ms)
            .max(1);
        self.remaining_ms(now_ms) as f64 / total as f64
    }
}

/// Queue of default-save takes currently inside their undo grace window.
#[derive(Debug, Default, Clone)]
pub struct PendingSaveQueue {
    items: VecDeque<PendingSave>,
}

impl PendingSaveQueue {
    pub fn push(&mut self, item: PendingSave) {
        self.items.push_back(item);
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &PendingSave> {
        self.items.iter()
    }

    /// Update the asynchronous refined final hypothesis if the item is still pending.
    pub fn attach_final_hyp(&mut self, attempt_id: u64, final_hyp: String) -> bool {
        for item in &mut self.items {
            if item.attempt_id == attempt_id {
                item.final_hyp = Some(final_hyp);
                return true;
            }
        }
        false
    }

    /// Inspect the next commit without removing it; removal follows durable acknowledgment only.
    pub fn front(&self) -> Option<&PendingSave> {
        self.items.front()
    }

    pub fn acknowledge_front(&mut self) -> Option<PendingSave> {
        self.items.pop_front()
    }

    pub(crate) fn ready_index(&self, now_ms: u64, all: bool) -> Option<usize> {
        self.items
            .iter()
            .position(|p| all || p.commit_deadline_ms <= now_ms)
    }

    pub(crate) fn at(&self, index: usize) -> Option<&PendingSave> {
        self.items.get(index)
    }
    pub(crate) fn acknowledge(&mut self, index: usize) -> Option<PendingSave> {
        self.items.remove(index)
    }

    /// Drain all items whose undo countdown expired at or before `now_ms` (default = SAVE!).
    pub fn drain_expired(&mut self, now_ms: u64) -> Vec<PendingSave> {
        let mut ready = Vec::new();
        while let Some(front) = self.items.front() {
            if front.commit_deadline_ms <= now_ms {
                if let Some(item) = self.items.pop_front() {
                    ready.push(item);
                }
            } else {
                break;
            }
        }
        ready
    }

    /// Flush every pending item immediately (used on clean exit or explicit `[k]` flush).
    pub fn drain_all(&mut self) -> Vec<PendingSave> {
        self.items.drain(..).collect()
    }

    /// Cancel and return the most recently captured pending take (for `[u]` / `Backspace` Undo).
    pub fn undo_latest(&mut self) -> Option<PendingSave> {
        self.items.pop_back()
    }
}

#[cfg(test)]
#[path = "matcher_tests.rs"]
mod tests;
