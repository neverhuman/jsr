//! 3-Zone rapid-read fuzzy prompt matcher (with 2-prompt lookahead), flicker-free live
//! stable-prefix word highlighting, and the default-save Undo Grace Queue.
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::bank::PromptItem;
use crate::rate::{measure_rate, RateBucket, RateMetrics};
use crate::text::{align_words, char_similarity, normalise_words, WordAlignment, WordMatchState};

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

/// Evaluate a finished utterance against the top prompt (and 2 lookahead prompts if top fails).
pub fn evaluate_attempt(
    queue: &[PromptItem],
    hypothesis: &str,
    pcm_16k: &[i16],
    target_rate: RateBucket,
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
    let policy = target_rate.policy();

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
    if top_rate.voiced_sec < policy.min_voiced_sec {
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
    if top_rate.wpm > policy.max_plausible_wpm {
        return MatchDecision::RejectHold {
            reason: format!(
                "implausibly short for prompt ({:.0} WPM > {:.0} cap)",
                top_rate.wpm, policy.max_plausible_wpm
            ),
            word_sim: 0.0,
            char_sim: 0.0,
            rate: top_rate,
        };
    }

    // Score top prompt first.
    let (top_al, top_csim) = score_pair(&top.spoken_text, hypothesis);
    let top_wsim = top_al.edits.similarity();
    let top_missed = missed_ref_words(&top.spoken_text, &top_al);

    if top_wsim >= cfg.zone_a_word_sim || top_csim >= cfg.zone_a_char_sim {
        return MatchDecision::AcceptClean {
            queue_index: 0,
            word_sim: top_wsim,
            char_sim: top_csim,
            rate: top_rate,
            missed_words: top_missed,
        };
    }

    // Zone B: Close / High-Value Error on top prompt.
    // Crucially: in Fast/Turbo mode, if the reader spoke clearly at plausible duration and
    // the unadapted base model dropped words (even down to char_sim >= 0.45, or >= 0.30 with
    // strong voiced duration match in Turbo), accept by default with the 5s undo countdown!
    let plausible_turbo_fast = target_rate == RateBucket::Turbo
        && top_rate.voiced_sec >= 0.65
        && top_rate.wpm >= 160.0
        && top_rate.wpm <= policy.max_plausible_wpm
        && top_csim >= 0.30;

    if top_csim >= policy.zone_b_char_sim_min || plausible_turbo_fast {
        let reason = if plausible_turbo_fast && top_csim < policy.zone_b_char_sim_min {
            format!(
                "turbo fast-read capture ({:.0} WPM, base model missed words)",
                top_rate.wpm
            )
        } else {
            format!(
                "close match ({:.0}% char / {:.0}% word — high-value diff)",
                top_csim * 100.0,
                top_wsim * 100.0
            )
        };
        return MatchDecision::AcceptCloseHighValue {
            queue_index: 0,
            word_sim: top_wsim,
            char_sim: top_csim,
            rate: top_rate,
            missed_words: top_missed,
            reason,
        };
    }

    // 2-Prompt Lookahead: if reader accidentally skipped top prompt and read #2 or #3 cleanly!
    for (look_idx, p) in queue.iter().enumerate().take(3).skip(1) {
        let (al, csim) = score_pair(&p.spoken_text, hypothesis);
        let wsim = al.edits.similarity();
        if wsim >= cfg.zone_a_word_sim || csim >= cfg.zone_a_char_sim {
            return MatchDecision::AcceptClean {
                queue_index: look_idx,
                word_sim: wsim,
                char_sim: csim,
                rate: measure_rate(&p.spoken_text, pcm_16k),
                missed_words: missed_ref_words(&p.spoken_text, &al),
            };
        }
    }

    MatchDecision::RejectHold {
        reason: format!(
            "did not match top prompt ({:.0}% char) — read again, [k] keep, [j] skip",
            top_csim * 100.0
        ),
        word_sim: top_wsim,
        char_sim: top_csim,
        rate: top_rate,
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
    live_word_sim: f64,
    reached_tail: bool,
}

impl StablePrefixTracker {
    pub fn reset(&mut self, prompt: &PromptItem) {
        let n = prompt.word_count();
        self.prompt_id = prompt.id.clone();
        self.prev_states = vec![WordMatchState::Pending; n];
        self.stable_states = vec![WordMatchState::Pending; n];
        self.live_word_sim = 0.0;
        self.reached_tail = false;
    }

    pub fn update(&mut self, prompt: &PromptItem, live_partial: &str) {
        if self.prompt_id != prompt.id {
            self.reset(prompt);
        }
        let ref_w = normalise_words(&prompt.spoken_text);
        let hyp_w = normalise_words(live_partial);
        let al = align_words(&ref_w, &hyp_w);
        self.live_word_sim = al.edits.similarity();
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
        self.live_word_sim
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
mod tests {
    use super::*;
    use crate::bank::PromptTier;

    fn synth_speech(ms: usize) -> Vec<i16> {
        (0..(ms * 16))
            .map(|i| {
                let t = i as f32 / 16_000.0;
                ((2.0 * std::f32::consts::PI * 240.0 * t).sin() * 9_000.0) as i16
            })
            .collect()
    }

    fn mk_prompt(text: &str) -> PromptItem {
        PromptItem::new(PromptTier::CorePhonetic, "test", text, text, None)
    }

    #[test]
    fn matcher_handles_zone_a_zone_b_zone_c_and_lookahead() {
        let q = vec![
            mk_prompt("The birch canoe slid on the smooth planks."),
            mk_prompt("Deploy the canary build to staging before Friday."),
        ];
        let cfg = MatcherConfig::default();
        let pcm_norm = synth_speech(2_800);

        // Zone A: clean match
        let d_a = evaluate_attempt(
            &q,
            "the birch canoe slid on the smooth planks",
            &pcm_norm,
            RateBucket::Normal,
            &cfg,
        );
        assert!(matches!(
            d_a,
            MatchDecision::AcceptClean { queue_index: 0, .. }
        ));

        // Zone B: high-value error (model stumbled on multiple words, char_sim ~0.70)
        let d_b = evaluate_attempt(
            &q,
            "the birch candle slid over smooth plants",
            &pcm_norm,
            RateBucket::Normal,
            &cfg,
        );
        assert!(matches!(
            d_b,
            MatchDecision::AcceptCloseHighValue { queue_index: 0, .. }
        ));

        // 2-Prompt Lookahead: user skipped #1 and read #2 cleanly
        let d_look = evaluate_attempt(
            &q,
            "deploy the canary build to staging before friday",
            &pcm_norm,
            RateBucket::Normal,
            &cfg,
        );
        assert!(matches!(
            d_look,
            MatchDecision::AcceptClean { queue_index: 1, .. }
        ));

        // Zone C: completely unrelated / cough
        let d_c = evaluate_attempt(
            &q,
            "hello testing one two",
            &pcm_norm,
            RateBucket::Normal,
            &cfg,
        );
        assert!(matches!(d_c, MatchDecision::RejectHold { .. }));
    }

    #[test]
    fn turbo_mode_accepts_very_fast_reads_with_base_model_deletions() {
        let q = vec![mk_prompt(
            "Deploy the canary build to staging before Friday afternoon please.",
        )];
        let cfg = MatcherConfig::default();
        // 10 words in 1.7s -> ~353 WPM (Turbo!)
        let pcm_turbo = synth_speech(1_700);
        let d = evaluate_attempt(
            &q,
            "deploy canary build staging friday",
            &pcm_turbo,
            RateBucket::Turbo,
            &cfg,
        );
        assert!(matches!(
            d,
            MatchDecision::AcceptCloseHighValue { queue_index: 0, .. }
        ));
    }

    #[test]
    fn pending_save_queue_auto_saves_on_expiry_and_undoes_cleanly() {
        let mut q = PendingSaveQueue::default();
        let p = mk_prompt("Fresh coffee steamed beside the keyboard.");
        let pcm = synth_speech(2_000);
        let rate = measure_rate(&p.spoken_text, &pcm);
        q.push(PendingSave {
            attempt_id: 1,
            prompt: p.clone(),
            live_hyp: "fresh coffee steamed beside the keyboard".into(),
            final_hyp: None,
            pcm_16k: pcm.clone(),
            word_sim: 1.0,
            char_sim: 1.0,
            rate,
            target_rate: RateBucket::Normal,
            high_value_error: false,
            acoustic_drift: false,
            note: "clean".into(),
            captured_at_ms: 1_000,
            commit_deadline_ms: 5_000,
        });
        assert!(q.drain_expired(4_999).is_empty());
        assert_eq!(q.undo_latest().unwrap().attempt_id, 1);
        assert!(q.is_empty());

        // Second item expires -> default save!
        q.push(PendingSave {
            attempt_id: 2,
            prompt: p,
            live_hyp: "fresh coffee".into(),
            final_hyp: None,
            pcm_16k: pcm,
            word_sim: 0.7,
            char_sim: 0.7,
            rate,
            target_rate: RateBucket::Normal,
            high_value_error: true,
            acoustic_drift: false,
            note: "close".into(),
            captured_at_ms: 6_000,
            commit_deadline_ms: 11_000,
        });
        let drained = q.drain_expired(11_000);
        assert_eq!(drained.len(), 1);
        assert_eq!(drained[0].attempt_id, 2);
    }
}
