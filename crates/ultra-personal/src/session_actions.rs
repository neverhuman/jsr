//! Segment completion, acceptance, undo grace queue commit/rollback, and queue refill for `TrainSession`.
#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use crate::bank::{PromptItem, SamplingKind};
use crate::ledger::CaptureRecord;
use crate::matcher::{evaluate_attempt, MatchDecision, PendingSave};
use crate::profile::AcousticSignature;
use crate::rate::{measure_rate, RateMetrics};

use super::{RecentSavedItem, TrainNotice, TrainSession, LOOKAHEAD_LEN, RECENT_MAX, SPARKLINE_MAX};

impl TrainSession {
    /// Process a completed speech segment (16 kHz mono PCM16 + decoded text) against the top prompt.
    /// Accepted takes immediately advance the queue and enter the default-save Undo Grace Window.
    pub fn on_segment_complete(
        &mut self,
        hypothesis: &str,
        pcm_16k: Vec<i16>,
        now_ms: u64,
    ) -> Result<(), String> {
        // Guard against hardware mismatch (never contaminate another mic's training set!).
        if self.match_state.is_mismatch() {
            self.last_notice = Some(TrainNotice {
                text: format!(
                    "Auto-save paused ({}) — press [d] or switch mic profile",
                    self.match_state.badge()
                ),
                is_warn: true,
            });
            return Ok(());
        }

        // Update L2 acoustic signature calibration (first 5 accepted takes) or drift check.
        let live_sig = AcousticSignature::measure_pcm16k(&pcm_16k);
        if self
            .profile
            .acoustic
            .as_ref()
            .is_none_or(|s| s.sample_count < 5)
        {
            match &mut self.profile.acoustic {
                Some(ref mut s) => s.merge_calibration(&live_sig),
                None => self.profile.acoustic = Some(live_sig.clone()),
            }
            let _ = self.store.save_profile(&self.profile);
        }
        self.match_state = self
            .profile
            .verify_device_and_audio(&self.live_device, Some(&live_sig));

        if self.match_state.is_mismatch() {
            self.last_notice = Some(TrainNotice {
                text: format!(
                    "Acoustic mismatch detected ({}) — save paused",
                    self.match_state.badge()
                ),
                is_warn: true,
            });
            return Ok(());
        }

        let q_vec: Vec<PromptItem> = self.queue.iter().cloned().collect();
        let decision = evaluate_attempt(
            &q_vec,
            hypothesis,
            &pcm_16k,
            self.target_rate,
            &self.matcher_cfg,
        );

        match decision {
            MatchDecision::AcceptClean {
                queue_index,
                word_sim,
                char_sim,
                rate,
                missed_words,
            } => {
                self.accept_from_queue(
                    queue_index,
                    hypothesis,
                    pcm_16k,
                    word_sim,
                    char_sim,
                    rate,
                    missed_words,
                    false,
                    "clean match".into(),
                    self.matcher_cfg.undo_window_clean_ms,
                    now_ms,
                );
            }
            MatchDecision::AcceptCloseHighValue {
                queue_index,
                word_sim,
                char_sim,
                rate,
                missed_words,
                reason,
            } => {
                self.accept_from_queue(
                    queue_index,
                    hypothesis,
                    pcm_16k,
                    word_sim,
                    char_sim,
                    rate,
                    missed_words,
                    true,
                    reason,
                    self.matcher_cfg.undo_window_close_ms,
                    now_ms,
                );
            }
            MatchDecision::RejectHold { reason, rate, .. } => {
                self.last_rate = Some(rate);
                self.last_rejected = Some((pcm_16k, hypothesis.to_owned()));
                self.live_partial.clear();
                self.last_notice = Some(TrainNotice {
                    text: reason,
                    is_warn: true,
                });
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn accept_from_queue(
        &mut self,
        queue_index: usize,
        hypothesis: &str,
        pcm_16k: Vec<i16>,
        word_sim: f64,
        char_sim: f64,
        rate: RateMetrics,
        missed_words: Vec<String>,
        high_value_error: bool,
        note: String,
        grace_ms: u64,
        now_ms: u64,
    ) {
        let Some(prompt) = self.queue.remove(queue_index) else {
            return;
        };
        if !missed_words.is_empty() {
            self.scheduler.record_missed_words(&missed_words);
        }
        self.scheduler.mark_completed(&prompt);

        if prompt.sampling == Some(SamplingKind::RandomProbe) {
            self.probe_wer_history
                .push_back((1.0 - word_sim).clamp(0.0, 1.0));
            while self.probe_wer_history.len() > SPARKLINE_MAX {
                self.probe_wer_history.pop_front();
            }
        }

        self.wpm_history.push_back(rate.wpm);
        while self.wpm_history.len() > 20 {
            self.wpm_history.pop_front();
        }
        self.last_rate = Some(rate);
        self.last_rejected = None;

        let id = self.attempt_id;
        self.attempt_id += 1;
        let acoustic_drift = self.match_state.is_drift();

        self.pending_saves.push(PendingSave {
            attempt_id: id,
            prompt,
            live_hyp: hypothesis.to_owned(),
            final_hyp: None,
            pcm_16k,
            word_sim,
            char_sim,
            rate,
            target_rate: self.target_rate,
            high_value_error,
            acoustic_drift,
            note: note.clone(),
            captured_at_ms: now_ms,
            commit_deadline_ms: now_ms.saturating_add(grace_ms),
        });

        self.last_notice = Some(TrainNotice {
            text: format!(
                "{} {:.0} WPM ({}) — saving in {:.1}s ([u] undo)",
                if high_value_error { "★" } else { "✓" },
                rate.wpm,
                rate.measured_bucket.as_str(),
                grace_ms as f64 / 1000.0
            ),
            is_warn: false,
        });

        self.refill_queue();
        self.live_partial.clear();
        if let Some(next_top) = self.queue.front().cloned() {
            self.prefix_tracker.reset(&next_top);
        }
    }

    /// Force-accept the most recently held/rejected take (`[k]` / `Enter`), or immediately
    /// flush all pending saves to disk if there is no held take.
    pub fn force_keep(&mut self, now_ms: u64) -> Result<usize, String> {
        if let Some((pcm, hyp)) = self.last_rejected.take() {
            if let Some(top) = self.queue.front().cloned() {
                let rate = measure_rate(&top.spoken_text, &pcm);
                self.accept_from_queue(
                    0,
                    &hyp,
                    pcm,
                    0.5,
                    0.5,
                    rate,
                    Vec::new(),
                    true,
                    "force-kept by user".into(),
                    self.matcher_cfg.undo_window_clean_ms,
                    now_ms,
                );
                return Ok(0);
            }
        }
        self.flush_pending(now_ms)
    }

    /// Tick expired default-save items and commit them durably to WAV + `ledger.jsonl`.
    pub fn tick_commits(&mut self, now_ms: u64) -> Result<Vec<CaptureRecord>, String> {
        let ready = self.pending_saves.drain_expired(now_ms);
        self.commit_batch(ready, now_ms)
    }

    /// Flush every pending save immediately (used on clean exit or `[k]`).
    pub fn flush_pending(&mut self, now_ms: u64) -> Result<usize, String> {
        let ready = self.pending_saves.drain_all();
        let committed = self.commit_batch(ready, now_ms)?;
        Ok(committed.len())
    }

    fn commit_batch(
        &mut self,
        batch: Vec<PendingSave>,
        now_ms: u64,
    ) -> Result<Vec<CaptureRecord>, String> {
        let mut out = Vec::with_capacity(batch.len());
        for pending in batch {
            let rec = self
                .ledger
                .commit_pending(
                    &pending,
                    &self.session_id,
                    &self.profile.profile_id,
                    &self.profile.chain_revision_id,
                    now_ms,
                )
                .map_err(|e| e.to_string())?;
            *self
                .counts_by_rate
                .entry(rec.rate.measured_bucket)
                .or_insert(0) += 1;
            self.session_saved += 1;
            self.recent_saved.push_front(RecentSavedItem {
                utt_id: rec.utt_id.clone(),
                prompt: pending.prompt,
                wpm: rec.rate.wpm,
                measured_bucket: rec.rate.measured_bucket,
                high_value_error: rec.high_value_error,
                word_sim: rec.word_sim,
                live_hyp: rec.live_hyp.clone(),
            });
            while self.recent_saved.len() > RECENT_MAX {
                self.recent_saved.pop_back();
            }
            out.push(rec);
        }
        Ok(out)
    }

    /// Undo (`[u]` / `Backspace`): cancels the latest pending grace-window take before it ever
    /// hits disk, OR tombstones the latest committed take, and puts that exact prompt back on top!
    pub fn undo_latest(&mut self, now_ms: u64) -> Result<bool, String> {
        if let Some(pending) = self.pending_saves.undo_latest() {
            self.scheduler.mark_uncompleted(&pending.prompt.id);
            self.queue.push_front(pending.prompt.clone());
            self.attempt_id += 1;
            self.live_partial.clear();
            self.prefix_tracker.reset(&pending.prompt);
            self.last_notice = Some(TrainNotice {
                text: "Undid pending save — prompt restored to top".into(),
                is_warn: false,
            });
            return Ok(true);
        }

        if let Some(saved) = self.recent_saved.pop_front() {
            self.ledger
                .append_undo(&saved.utt_id, &saved.prompt.id, "user_undo", now_ms)
                .map_err(|e| e.to_string())?;
            if let Some(c) = self.counts_by_rate.get_mut(&saved.measured_bucket) {
                *c = c.saturating_sub(1);
            }
            self.session_saved = self.session_saved.saturating_sub(1);
            self.scheduler.mark_uncompleted(&saved.prompt.id);
            self.queue.push_front(saved.prompt.clone());
            self.attempt_id += 1;
            self.live_partial.clear();
            self.prefix_tracker.reset(&saved.prompt);
            self.last_notice = Some(TrainNotice {
                text: "Withdrew last saved take — prompt restored to top".into(),
                is_warn: false,
            });
            return Ok(true);
        }

        self.last_notice = Some(TrainNotice {
            text: "Nothing to undo yet".into(),
            is_warn: false,
        });
        Ok(false)
    }

    /// Redo (`[r]`): clears current live partial & held reject and re-arms the top prompt.
    pub fn redo_current(&mut self) {
        self.live_partial.clear();
        self.last_rejected = None;
        if let Some(top) = self.queue.front().cloned() {
            self.prefix_tracker.reset(&top);
        }
        self.last_notice = Some(TrainNotice {
            text: "Re-armed top prompt".into(),
            is_warn: false,
        });
    }

    /// Withdraw a specific committed recording by `utt_id` (used from `F7 Train` `[s]` Review).
    pub fn withdraw_capture(
        &mut self,
        utt_id: &str,
        reason: &str,
        now_ms: u64,
    ) -> Result<Option<CaptureRecord>, String> {
        let mat = self.ledger.materialize().map_err(|e| e.to_string())?;
        let Some(rec) = mat.captures.into_iter().find(|c| c.utt_id == utt_id) else {
            return Ok(None);
        };
        self.ledger
            .append_undo(&rec.utt_id, &rec.prompt_id, reason, now_ms)
            .map_err(|e| e.to_string())?;
        if let Some(c) = self.counts_by_rate.get_mut(&rec.rate.measured_bucket) {
            *c = c.saturating_sub(1);
        }
        self.recent_saved.retain(|r| r.utt_id != utt_id);
        self.last_notice = Some(TrainNotice {
            text: format!("Withdrew recording {utt_id}"),
            is_warn: false,
        });
        Ok(Some(rec))
    }

    /// Re-record a committed clip by `utt_id`: tombstones the old clip in `ledger.jsonl` and
    /// restores that exact prompt directly onto the top of the `F7 Train` queue. The new take
    /// commits with a fresh `(utt_id, audio_sha256)`, automatically marking it `UNSCORED (queued)`.
    pub fn rerecord_capture(&mut self, utt_id: &str, now_ms: u64) -> Result<bool, String> {
        let Some(rec) = self.withdraw_capture(utt_id, "rerecord_from_review", now_ms)? else {
            return Ok(false);
        };
        let prompt = PromptItem::new(
            rec.tier,
            "rerecord",
            rec.display_text,
            rec.spoken_text,
            Some(&rec.family_id),
        );
        self.scheduler.mark_uncompleted(&rec.prompt_id);
        self.queue.retain(|p| p.id != prompt.id);
        self.queue.push_front(prompt.clone());
        self.attempt_id += 1;
        self.live_partial.clear();
        self.last_rejected = None;
        self.prefix_tracker.reset(&prompt);
        self.last_notice = Some(TrainNotice {
            text: "Re-armed prompt for re-recording (will queue as UNSCORED)".into(),
            is_warn: false,
        });
        Ok(true)
    }

    /// Skip (`[j]` / `Right`): marks current top prompt skipped and promotes the next prompt.
    pub fn skip_top(&mut self, now_ms: u64) -> Result<(), String> {
        if let Some(top) = self.queue.pop_front() {
            self.scheduler.mark_skipped(&top.id);
            self.ledger
                .append_skip(&top.id, now_ms)
                .map_err(|e| e.to_string())?;
            self.attempt_id += 1;
            self.live_partial.clear();
            self.last_rejected = None;
            self.refill_queue();
            if let Some(next_top) = self.queue.front().cloned() {
                self.prefix_tracker.reset(&next_top);
            }
            self.last_notice = Some(TrainNotice {
                text: "Skipped prompt".into(),
                is_warn: false,
            });
        }
        Ok(())
    }

    pub(super) fn refill_queue(&mut self) {
        let mut in_q: BTreeSet<String> = self.queue.iter().map(|p| p.id.clone()).collect();
        while self.queue.len() < LOOKAHEAD_LEN {
            match self.scheduler.next_prompt(&in_q) {
                Some(p) => {
                    in_q.insert(p.id.clone());
                    self.queue.push_back(p);
                }
                None => break,
            }
        }
    }
}
