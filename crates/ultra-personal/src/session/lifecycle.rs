//! Durable acknowledgments, Undo and cancellation controls.
use super::*;

impl TrainSession {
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
        if self.queue.is_empty() && !self.draining && !self.processing {
            self.refill_queue();
            if let Some(top) = self.queue.front() {
                self.prefix_tracker.reset(top);
            }
        }
        self.commit_ready(now_ms, false)
    }

    pub fn flush_pending(&mut self, now_ms: u64) -> Result<usize, String> {
        Ok(self.commit_ready(now_ms, true)?.len())
    }

    fn commit_ready(&mut self, now_ms: u64, all: bool) -> Result<Vec<CaptureRecord>, String> {
        let mut out = Vec::new();
        while let Some(index) = self.pending_saves.ready_index(now_ms, all) {
            let pending = self.pending_saves.at(index).expect("eligible pending take");
            let rec = self
                .ledger
                .commit_pending(
                    pending,
                    &self.session_id,
                    &self.profile.profile_id,
                    &self.profile.chain_revision_id,
                    storage::unix_ms().map_err(|e| e.to_string())?,
                )
                .map_err(|e| e.to_string())?;
            let pending = self
                .pending_saves
                .acknowledge(index)
                .expect("durably acknowledged take");
            *self
                .counts_by_rate
                .entry(rec.rate.measured_bucket)
                .or_insert(0) += 1;
            self.session_saved += 1;
            self.retained_recordings += 1;
            self.recent_saved.push_front(RecentSavedItem {
                utt_id: rec.utt_id.clone(),
                attempt_id: rec.attempt_id,
                prompt: pending.prompt,
                wpm: rec.rate.wpm,
                measured_bucket: rec.rate.measured_bucket,
                high_value_error: rec.high_value_error,
                word_sim: rec.word_sim,
                live_hyp: rec.live_hyp.clone(),
            });
            self.recent_saved
                .make_contiguous()
                .sort_by_key(|saved| std::cmp::Reverse(saved.attempt_id));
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
        // Dispatch only saves whose deadlines preceded this input receipt. Earlier Undo stays in memory.
        self.tick_commits(now_ms)?;
        let pending_attempt = self
            .pending_saves
            .iter()
            .next_back()
            .map(|take| take.attempt_id);
        let saved_attempt = self.recent_saved.front().map(|take| take.attempt_id);
        if pending_attempt.is_some_and(|pending| saved_attempt.is_none_or(|saved| pending > saved))
        {
            let pending = self
                .pending_saves
                .undo_latest()
                .expect("latest pending take");
            self.restore_read(pending.prompt.clone());
            self.invalidate_contexts();
            self.live_partial.clear();
            self.prefix_tracker.reset(&pending.prompt);
            self.last_notice = Some(TrainNotice {
                text: "Undid pending save — prompt restored to top".into(),
                is_warn: false,
            });
            return Ok(true);
        }

        if let Some(saved) = self.recent_saved.front().cloned() {
            self.ledger
                .append_undo(
                    &saved.utt_id,
                    &saved.prompt.id,
                    "user_undo",
                    storage::unix_ms().map_err(|e| e.to_string())?,
                )
                .map_err(|e| e.to_string())?;
            self.recent_saved.pop_front();
            if let Some(c) = self.counts_by_rate.get_mut(&saved.measured_bucket) {
                *c = c.saturating_sub(1);
            }
            self.session_saved = self.session_saved.saturating_sub(1);
            self.restore_read(saved.prompt.clone());
            self.invalidate_contexts();
            self.live_partial.clear();
            self.prefix_tracker.reset(&saved.prompt);
            self.last_notice = Some(TrainNotice {
                text: "Withdrew last take from future datasets; durable files retained — prompt restored".into(),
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
        self.invalidate_contexts();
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

    /// Skip (`[j]` / `Right`): marks current top prompt skipped and promotes the next prompt.
    pub fn skip_top(&mut self, _now_ms: u64) -> Result<(), String> {
        if let Some(top) = self.queue.front().cloned() {
            self.ledger
                .append_skip(&top.id, storage::unix_ms().map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            self.queue.pop_front();
            self.scheduler.mark_skipped(&top.id);
            self.invalidate_contexts();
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
}
