//! Frozen-prompt matching and UI acceptance before durable commit.
use super::*;

impl TrainSession {
    pub(super) fn on_frozen_segment(
        &mut self,
        context: &TrainingContext,
        hypothesis: &str,
        pcm_16k: Vec<i16>,
        now_ms: u64,
    ) -> Result<(), String> {
        // Only stable hardware identity can block capture. Re-evaluate instead of latching a prior advisory.
        self.match_state = self
            .profile
            .verify_device_and_audio(&self.live_device, None);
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

        let live_sig = AcousticSignature::measure_pcm16k(&pcm_16k);
        self.match_state = self
            .profile
            .verify_device_and_audio(&self.live_device, Some(&live_sig));

        if self.match_state.is_mismatch() {
            self.last_notice = Some(TrainNotice {
                text: format!(
                    "Microphone hardware mismatch ({}) — save paused",
                    self.match_state.badge()
                ),
                is_warn: true,
            });
            return Ok(());
        }

        let q_vec = &context.prompts;
        let decision = evaluate_attempt(
            q_vec,
            hypothesis,
            &pcm_16k,
            context.target_rate,
            &self.matcher_cfg,
        );

        if !matches!(decision, MatchDecision::RejectHold { .. })
            && self
                .profile
                .acoustic
                .as_ref()
                .is_none_or(|s| s.sample_count < 5)
        {
            let mut profile = self.profile.clone();
            match &mut profile.acoustic {
                Some(signature) => signature.merge_calibration(&live_sig),
                None => profile.acoustic = Some(live_sig),
            }
            self.store
                .save_profile_locked(&profile, &self.ledger)
                .map_err(|e| e.to_string())?;
            self.profile = profile;
        }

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
    pub(super) fn accept_from_queue(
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
        let read_number = self.accept_read(&prompt);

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
        self.invalidate_contexts();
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
                "{} Read {}/{} · {:.0} WPM ({}) — saving in {:.1}s ([u] undo){}",
                if high_value_error { "★" } else { "✓" },
                read_number,
                self.required_reads(),
                rate.wpm,
                rate.measured_bucket.as_str(),
                grace_ms as f64 / 1000.0,
                if read_number < self.required_reads() {
                    " · read the same prompt again"
                } else {
                    ""
                }
            ),
            is_warn: false,
        });

        self.refill_queue();
        self.live_partial.clear();
        if let Some(next_top) = self.queue.front().cloned() {
            self.prefix_tracker.reset(&next_top);
        }
    }
}
