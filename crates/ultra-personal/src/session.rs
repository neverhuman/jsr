//! High-level rapid-read `TrainSession` orchestrating profile lock, 3-prompt lookahead queue,
//! render-ack arming, live stable-prefix matching, default-save undo grace queue, and telemetry.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::bank::{builtin_starter_prompts, PromptItem, PromptScheduler, SamplingKind};
use crate::ledger::{CaptureRecord, LedgerError, ProfileLedger};
use crate::matcher::{
    evaluate_attempt, MatchDecision, MatcherConfig, PendingSave, PendingSaveQueue,
    StablePrefixTracker,
};
use crate::profile::{
    AcousticSignature, DeviceIdentity, ProfileError, ProfileMatchState, ProfileRecord, ProfileStore,
};
use crate::rate::{measure_rate, RateBucket, RateMetrics};
use crate::text::WordMatchState;

const LOOKAHEAD_LEN: usize = 3;
const RECENT_MAX: usize = 16;
const SPARKLINE_MAX: usize = 40;

/// Summary row shown in the TUI "RECENT SAVED" panel.
#[derive(Debug, Clone)]
pub struct RecentSavedItem {
    pub utt_id: String,
    pub prompt: PromptItem,
    pub wpm: f32,
    pub measured_bucket: RateBucket,
    pub high_value_error: bool,
    pub word_sim: f64,
    pub live_hyp: String,
}

/// High-level feedback emitted by `TrainSession` methods for TUI status/toasts.
#[derive(Debug, Clone)]
pub struct TrainNotice {
    pub text: String,
    pub is_warn: bool,
}

/// Complete live state for the `F7 Train` rapid-read self-training pane.
#[derive(Debug)]
pub struct TrainSession {
    store: ProfileStore,
    profile: ProfileRecord,
    live_device: DeviceIdentity,
    match_state: ProfileMatchState,
    ledger: ProfileLedger,
    scheduler: PromptScheduler,
    matcher_cfg: MatcherConfig,
    session_id: String,
    started_at_ms: u64,

    /// Top prompt (`[0]`) + up to 2 read-ahead prompts (`[1]`, `[2]`).
    queue: VecDeque<PromptItem>,
    /// Monotonic attempt counter; incremented whenever the top prompt changes.
    attempt_id: u64,
    /// Render-ack handoff: only attempts whose `presented_attempt_id == attempt_id` are armed.
    presented_attempt_id: u64,
    /// Current target speaking-rate bucket (`f` key cycles Normal -> Fast -> Turbo).
    target_rate: RateBucket,
    /// Live-tunable completion hangover in ms (`+`/`-` adjusts 180..=900 ms).
    hangover_ms: u32,
    /// Flicker-free live karaoke word tracker for the top prompt.
    prefix_tracker: StablePrefixTracker,
    /// Latest live partial transcript displayed below the top prompt.
    live_partial: String,
    /// Latest live rate measurement from the most recent take.
    last_rate: Option<RateMetrics>,
    /// Default-save undo grace queue (`u`/`Bksp` cancels before durable commit).
    pending_saves: PendingSaveQueue,
    /// Most recent durably committed utterances (newest first).
    recent_saved: VecDeque<RecentSavedItem>,
    /// Rolling WPM history for session pace calculation.
    wpm_history: VecDeque<f32>,
    /// Unbiased prequential WER (0.0..1.0) on uniform random probes for sparkline.
    probe_wer_history: VecDeque<f64>,
    /// Active counts by measured rate bucket (loaded from ledger + live commits).
    counts_by_rate: BTreeMap<RateBucket, usize>,
    /// Total accepted takes during this session.
    session_saved: usize,
    /// Last user-visible feedback message.
    last_notice: Option<TrainNotice>,
    /// Last rejected audio/hyp kept temporarily so `[k]` can force-accept it!
    last_rejected: Option<(Vec<i16>, String)>,
}

impl TrainSession {
    /// Open or create a microphone-specific profile + ledger and arm the rapid-read queue.
    pub fn open(
        store: ProfileStore,
        speaker_id: &str,
        live_device: DeviceIdentity,
        explicit_profile: Option<&str>,
        target_rate: RateBucket,
        undo_window_ms: Option<u64>,
        now_ms: u64,
    ) -> Result<Self, String> {
        let profile = match explicit_profile {
            Some(id) if !id.eq_ignore_ascii_case("auto") => store
                .load_profile(id)
                .map_err(|e: ProfileError| e.to_string())?,
            _ => store
                .open_or_create_for_device(speaker_id, live_device.clone(), now_ms)
                .map_err(|e: ProfileError| e.to_string())?,
        };

        let profile_dir = store
            .profile_dir(&profile.profile_id)
            .map_err(|e| e.to_string())?;
        let ledger = ProfileLedger::open(&profile_dir).map_err(|e: LedgerError| e.to_string())?;
        let materialized = ledger.materialize().map_err(|e| e.to_string())?;

        let mut scheduler = PromptScheduler::new(builtin_starter_prompts(), now_ms ^ 0x51a7_7e01);
        for rec in &materialized.captures {
            let p = PromptItem::new(
                rec.tier,
                "ledger",
                rec.display_text.clone(),
                rec.spoken_text.clone(),
                Some(&rec.family_id),
            );
            scheduler.mark_completed(&p);
        }
        for skipped in &materialized.skipped_prompt_ids {
            scheduler.mark_skipped(skipped);
        }

        let mut matcher_cfg = MatcherConfig::default();
        if let Some(ms) = undo_window_ms {
            matcher_cfg.undo_window_clean_ms = ms.clamp(1_000, 15_000);
            matcher_cfg.undo_window_close_ms = (ms + 1_000).clamp(1_500, 15_000);
        }

        let match_state = profile.verify_device_and_audio(&live_device, None);
        let hangover_ms = target_rate.policy().completion_hangover_ms;
        let session_id = format!("sess_{now_ms}");

        let mut sess = Self {
            store,
            profile,
            live_device,
            match_state,
            ledger,
            scheduler,
            matcher_cfg,
            session_id,
            started_at_ms: now_ms,
            queue: VecDeque::new(),
            attempt_id: 1,
            presented_attempt_id: 1,
            target_rate,
            hangover_ms,
            prefix_tracker: StablePrefixTracker::default(),
            live_partial: String::new(),
            last_rate: None,
            pending_saves: PendingSaveQueue::default(),
            recent_saved: VecDeque::new(),
            wpm_history: VecDeque::new(),
            probe_wer_history: VecDeque::new(),
            counts_by_rate: materialized.counts_by_rate,
            session_saved: 0,
            last_notice: None,
            last_rejected: None,
        };
        sess.refill_queue();
        if let Some(top) = sess.queue.front().cloned() {
            sess.prefix_tracker.reset(&top);
        }
        Ok(sess)
    }

    pub fn profile(&self) -> &ProfileRecord {
        &self.profile
    }

    pub fn match_state(&self) -> &ProfileMatchState {
        &self.match_state
    }

    pub fn target_rate(&self) -> RateBucket {
        self.target_rate
    }

    pub fn hangover_ms(&self) -> u32 {
        self.hangover_ms
    }

    pub fn top_prompt(&self) -> Option<&PromptItem> {
        self.queue.front()
    }

    pub fn lookahead_prompts(&self) -> impl Iterator<Item = &PromptItem> {
        self.queue.iter().skip(1)
    }

    pub fn live_partial(&self) -> &str {
        &self.live_partial
    }

    pub fn word_states(&self) -> &[WordMatchState] {
        self.prefix_tracker.states()
    }

    pub fn live_similarity(&self) -> f64 {
        self.prefix_tracker.live_similarity()
    }

    pub fn reached_tail(&self) -> bool {
        self.prefix_tracker.reached_tail()
    }

    pub fn last_rate(&self) -> Option<RateMetrics> {
        self.last_rate
    }

    pub fn pending_saves(&self) -> &PendingSaveQueue {
        &self.pending_saves
    }

    pub fn recent_saved(&self) -> &VecDeque<RecentSavedItem> {
        &self.recent_saved
    }

    pub fn counts_by_rate(&self) -> &BTreeMap<RateBucket, usize> {
        &self.counts_by_rate
    }

    pub fn session_saved(&self) -> usize {
        self.session_saved
    }

    pub fn probe_wer_history(&self) -> &VecDeque<f64> {
        &self.probe_wer_history
    }

    pub fn last_notice(&self) -> Option<&TrainNotice> {
        self.last_notice.as_ref()
    }

    pub fn remaining_prompts(&self) -> usize {
        self.scheduler.remaining_count() + self.queue.len()
    }

    pub fn rolling_wpm(&self) -> Option<f32> {
        if self.wpm_history.is_empty() {
            return None;
        }
        let sum: f32 = self.wpm_history.iter().copied().sum();
        Some(sum / self.wpm_history.len() as f32)
    }

    pub fn prompts_per_hour(&self, now_ms: u64) -> f64 {
        let elapsed_s = (now_ms.saturating_sub(self.started_at_ms) as f64 / 1000.0).max(5.0);
        let total = (self.session_saved + self.pending_saves.len()) as f64;
        (total / elapsed_s) * 3600.0
    }

    /// Render-ack handshake: marks the current top prompt attempt as visibly presented & armed.
    pub fn mark_presented(&mut self) {
        self.presented_attempt_id = self.attempt_id;
    }

    /// Cycle read-rate target (`Normal` -> `Fast` -> `Turbo` -> `Normal`) and adjust hangover.
    pub fn cycle_target_rate(&mut self) -> RateBucket {
        self.target_rate = self.target_rate.cycle_target();
        self.hangover_ms = self.target_rate.policy().completion_hangover_ms;
        self.last_notice = Some(TrainNotice {
            text: format!(
                "Read-rate target -> {} (hangover {} ms)",
                self.target_rate.display_badge(),
                self.hangover_ms
            ),
            is_warn: false,
        });
        self.target_rate
    }

    /// Adjust endpointing hangover live (`+`/`-` in 50 ms steps, clamped 180..=900 ms).
    pub fn adjust_hangover_ms(&mut self, delta: i32) -> u32 {
        let next = (self.hangover_ms as i32 + delta).clamp(180, 900) as u32;
        self.hangover_ms = next;
        self.last_notice = Some(TrainNotice {
            text: format!("Endpoint hangover -> {next} ms"),
            is_warn: false,
        });
        next
    }

    /// Feed a live partial hypothesis from the streaming decoder to update karaoke highlights.
    pub fn on_live_partial(&mut self, partial: &str) {
        self.live_partial = partial.to_owned();
        if let Some(top) = self.queue.front().cloned() {
            self.prefix_tracker.update(&top, partial);
        }
    }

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

    fn refill_queue(&mut self) {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn test_device() -> DeviceIdentity {
        DeviceIdentity {
            os: "linux".into(),
            backend: "pipe".into(),
            device_id: Some("hw:1,0".into()),
            device_name: "Test Studio Mic".into(),
            sample_rate_hz: 48_000,
            channels: 1,
            sample_format: "i16".into(),
            channel_policy: "mono".into(),
        }
    }

    fn synth_speech(ms: usize) -> Vec<i16> {
        (0..(ms * 16))
            .map(|i| {
                let t = i as f32 / 16_000.0;
                ((2.0 * std::f32::consts::PI * 300.0 * t).sin() * 9_000.0) as i16
            })
            .collect()
    }

    #[test]
    fn rapid_read_session_auto_advances_grace_saves_and_undoes_back_to_top() {
        let tmp = tempfile::tempdir().unwrap();
        let store = ProfileStore::new(tmp.path());
        let mut sess = TrainSession::open(
            store,
            "ben",
            test_device(),
            None,
            RateBucket::Normal,
            Some(4_000),
            1_000,
        )
        .unwrap();

        let p1 = sess.top_prompt().unwrap().clone();
        // Speak p1 cleanly -> immediately advances to p2, p1 waits in 4s undo grace queue!
        sess.on_segment_complete(&p1.spoken_text, synth_speech(2_500), 2_000)
            .unwrap();
        assert_ne!(sess.top_prompt().unwrap().id, p1.id);
        assert_eq!(sess.pending_saves().len(), 1);
        assert_eq!(sess.session_saved(), 0);

        // Undo within 4 seconds -> p1 cancelled (never saved) and pushed right back on top!
        assert!(sess.undo_latest(3_500).unwrap());
        assert_eq!(sess.top_prompt().unwrap().id, p1.id);
        assert_eq!(sess.pending_saves().len(), 0);

        // Read p1 again and let 4s grace window expire -> default saves to WAV + ledger!
        sess.on_segment_complete(&p1.spoken_text, synth_speech(2_500), 4_000)
            .unwrap();
        assert!(sess.tick_commits(7_999).unwrap().is_empty());
        let saved = sess.tick_commits(8_000).unwrap();
        assert_eq!(saved.len(), 1);
        assert_eq!(sess.session_saved(), 1);

        // Undo after durable commit -> tombstones ledger & restores p1 to top!
        assert!(sess.undo_latest(9_000).unwrap());
        assert_eq!(sess.top_prompt().unwrap().id, p1.id);
        assert_eq!(sess.session_saved(), 0);
    }
}
