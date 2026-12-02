//! High-level rapid-read `TrainSession` orchestrating profile lock, 3-prompt lookahead queue,
//! render-ack arming, live stable-prefix matching, default-save undo grace queue, and telemetry.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::bank::{builtin_starter_prompts, PromptItem, PromptScheduler, SamplingKind};
use crate::bank_gen::PromptCategory;
use crate::ledger::{CaptureRecord, LedgerError, ProfileLedger};
use crate::matcher::{
    evaluate_attempt, MatchDecision, MatcherConfig, PendingSave, PendingSaveQueue,
    StablePrefixTracker,
};
use crate::profile::{
    AcousticSignature, DeviceIdentity, ProfileError, ProfileMatchState, ProfileRecord, ProfileStore,
};
use crate::rate::{measure_rate, RateBucket, RateMetrics};
use crate::storage;
use crate::text::WordMatchState;

const LOOKAHEAD_LEN: usize = 3;
const RECENT_MAX: usize = 16;
const SPARKLINE_MAX: usize = 40;

pub use context::{TrainingContext, TrainingPhase};
mod accept;
mod context;
mod curriculum;
mod lifecycle;
mod live_inbox;
mod repetitions;
mod review;

/// Summary row shown in the TUI "RECENT SAVED" panel.
#[derive(Debug, Clone)]
pub struct RecentSavedItem {
    pub utt_id: String,
    pub attempt_id: u64,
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
    curriculum: curriculum::ContinuousCurriculum,
    matcher_cfg: MatcherConfig,
    session_id: String,
    generation: u64,
    source_fence: Option<u64>,
    processing: bool,
    draining: bool,
    started_at_ms: u64,

    /// Top prompt (`[0]`) + up to 2 read-ahead prompts (`[1]`, `[2]`).
    queue: VecDeque<PromptItem>,
    /// Accepted clips for each prompt in this session, including pending durable saves.
    accepted_reads: BTreeMap<String, u8>,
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
    retained_recordings: usize,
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
        if live_device
            .device_id
            .as_ref()
            .is_none_or(|id| id.trim().is_empty())
        {
            return Err("Training requires a stable microphone hardware identity".into());
        }
        let profile = match explicit_profile {
            Some(id) if !id.eq_ignore_ascii_case("auto") => store
                .load_profile(id)
                .map_err(|e: ProfileError| e.to_string())?,
            _ => store
                .open_or_create_for_device(
                    speaker_id,
                    live_device.clone(),
                    storage::unix_ms().map_err(|e| e.to_string())?,
                )
                .map_err(|e: ProfileError| e.to_string())?,
        };

        if profile
            .verify_device_and_audio(&live_device, None)
            .is_mismatch()
        {
            return Err(
                "Selected profile does not match the ready microphone hardware identity".into(),
            );
        }
        let profile_dir = store
            .profile_dir(&profile.profile_id)
            .map_err(|e| e.to_string())?;
        let ledger = ProfileLedger::open(&profile_dir).map_err(|e: LedgerError| e.to_string())?;
        let materialized = ledger.materialize().map_err(|e| e.to_string())?;

        let bank = curriculum::load_bank(&profile_dir)?;
        let mut curriculum = curriculum::ContinuousCurriculum::new(&bank, &materialized);
        let history = ledger.capture_history().map_err(|e| e.to_string())?;
        curriculum.protect_held_out_history(&history);
        let retained_recordings = history.len();
        let mut scheduler = PromptScheduler::new(bank, now_ms ^ 0x51a7_7e01);
        scheduler.set_target_rate(target_rate);
        for capture in &history {
            scheduler.register_seen(&capture.prompt_id, &capture.spoken_text);
        }
        for rec in &materialized.captures {
            let p = PromptItem {
                id: rec.prompt_id.clone(),
                tier: rec.tier,
                source: "ledger".into(),
                display_text: rec.display_text.clone(),
                spoken_text: rec.spoken_text.clone(),
                family_id: rec.family_id.clone(),
                split: rec.split,
                critical_spans: Vec::new(),
                sampling: rec.sampling,
            };
            scheduler.mark_completed(&p);
        }
        for skipped in &materialized.skipped_prompt_ids {
            scheduler.mark_skipped(skipped);
        }

        let mut matcher_cfg = MatcherConfig::default();
        if let Some(ms) = undo_window_ms {
            matcher_cfg.undo_window_clean_ms = ms.clamp(1_000, 15_000);
            matcher_cfg.undo_window_close_ms = ms.saturating_add(1_000).clamp(1_500, 15_000);
        }

        let match_state = profile.verify_device_and_audio(&live_device, None);
        let hangover_ms = target_rate.policy().completion_hangover_ms;
        let session_id = loop {
            let id = storage::random_id("sess_").map_err(|e| e.to_string())?;
            let sessions = profile_dir.join("sessions");
            storage::private_dir(&sessions).map_err(|e| e.to_string())?;
            match storage::private_write_new(&sessions.join(&id), b"") {
                Ok(()) => {
                    storage::sync_dir(&sessions).map_err(|e| e.to_string())?;
                    break id;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.to_string()),
            }
        };

        let mut sess = Self {
            store,
            profile,
            live_device,
            match_state,
            ledger,
            scheduler,
            curriculum,
            matcher_cfg,
            session_id,
            generation: 1,
            source_fence: None,
            processing: false,
            draining: false,
            started_at_ms: now_ms,
            queue: VecDeque::new(),
            accepted_reads: BTreeMap::new(),
            attempt_id: 1,
            presented_attempt_id: 0,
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
            retained_recordings,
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

    pub fn profile_dir(&self) -> &std::path::Path {
        self.ledger.profile_dir()
    }

    pub fn active_captures(&self) -> Result<Vec<crate::ledger::CaptureRecord>, String> {
        self.ledger
            .materialize()
            .map(|m| m.captures)
            .map_err(|e| e.to_string())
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

    /// Durable recordings retained by this profile, including withdrawn takes.
    pub fn retained_recordings(&self) -> usize {
        self.retained_recordings
    }

    pub fn data_directory(&self) -> &std::path::Path {
        self.store.root()
    }

    pub fn profile_directory(&self) -> &std::path::Path {
        self.ledger.profile_dir()
    }

    pub fn probe_wer_history(&self) -> &VecDeque<f64> {
        &self.probe_wer_history
    }

    pub fn last_notice(&self) -> Option<&TrainNotice> {
        self.last_notice.as_ref()
    }

    pub fn remaining_prompts(&self) -> usize {
        // Visible queue items are already included in the scheduler's candidate count.
        self.scheduler.remaining_count()
            + self
                .queue
                .iter()
                .filter(|prompt| !self.scheduler.knows_prompt(&prompt.id))
                .count()
    }

    /// New training prompts are generated in bounded batches as the ready pool runs out.
    pub fn has_continuous_supply(&self) -> bool {
        self.scheduler.is_endless() && !self.curriculum.is_exhausted()
    }

    pub fn is_endless_prompts(&self) -> bool {
        self.scheduler.is_endless()
    }

    pub fn prompt_category(&self) -> PromptCategory {
        self.scheduler.category_focus()
    }

    /// Cycle prompt focus category (`[e]` key inside `F7 Train`) and refresh the queue live.
    pub fn cycle_prompt_category(&mut self) -> PromptCategory {
        let next = self.scheduler.category_focus().cycle();
        self.scheduler.set_category_focus(next);
        self.queue.clear();
        self.invalidate_contexts();
        self.refill_queue();
        if let Some(top) = self.queue.front().cloned() {
            self.prefix_tracker.reset(&top);
        }
        self.last_notice = Some(TrainNotice {
            text: format!("Prompt bank → {}", next.display_badge()),
            is_warn: false,
        });
        next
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
        self.invalidate_contexts();
        self.target_rate = self.target_rate.cycle_target();
        self.scheduler.set_target_rate(self.target_rate);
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
}

#[cfg(test)]
#[path = "session_tests.rs"]
mod tests;
