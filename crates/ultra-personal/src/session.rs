//! High-level rapid-read `TrainSession` orchestrating profile lock, 3-prompt lookahead queue,
//! render-ack arming, live stable-prefix matching, default-save undo grace queue, and telemetry.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};

use crate::bank::{builtin_starter_prompts, load_personal_bank_jsonl, PromptItem, PromptScheduler};
use crate::bank_gen::PromptCategory;
use crate::ledger::{LedgerError, ProfileLedger};
use crate::matcher::{MatcherConfig, PendingSaveQueue, StablePrefixTracker};
use crate::profile::{
    DeviceIdentity, ProfileError, ProfileMatchState, ProfileRecord, ProfileStore,
};
use crate::rate::{RateBucket, RateMetrics};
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
        scheduler.set_target_rate(target_rate);
        let imported = load_personal_bank_jsonl(&profile_dir.join("personal_bank.jsonl"));
        if !imported.is_empty() {
            scheduler.add_prompts(imported);
        }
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

    pub fn probe_wer_history(&self) -> &VecDeque<f64> {
        &self.probe_wer_history
    }

    pub fn last_notice(&self) -> Option<&TrainNotice> {
        self.last_notice.as_ref()
    }

    pub fn remaining_prompts(&self) -> usize {
        self.scheduler.remaining_count() + self.queue.len()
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
        self.attempt_id += 1;
        self.live_partial.clear();
        self.last_rejected = None;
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

#[path = "session_actions.rs"]
mod actions;

#[cfg(test)]
#[path = "session_tests.rs"]
mod tests;
