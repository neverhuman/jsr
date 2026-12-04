//! `F1 Cockpit` passive Live Learn controller: saves finalized live utterances asynchronously
//! (bounded `cap=16` disk writer) to the mic-locked & speaker-locked profile inbox, manages the
//! low-priority sibling `ultra-teacher live-queue` worker (auto-model check/pull + ASR idle yield),
//! auto-admits exact Fast==Teacher matches into `ledger.jsonl`, and drives `[d]` & `[D]` overlays.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::PathBuf;
use std::process::Child;

use ultra_engine::WordConfidence;
use ultra_personal::live_inbox::LOW_CONF_WORD_THRESHOLD;
use ultra_personal::{
    AgreementConfig, DeviceIdentity, LiveClipState, LiveClipSummary, LiveInboxCounts,
    LiveInboxStore, LiveWorkerStatus,
};

use super::app::TrainUiConfig;
use crate::audio::playback::ClipPlayer;

#[path = "live_learn_actions.rs"]
mod actions;
#[path = "live_learn_editor.rs"]
pub mod editor;
#[path = "live_learn_io.rs"]
mod io_worker;
#[path = "live_learn_ledger.rs"]
mod ledger;
#[path = "live_learn_playback.rs"]
mod playback;
#[path = "live_learn_views.rs"]
mod views;

pub(super) use actions::dispatch_live_learn_key;
pub use editor::{EditorAction, InlineTextEditor};
use io_worker::{
    open_profile_for_live_learn, stop_teacher_worker, LiveClipWriteJob, LiveClipWriteReceipt,
    LiveClipWriter,
};
pub use io_worker::{HfTokenUiStatus, LiveLearnConfig, LiveLearnOutcome, TeacherModelRow};
pub use views::{SnippetFilter, SnippetSort};

const POLL_INTERVAL_MS: u64 = 1_000;

/// Complete state for `F1 Cockpit` natural live-speech self-training, `[d]` Diff Review, and `[D]` Models.
pub struct LiveLearnState {
    pub cfg: LiveLearnConfig,
    pub active: bool,
    pub drawer_open: bool,
    pub models_overlay_open: bool,
    pub editing: bool,
    pub editor: InlineTextEditor,
    pub selected: usize,
    pub model_selected: usize,
    pub model_rows: Vec<TeacherModelRow>,
    pub model_inventory_err: Option<String>,
    pub hf_auth: Option<HfTokenUiStatus>,
    pub hf_token_prompt: bool,
    pub hf_token_buf: String,
    pub profile_id: Option<String>,
    pub profile_dir: Option<PathBuf>,
    pub chain_revision_id: Option<String>,
    pub(super) source_device: Option<DeviceIdentity>,
    pub session_id: String,
    pub worker_status: Option<LiveWorkerStatus>,
    pub counts: LiveInboxCounts,
    pub profile_train_count: usize,
    pub snippet_filter: SnippetFilter,
    pub snippet_sort: SnippetSort,
    pub review_count: usize,
    pub low_conf_total: usize,
    pub auto_bank_count: usize,
    pub trained_count: usize,
    pub all_snippet_count: usize,
    pub visible_snippets: Vec<LiveClipSummary>,
    pub pending_diffs: Vec<LiveClipSummary>,
    pub segment_badges: BTreeMap<u64, LiveClipState>,
    pub segment_low_conf: BTreeMap<u64, f32>,
    pub player: ClipPlayer,
    pub(super) playback: playback::Playback,
    pub last_error: Option<String>,
    pub last_undo_clip_id: Option<String>,
    pub(super) pending_admissions: VecDeque<(String, String)>,
    pub(super) inbox: Option<LiveInboxStore>,
    pub(super) agreement_cfg: AgreementConfig,
    writer: Option<LiveClipWriter>,
    pub(super) in_flight_segments: BTreeSet<u64>,
    pub(super) worker_child: Option<Child>,
    pub(super) last_poll_ms: u64,
    last_asr_awake: Option<bool>,
    pub(super) last_surfaced_worker_err: Option<String>,
}

impl Default for LiveLearnState {
    fn default() -> Self {
        Self {
            cfg: LiveLearnConfig::default(),
            active: false,
            drawer_open: false,
            models_overlay_open: false,
            editing: false,
            editor: InlineTextEditor::default(),
            selected: 0,
            model_selected: 0,
            model_rows: Vec::new(),
            model_inventory_err: None,
            hf_auth: None,
            hf_token_prompt: false,
            hf_token_buf: String::new(),
            profile_id: None,
            profile_dir: None,
            chain_revision_id: None,
            source_device: None,
            session_id: "live_0".to_owned(),
            worker_status: None,
            counts: LiveInboxCounts::default(),
            profile_train_count: 0,
            snippet_filter: SnippetFilter::All,
            snippet_sort: SnippetSort::HighestQuality,
            review_count: 0,
            low_conf_total: 0,
            auto_bank_count: 0,
            trained_count: 0,
            all_snippet_count: 0,
            visible_snippets: Vec::new(),
            pending_diffs: Vec::new(),
            segment_badges: BTreeMap::new(),
            segment_low_conf: BTreeMap::new(),
            player: ClipPlayer::default(),
            playback: playback::Playback::default(),
            last_error: None,
            last_undo_clip_id: None,
            pending_admissions: VecDeque::new(),
            inbox: None,
            agreement_cfg: AgreementConfig::default(),
            writer: None,
            in_flight_segments: BTreeSet::new(),
            worker_child: None,
            last_poll_ms: 0,
            last_asr_awake: None,
            last_surfaced_worker_err: None,
        }
    }
}

impl Drop for LiveLearnState {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl LiveLearnState {
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// True when passive learning needs sub-second UI polling (in-flight saves, admissions, or open drawer).
    pub fn has_pending_work(&self) -> bool {
        !self.in_flight_segments.is_empty()
            || !self.pending_admissions.is_empty()
            || self.drawer_open
            || self.models_overlay_open
    }

    pub fn is_holding_input(&self) -> bool {
        self.playback.holding()
    }
    pub(super) fn shutdown_pending(&self) -> bool {
        self.playback.shutdown_pending()
    }

    pub fn selected_snippet(&self) -> Option<&LiveClipSummary> {
        self.visible_snippets.get(self.selected)
    }

    pub fn selected_diff(&self) -> Option<&LiveClipSummary> {
        self.selected_snippet()
    }

    /// Flush bounded background disk writes, prune decided WAVs, and cleanly stop the teacher worker.
    pub fn shutdown(&mut self) {
        self.active = false;
        self.playback.stop();
        self.flush_writer();
        if let Some(dir) = &self.profile_dir {
            LiveInboxStore::set_asr_awake_flag(dir, false);
        }
        if let Some(child) = self.worker_child.take() {
            stop_teacher_worker(self.profile_dir.as_deref(), child);
        }
    }

    /// Block until all queued async clip writes finish and ingest their receipts.
    pub fn flush_writer(&mut self) {
        if let Some(mut writer) = self.writer.take() {
            let receipts = writer.shutdown();
            self.apply_writer_receipts(receipts);
        }
    }

    /// Toggle Live Learn ON/OFF (`[L]` in `F1 Cockpit` or startup `--learn`).
    pub fn set_enabled(
        &mut self,
        enable: bool,
        train_cfg: &TrainUiConfig,
        device: Option<&DeviceIdentity>,
        fallback_source: &str,
        now_ms: u64,
    ) -> String {
        if !enable {
            self.active = false;
            self.drawer_open = false;
            self.models_overlay_open = false;
            self.editing = false;
            self.shutdown();
            return "Live Learn OFF (no live clips saved)".into();
        }
        if let Err(err) = self.ensure_profile_open(train_cfg, device, fallback_source, now_ms) {
            self.last_error = Some(err.clone());
            self.active = false;
            return format!("Live Learn failed: {err}");
        }
        self.active = true;
        self.last_error = None;
        if self.writer.is_none() {
            if let Some(dir) = &self.profile_dir {
                self.writer = Some(LiveClipWriter::spawn(dir.clone()));
            }
        }
        let warn = self.ensure_worker_running();
        let prof = self.profile_id.as_deref().unwrap_or("profile");
        if let Some(w) = warn {
            return format!("● Live Learn ON · {prof} (⚠ {w})");
        }
        format!(
            "● Live Learn ON · {} · teacher: {}",
            prof, self.cfg.teacher_model
        )
    }

    pub(super) fn ensure_profile_open(
        &mut self,
        train_cfg: &TrainUiConfig,
        device: Option<&DeviceIdentity>,
        fallback_source: &str,
        now_ms: u64,
    ) -> Result<(), String> {
        let actual = match device {
            Some(device) if device.backend != "file" => Some(device.clone()),
            _ => self.source_device.as_ref().or(device).cloned(),
        };
        if self.inbox.is_some() {
            if actual.as_ref() != self.source_device.as_ref()
                || train_cfg.profile.as_ref().is_some_and(|id| {
                    !id.eq_ignore_ascii_case("auto") && Some(id) != self.profile_id.as_ref()
                })
            {
                return Err(
                    "Live Learn profile/capture chain changed; restart before collecting".into(),
                );
            }
            return Ok(());
        }
        let opened =
            open_profile_for_live_learn(train_cfg, actual.as_ref(), fallback_source, now_ms)?;
        self.source_device = Some(opened.device);
        self.profile_id = Some(opened.profile_id);
        self.chain_revision_id = Some(opened.chain_revision_id);
        self.profile_dir = Some(opened.profile_dir);
        self.session_id = format!("live_{now_ms}");
        self.inbox = Some(opened.inbox);
        self.refresh_views();
        Ok(())
    }

    /// Enqueue one finalized `F1 Cockpit` utterance onto the bounded background disk writer.
    #[allow(clippy::too_many_arguments)]
    pub fn on_live_clip(
        &mut self,
        segment_id: u64,
        start_sample: u64,
        end_sample: u64,
        fast_text: &str,
        fast_words: &[WordConfidence],
        pcm_16k: &[i16],
        now_ms: u64,
    ) -> LiveLearnOutcome {
        if !self.active || fast_text.trim().is_empty() || pcm_16k.len() < 4_800 {
            return LiveLearnOutcome::default();
        }
        if self.writer.is_none() {
            if let Some(dir) = &self.profile_dir {
                self.writer = Some(LiveClipWriter::spawn(dir.clone()));
            }
        }
        let Some(writer) = self.writer.as_ref() else {
            return LiveLearnOutcome::default();
        };
        let (mean_conf, min_conf) = if fast_words.is_empty() {
            (1.0_f32, 1.0_f32)
        } else {
            let sum: f32 = fast_words.iter().map(|w| w.confidence).sum();
            let min = fast_words
                .iter()
                .map(|w| w.confidence)
                .fold(1.0_f32, f32::min);
            (sum / fast_words.len() as f32, min)
        };
        let low_conf_words: Vec<String> = fast_words
            .iter()
            .filter(|w| w.confidence < LOW_CONF_WORD_THRESHOLD)
            .map(|w| w.word.trim().to_owned())
            .filter(|w| !w.is_empty())
            .collect();
        let job = LiveClipWriteJob {
            session_id: self.session_id.clone(),
            segment_id,
            start_sample,
            end_sample,
            fast_text: fast_text.to_owned(),
            mean_conf,
            min_conf,
            low_conf_words,
            pcm_16k: pcm_16k.to_vec(),
            now_ms,
        };
        match writer.try_enqueue(job) {
            Ok(()) => {
                self.in_flight_segments.insert(segment_id);
                self.segment_badges
                    .insert(segment_id, LiveClipState::Queued);
                if min_conf < LOW_CONF_WORD_THRESHOLD {
                    self.segment_low_conf.insert(segment_id, min_conf);
                }
                LiveLearnOutcome {
                    dirty: true,
                    toast: None,
                    pause_mic: None,
                }
            }
            Err(err) => {
                self.last_error = Some(err.clone());
                LiveLearnOutcome {
                    dirty: true,
                    toast: Some(format!("Live clip queue: {err}")),
                    pause_mic: None,
                }
            }
        }
    }

    fn apply_writer_receipts(
        &mut self,
        receipts: Vec<LiveClipWriteReceipt>,
    ) -> (bool, Option<String>) {
        if receipts.is_empty() {
            return (false, None);
        }
        let mut saved_any = false;
        let mut err_toast = None;
        for rec in receipts {
            match rec {
                LiveClipWriteReceipt::Saved {
                    segment_id,
                    capture,
                } => {
                    self.in_flight_segments.remove(&segment_id);
                    if let Some(inbox) = self.inbox.as_mut() {
                        inbox.ingest_persisted_capture(capture);
                    }
                    saved_any = true;
                }
                LiveClipWriteReceipt::Skipped { segment_id } => {
                    self.in_flight_segments.remove(&segment_id);
                    self.segment_badges.remove(&segment_id);
                }
                LiveClipWriteReceipt::Error {
                    segment_id,
                    message,
                } => {
                    self.in_flight_segments.remove(&segment_id);
                    self.segment_badges.remove(&segment_id);
                    self.last_error = Some(message.clone());
                    err_toast = Some(format!("Live clip save error: {message}"));
                }
            }
        }
        self.refresh_views();
        if saved_any && self.active {
            if let Some(warn) = self.ensure_worker_running() {
                if err_toast.is_none() {
                    err_toast = Some(warn);
                }
            }
        }
        (true, err_toast)
    }

    /// Periodic housekeeping: drain async disk receipts, update ASR idle flag, poll teacher scores.
    #[cfg(test)]
    pub fn tick(&mut self, asr_awake: bool, now_ms: u64) -> LiveLearnOutcome {
        self.tick_with_session(asr_awake, now_ms, None)
    }

    pub(super) fn tick_with_session(
        &mut self,
        asr_awake: bool,
        now_ms: u64,
        session: Option<&mut ultra_personal::TrainSession>,
    ) -> LiveLearnOutcome {
        let mut out = LiveLearnOutcome::default();
        if let Some(writer) = self.writer.as_ref() {
            let receipts = writer.drain_receipts();
            let (changed, toast) = self.apply_writer_receipts(receipts);
            if changed {
                out.dirty = true;
            }
            if toast.is_some() {
                out.toast = toast;
            }
        }
        if !self.active && !self.drawer_open {
            return out;
        }
        if self.active {
            if let Some(dir) = &self.profile_dir {
                if self.last_asr_awake != Some(asr_awake) {
                    LiveInboxStore::set_asr_awake_flag(dir, asr_awake);
                    self.last_asr_awake = Some(asr_awake);
                }
            }
        }
        if now_ms.saturating_sub(self.last_poll_ms) < POLL_INTERVAL_MS {
            return out;
        }
        self.last_poll_ms = now_ms;
        self.reap_worker();
        if let Some(dir) = &self.profile_dir {
            let next_status = LiveWorkerStatus::load(dir);
            if next_status != self.worker_status {
                if let Some(err) = next_status
                    .as_ref()
                    .and_then(|s| s.last_error.as_ref())
                    .filter(|e| self.last_surfaced_worker_err.as_deref() != Some(e.as_str()))
                {
                    self.last_surfaced_worker_err = Some(err.clone());
                    self.last_error = Some(err.clone());
                    if out.toast.is_none() {
                        out.toast = Some(format!("⚠ Teacher worker: {err}"));
                    }
                }
                self.worker_status = next_status;
                out.dirty = true;
            }
        }
        let (Some(prof_id), Some(chain_rev)) =
            (self.profile_id.clone(), self.chain_revision_id.clone())
        else {
            return out;
        };
        if !self.pending_admissions.is_empty() {
            return self.process_batch(session, now_ms);
        }
        let previous_diffs = self.pending_diffs.len();
        let agreement = self.agreement_cfg.clone();
        let session_id = self.session_id.clone();
        let result = self.with_ledger(session, |inbox, ledger| {
            inbox
                .reconcile_scores_limited(
                    ledger,
                    &session_id,
                    &prof_id,
                    &chain_rev,
                    &agreement,
                    now_ms,
                    16,
                )
                .map_err(|e| e.to_string())
        });
        let prev_diffs = previous_diffs;
        match result {
            Ok((auto_ids, flagged_ids)) => {
                if !auto_ids.is_empty() || flagged_ids.len() != prev_diffs {
                    self.refresh_views();
                    out.dirty = true;
                }
                if !auto_ids.is_empty() {
                    out.toast = Some(format!(
                        "✓ Auto-added {} high-conf clip(s) to {} training set",
                        auto_ids.len(),
                        prof_id
                    ));
                } else if self.pending_diffs.len() > prev_diffs {
                    out.toast = Some(format!(
                        "⚡ {} Fast-vs-Teacher diff(s) ready — press [d] to review",
                        self.pending_diffs.len()
                    ));
                }
            }
            Err(err) => {
                self.last_error = Some(err);
                out.dirty = true;
            }
        }
        out
    }
}

#[cfg(test)]
#[path = "live_learn_tests.rs"]
mod tests;
