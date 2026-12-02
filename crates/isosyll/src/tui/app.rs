//! Bounded display state. Complete final-text persistence belongs to the session orchestrator.

use std::cell::Cell;
use std::collections::VecDeque;
use std::path::PathBuf;

use ultra_engine::telemetry::{
    ArchSummary, AttentionSnapshot, BeamSnapshot, CommitTrace, KvOccupancy, LayerStat, PhaseProfile,
};

use super::fx::{Spring, WaveTrail};
use super::heatmap::HeatMapMode;
use super::render::EncoderMetric;
use super::scheduler::PowerMode;
use super::telemetry::SignalSnapshot;
use super::theme::{ColormapKind, ThemeKind};
use super::tiers::{Governor, ViewMode, VisualTier, WaterfallMode, WaveGlyph};
use super::voice::{VoiceMode, VoiceRouter};
use super::voice_exec::{Choreography, VoiceUndoState, MAX_VOICE_UNDO};
use crate::monitor::{ResourceView, SavedSession};
use crate::sleep::SleepStats;
use ultra_personal::{DeviceIdentity, ProfileStore, TrainSession};

#[path = "app_events.rs"]
mod events;
#[path = "app_types.rs"]
mod types;
pub use types::*;

pub struct App {
    pub source: String,
    pub input_format: String,
    pub model: String,
    pub build: String,
    pub power: PowerMode,
    pub no_color: bool,
    pub true_color: bool,
    pub state: SourceState,
    /// Source IDs stay ascending; rendering reads newest first independently of delivery order.
    pub history: VecDeque<Segment>,
    pub evicted: u64,
    pub frozen: bool,
    pub spectrum: bool,
    pub help: bool,
    pub follow: bool,
    /// Visual-line offset from the newest transcript entry toward older entries.
    pub scroll: usize,
    pub warning: String,
    pub signal: SignalSnapshot,
    pub(super) timeline: super::timeline::Timeline,
    pub showcase: bool,
    pub xray_scroll: u16,
    pub spectrum_rows: VecDeque<Vec<f32>>,
    pub spectrum_seq: u64,
    pub mel_source_is_engine: bool,
    pub narrowband_input: bool,
    pub metrics: Metrics,
    pub refresh_fps: u64,
    pub transcript_epoch: u64,
    pub resources: ResourceView,
    pub resource_history: bool,
    pub saved_sessions: Vec<SavedSession>,
    /// Zero is the current session; saved sessions use one-based indices.
    pub saved_selected: usize,
    pub saved_resources: Option<ResourceView>,
    pub history_loading: bool,
    pub configured_workers: usize,
    pub sleep: SleepStats,
    pub governor: Governor,
    pub view: ViewMode,
    pub waterfall_mode: WaterfallMode,
    pub theme: ThemeKind,
    pub colormap: ColormapKind,
    pub heatmap_mode: HeatMapMode,
    pub wave_glyph: WaveGlyph,
    pub visual_drawer: bool,
    pub reduced_motion: bool,
    pub no_ambient: bool,
    pub terminal_focused: bool,
    pub auto_night_active: bool,
    pub ui_cpu_pct: f64,
    pub tty_kibs: f64,
    pub now_ms: u64,
    pub toast: Option<(String, u64)>,
    pub arch: ArchSummary,
    pub kv: KvOccupancy,
    pub beam: BeamSnapshot,
    pub layer_stats: Vec<LayerStat>,
    pub phase_delta: PhaseProfile,
    pub last_commit: Option<CommitTrace>,
    pub encoder_metric: EncoderMetric,
    pub slowmo_started_ms: Option<u64>,
    pub attn_layer: usize,
    pub attn_zoom_head: Option<usize>,
    pub attn_history: VecDeque<AttentionSnapshot>,
    pub wave_trail: WaveTrail,
    pub peak_spring: Spring,
    pub rms_spring: Spring,
    pub last_fx_ms: u64,
    pub train_cfg: TrainUiConfig,
    pub train_device: Option<DeviceIdentity>,
    pub train: Option<TrainSession>,
    pub train_requested: bool,
    pub train_error: Option<String>,
    pub train_device_changed: Option<String>,
    pub(super) train_recovery: Option<super::training::FailedTrainingTake>,
    pub train_profile_overlay: bool,
    pub train_scores: super::train_scores::TrainScoresState,
    pub live_learn: super::live_learn::LiveLearnState,
    pub voice: VoiceRouter,
    pub voice_choreo: Choreography,
    pub voice_cheatsheet: bool,
    pub spotlight: bool,
    pub voice_undo: VecDeque<VoiceUndoState>,
    pub snapshot_flash_until_ms: Option<u64>,
    pub bookmark_count: u64,
    evicted_through: Option<u64>,
    empty_resources: ResourceView,
    transcript_scroll_limit: Cell<Option<usize>>,
}

impl App {
    pub fn new(
        source: String,
        input_format: String,
        model: String,
        build: String,
        power: PowerMode,
        no_color: bool,
    ) -> Self {
        let true_color = std::env::var("COLORTERM").is_ok_and(|v| v == "truecolor" || v == "24bit");
        let ssh_session =
            std::env::var_os("SSH_CONNECTION").is_some() || std::env::var_os("SSH_TTY").is_some();
        Self {
            source,
            input_format,
            model,
            build,
            power,
            no_color,
            true_color,
            state: SourceState::Listening,
            history: VecDeque::new(),
            evicted: 0,
            frozen: false,
            spectrum: false,
            help: false,
            follow: true,
            scroll: 0,
            warning: String::new(),
            signal: SignalSnapshot::default(),
            timeline: super::timeline::Timeline::default(),
            showcase: false,
            xray_scroll: 0,
            spectrum_rows: VecDeque::new(),
            spectrum_seq: 0,
            mel_source_is_engine: false,
            narrowband_input: false,
            metrics: Metrics::default(),
            refresh_fps: power.active_fps(),
            transcript_epoch: 0,
            resources: ResourceView::default(),
            resource_history: false,
            saved_sessions: Vec::new(),
            saved_selected: 0,
            saved_resources: None,
            history_loading: false,
            configured_workers: 1,
            sleep: SleepStats::default(),
            governor: Governor::new(VisualTier::default(), ssh_session),
            view: ViewMode::Cockpit,
            waterfall_mode: WaterfallMode::Auto,
            theme: ThemeKind::default(),
            colormap: ColormapKind::default(),
            heatmap_mode: HeatMapMode::default(),
            wave_glyph: WaveGlyph::default(),
            visual_drawer: false,
            reduced_motion: false,
            no_ambient: false,
            terminal_focused: true,
            auto_night_active: false,
            ui_cpu_pct: 0.0,
            tty_kibs: 0.0,
            now_ms: 0,
            toast: None,
            arch: ArchSummary::default(),
            kv: KvOccupancy::default(),
            beam: BeamSnapshot::default(),
            layer_stats: Vec::new(),
            phase_delta: PhaseProfile::default(),
            last_commit: None,
            encoder_metric: EncoderMetric::default(),
            slowmo_started_ms: None,
            attn_layer: 0,
            attn_zoom_head: None,
            attn_history: VecDeque::with_capacity(32),
            wave_trail: WaveTrail::default(),
            peak_spring: Spring::default(),
            rms_spring: Spring::default(),
            last_fx_ms: 0,
            train_cfg: TrainUiConfig::default(),
            train_device: None,
            train: None,
            train_requested: false,
            train_error: None,
            train_device_changed: None,
            train_recovery: None,
            train_profile_overlay: false,
            train_scores: super::train_scores::TrainScoresState::default(),
            live_learn: super::live_learn::LiveLearnState::default(),
            voice: VoiceRouter::new(VoiceMode::Off),
            voice_choreo: Choreography::default(),
            voice_cheatsheet: false,
            spotlight: false,
            voice_undo: VecDeque::with_capacity(MAX_VOICE_UNDO),
            snapshot_flash_until_ms: None,
            bookmark_count: 0,
            evicted_through: None,
            empty_resources: ResourceView::default(),
            transcript_scroll_limit: Cell::new(None),
        }
    }

    pub fn effective_tier(&self) -> VisualTier {
        self.governor.effective_tier()
    }

    pub fn effective_sweep(&self) -> bool {
        match self.waterfall_mode {
            WaterfallMode::Sweep => true,
            WaterfallMode::Scroll => false,
            WaterfallMode::Auto => self.governor.force_sweep(),
        }
    }

    pub fn set_tier(&mut self, tier: VisualTier) {
        self.governor.set_requested(tier);
        self.set_toast(format!("Visuals → {tier}"));
    }

    pub fn set_view(&mut self, view: ViewMode) {
        let required = match view {
            ViewMode::XRay => VisualTier::V3XRay,
            ViewMode::Lens => VisualTier::V4Lens,
            ViewMode::Beam => VisualTier::V2Studio,
            _ => VisualTier::V0Stealth,
        };
        if self.governor.requested < required {
            self.governor.set_requested(required);
        }
        if self.view == ViewMode::Train
            && view != ViewMode::Train
            && !self.train_scores.is_holding_input()
        {
            self.cancel_training();
        }
        self.view = view;
        self.resource_history = view == ViewMode::Resources;
        self.voice.held_in_train = view == ViewMode::Train || self.train_scores.is_holding_input();
        if view != ViewMode::Night {
            self.auto_night_active = false;
        }
        if view != ViewMode::Train {
            self.train_profile_overlay = false;
        }
    }

    /// Insert a glowing timestamped marker into the visible live transcript (`"bookmark"` voice command).
    pub fn add_bookmark(&mut self) {
        self.bookmark_count += 1;
        let secs = self.metrics.audio_samples as f64 / 16_000.0;
        let mins = (secs / 60.0).floor() as u64;
        let rem = secs - (mins as f64 * 60.0);
        let next_id = self
            .history
            .back()
            .map_or(1_000_000, |s| s.id.saturating_add(1).max(1_000_000));
        let label = format!(
            "★ BOOKMARK #{} · {:02}:{:04.1}",
            self.bookmark_count, mins, rem
        );
        self.history.push_back(Segment {
            id: next_id,
            start_sample: self.metrics.audio_samples,
            end_sample: self.metrics.audio_samples,
            text: label,
            stable_prefix_bytes: 0,
            revisions: 0,
            last_revised_ms: self.now_ms,
            phase: TuiPhase::Final,
            note: "voice bookmark".into(),
            words: Vec::new(),
        });
        while self.history.len() > MAX_SEGMENTS {
            self.history.pop_front();
        }
        self.transcript_epoch = self.transcript_epoch.saturating_add(1);
    }

    pub fn push_voice_undo(&mut self, state: VoiceUndoState) {
        if self.voice_undo.len() >= MAX_VOICE_UNDO {
            self.voice_undo.pop_front();
        }
        self.voice_undo.push_back(state);
    }

    pub fn pop_voice_undo(&mut self) -> Option<VoiceUndoState> {
        self.voice_undo.pop_back()
    }

    /// Clear the on-screen transcript viewport for a clean demo stage (non-destructive to `--output`).
    pub fn clear_visible_transcript(&mut self) {
        self.history.clear();
        self.scroll = 0;
        self.follow = true;
        self.transcript_epoch = self.transcript_epoch.saturating_add(1);
    }

    /// Lazily open the microphone-locked `TrainSession` only when the user explicitly opts in
    /// via `--train`, `F7`, or `t`. Preserves zero-disk-write privacy for normal dictation.
    pub fn ensure_train_session(&mut self, now_ms: u64) {
        if self.live_learn.is_holding_input() {
            self.set_toast("Snippet input parked · p resumes dictation first");
            return;
        }
        if self.train_scores.is_holding_input() {
            self.set_toast("Input parked · c Record · p dictation · s Review");
            return;
        }
        if self.train_error.is_some() {
            self.set_toast(
                "Training is paused after a storage failure; dictation remains available",
            );
            return;
        }
        if let Some(notice) = self.train_device_changed.clone() {
            self.set_toast(notice);
            return;
        }
        self.train_requested = true;
        if self.train.is_some() {
            return;
        }
        let store = match &self.train_cfg.personal_dir {
            Some(dir) => ProfileStore::new(dir),
            None => ProfileStore::new(ProfileStore::default_root()),
        };
        let data_root = store.root().display().to_string();
        let device = match &self.train_device {
            Some(d) => d.clone(),
            None => {
                self.set_toast("ARMING · waiting for audio device readiness");
                return;
            }
        };
        if device
            .device_id
            .as_deref()
            .is_none_or(|id| id.trim().is_empty())
        {
            self.set_toast("Training unavailable: stable microphone identity is missing");
            return;
        }
        let speaker = match std::env::var("USER") {
            Ok(v) if !v.is_empty() => v,
            _ => match std::env::var("USERNAME") {
                Ok(v) if !v.is_empty() => v,
                _ => "speaker".to_owned(),
            },
        };
        match TrainSession::open(
            store,
            &speaker,
            device,
            self.train_cfg.profile.as_deref(),
            self.train_cfg.rate,
            self.train_cfg.undo_window_ms,
            now_ms,
        ) {
            Ok(sess) => {
                let msg = format!(
                    "Self-Train armed · profile {} ({})",
                    sess.profile().profile_id,
                    sess.target_rate().as_str()
                );
                self.train = Some(sess);
                self.set_toast(msg);
            }
            Err(e) => {
                self.pause_training(format!("Cannot open training data at {data_root}: {e}"));
            }
        }
    }

    pub fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), self.now_ms.saturating_add(3_000)));
    }

    pub fn active_toast(&self) -> Option<&str> {
        self.toast
            .as_ref()
            .filter(|(_, until)| self.now_ms <= *until)
            .map(|(msg, _)| msg.as_str())
    }

    pub fn latest_transcript_text(&self) -> String {
        let mut out = Vec::new();
        for row in &self.history {
            if !row.text.trim().is_empty() {
                out.push(row.text.trim());
            }
        }
        out.join("\n")
    }

    pub fn trigger_slowmo(&mut self) {
        self.slowmo_started_ms = Some(self.now_ms);
        self.set_toast("X-Ray 3.0s slow-mo chunk replay");
    }

    pub fn slowmo_progress(&self) -> Option<f64> {
        let start = self.slowmo_started_ms?;
        let elapsed = self.now_ms.saturating_sub(start);
        if elapsed <= 3_000 {
            Some(elapsed as f64 / 3_000.0)
        } else {
            None
        }
    }

    pub fn toggle_resources(&mut self) {
        let next = if !self.resource_history {
            ViewMode::Resources
        } else {
            ViewMode::Cockpit
        };
        self.set_view(next);
    }

    /// Selection never reads the filesystem; the orchestrator submits this path to its loader.
    pub fn select_resource_session(&mut self, delta: i32) -> Option<PathBuf> {
        let next = if delta < 0 {
            self.saved_selected
                .saturating_sub(delta.unsigned_abs() as usize)
        } else {
            self.saved_selected.saturating_add(delta as usize)
        }
        .min(self.saved_sessions.len());
        if next != self.saved_selected {
            self.saved_selected = next;
            self.saved_resources = None;
            self.history_loading = next > 0;
        }
        self.selected_resource_path()
    }

    pub fn selected_resource_path(&self) -> Option<PathBuf> {
        self.saved_selected
            .checked_sub(1)
            .and_then(|index| self.saved_sessions.get(index))
            .map(|session| session.path.clone())
    }

    pub fn set_saved_sessions(&mut self, sessions: Vec<SavedSession>) {
        let selected = self
            .saved_selected
            .checked_sub(1)
            .and_then(|index| self.saved_sessions.get(index))
            .map(|session| session.id.clone());
        self.saved_sessions = sessions;
        self.saved_selected = selected
            .and_then(|id| {
                self.saved_sessions
                    .iter()
                    .position(|session| session.id == id)
                    .map(|index| index + 1)
            })
            .unwrap_or(0);
        if self.saved_selected == 0 {
            self.saved_resources = None;
            self.history_loading = false;
        }
    }

    pub fn show_resources(&self) -> &ResourceView {
        if self.saved_selected > 0 {
            self.saved_resources
                .as_ref()
                .unwrap_or(&self.empty_resources)
        } else {
            &self.resources
        }
    }
}

#[cfg(test)]
#[path = "app_tests.rs"]
mod tests;
