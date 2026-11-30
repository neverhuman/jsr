//! Bounded display state. Complete final-text persistence belongs to the session orchestrator.

use std::cell::Cell;
use std::collections::VecDeque;
use std::path::PathBuf;

use unicode_segmentation::UnicodeSegmentation;

use ultra_engine::telemetry::{
    ArchSummary, AttentionSnapshot, BeamSnapshot, CommitTrace, KvOccupancy, LayerStat, PhaseProfile,
};

use super::cadence::UiTimingSnapshot;
use super::fx::{Spring, WaveTrail};
use super::render::EncoderMetric;
use super::sanitize::sanitize_display;
use super::scheduler::PowerMode;
use super::telemetry::SignalSnapshot;
use super::theme::{ColormapKind, ThemeKind};
use super::tiers::{Governor, ViewMode, VisualTier, WaterfallMode, WaveGlyph};
use super::voice::{VoiceMode, VoiceRouter};
use super::voice_exec::{Choreography, VoiceUndoState, MAX_VOICE_UNDO};
use crate::monitor::{ResourceView, SavedSession};
use crate::sleep::SleepStats;
use ultra_personal::{DeviceIdentity, ProfileStore, RateBucket, TrainSession};

#[derive(Debug, Clone)]
pub struct TrainUiConfig {
    pub profile: Option<String>,
    pub rate: RateBucket,
    pub undo_window_ms: Option<u64>,
    pub personal_dir: Option<PathBuf>,
}

impl Default for TrainUiConfig {
    fn default() -> Self {
        Self {
            profile: None,
            rate: RateBucket::Normal,
            undo_window_ms: None,
            personal_dir: None,
        }
    }
}

pub const MAX_SEGMENTS: usize = 2_000;
pub const MAX_HISTORY_BYTES: usize = 4 * 1_024 * 1_024;
pub const MAX_SPECTRUM_ROWS: usize = 240;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceState {
    Listening,
    Paused,
    Draining,
    Finished,
    Cancelled,
    Failed,
}

impl SourceState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Listening => "LISTENING",
            Self::Paused => "PAUSED",
            Self::Draining => "DRAINING",
            Self::Finished => "FINISHED",
            Self::Cancelled => "CANCELLED",
            Self::Failed => "FAILED",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TuiPhase {
    Provisional,
    Pending,
    Final,
    Incomplete,
}

#[derive(Debug, Clone)]
pub struct Segment {
    pub id: u64,
    pub start_sample: u64,
    pub end_sample: u64,
    pub text: String,
    pub stable_prefix_bytes: usize,
    pub revisions: u64,
    pub last_revised_ms: u64,
    pub phase: TuiPhase,
    pub note: String,
}

impl Segment {
    fn new(id: u64) -> Self {
        Self {
            id,
            start_sample: 0,
            end_sample: 0,
            text: String::new(),
            stable_prefix_bytes: 0,
            revisions: 0,
            last_revised_ms: 0,
            phase: TuiPhase::Provisional,
            note: String::new(),
        }
    }

    fn update_text(&mut self, text: String, now_ms: u64) {
        let text = bounded_text(sanitize_display(&text).into_owned(), MAX_HISTORY_BYTES / 2);
        if text != self.text {
            if !self.text.is_empty() {
                self.revisions += 1;
                self.last_revised_ms = now_ms;
            }
            self.stable_prefix_bytes = common_prefix_bytes(&self.text, &text);
            self.text = text;
        }
    }
}

/// Lexical stability is a display comparison, not an acoustic probability.
pub fn common_prefix_bytes(a: &str, b: &str) -> usize {
    a.graphemes(true)
        .zip(b.graphemes(true))
        .take_while(|(a, b)| a == b)
        .map(|(_, b)| b.len())
        .sum()
}

fn bounded_text(value: String, maximum: usize) -> String {
    if value.len() <= maximum {
        return value;
    }
    let mut end = maximum.saturating_sub(" … [display clipped]".len());
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    format!("{} … [display clipped]", &value[..end])
}

pub enum UiEvent {
    Partial {
        id: u64,
        text: String,
    },
    Endpoint {
        id: u64,
        start_sample: u64,
        end_sample: u64,
        provisional: String,
        truncated: bool,
    },
    Final {
        id: u64,
        text: String,
        wall_ms: f64,
    },
    CommitTrace(CommitTrace),
    Incomplete {
        id: u64,
        reason: String,
    },
    State(SourceState),
    Warning(String),
}

#[derive(Debug, Default, Clone)]
pub struct Metrics {
    pub process_cpu_percent: Option<f64>,
    pub rss_bytes: Option<u64>,
    pub package_idle_wakeups: Option<u64>,
    pub interrupt_wakeups: Option<u64>,
    pub chunk_p50_ms: f64,
    pub chunk_p95_ms: f64,
    pub live_decode_calls: u64,
    pub refinement_ms: f64,
    /// Input frames awaiting ingestion; the input format supplies their sample rate.
    pub backlog: usize,
    pub endpoint_remaining_ms: Option<u64>,
    pub queued_refinements: usize,
    pub draws: u64,
    /// Normalized source sample clock, independent of pause time and wall time.
    pub audio_samples: u64,
    /// Age since publication by the live worker; not capture-to-text latency.
    pub source_age_ms: Option<f64>,
    pub ui_timing: UiTimingSnapshot,
}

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
    pub train_profile_overlay: bool,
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
            train_profile_overlay: false,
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
        self.view = view;
        self.resource_history = view == ViewMode::Resources;
        self.voice.held_in_train = view == ViewMode::Train;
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
        if self.train.is_some() {
            return;
        }
        let store = match &self.train_cfg.personal_dir {
            Some(dir) => ProfileStore::new(dir),
            None => ProfileStore::new(ProfileStore::default_root()),
        };
        let device = match &self.train_device {
            Some(d) => d.clone(),
            None => DeviceIdentity {
                os: std::env::consts::OS.to_owned(),
                backend: "default".to_owned(),
                device_id: None,
                device_name: self.source.clone(),
                sample_rate_hz: 16_000,
                channels: 1,
                sample_format: "i16".to_owned(),
                channel_policy: "mono".to_owned(),
            },
        };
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
                self.set_toast(format!("Self-Train init failed: {e}"));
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
        self.resource_history = !self.resource_history;
        self.view = if self.resource_history {
            ViewMode::Resources
        } else {
            ViewMode::Cockpit
        };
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

    fn segment_mut(&mut self, id: u64) -> &mut Segment {
        let index = self.history.iter().position(|row| row.id == id);
        match index {
            Some(index) => &mut self.history[index],
            None => {
                let index = self
                    .history
                    .iter()
                    .position(|row| row.id > id)
                    .unwrap_or(self.history.len());
                self.history.insert(index, Segment::new(id));
                &mut self.history[index]
            }
        }
    }

    pub fn apply(&mut self, event: UiEvent) -> bool {
        let id = match &event {
            UiEvent::Partial { id, .. }
            | UiEvent::Endpoint { id, .. }
            | UiEvent::Final { id, .. }
            | UiEvent::Incomplete { id, .. } => Some(*id),
            UiEvent::State(_) | UiEvent::Warning(_) | UiEvent::CommitTrace(_) => None,
        };
        if id.is_some_and(|id| self.evicted_through.is_some_and(|through| id <= through)) {
            return false;
        }
        match event {
            UiEvent::Partial { id, text } => {
                if text.is_empty() && !self.history.iter().any(|row| row.id == id) {
                    return false;
                }
                let now_ms = self.now_ms;
                let row = self.segment_mut(id);
                if row.phase != TuiPhase::Provisional || row.text == text {
                    return false;
                }
                row.update_text(text, now_ms);
            }
            UiEvent::Endpoint {
                id,
                start_sample,
                end_sample,
                provisional,
                truncated,
            } => {
                let now_ms = self.now_ms;
                let row = self.segment_mut(id);
                if matches!(row.phase, TuiPhase::Final | TuiPhase::Incomplete) {
                    return false;
                }
                row.start_sample = start_sample;
                row.end_sample = end_sample;
                row.update_text(provisional, now_ms);
                row.phase = if truncated {
                    TuiPhase::Incomplete
                } else {
                    TuiPhase::Pending
                };
                if truncated {
                    row.note = "PCM window truncated; provisional text only".into();
                }
            }
            UiEvent::Final { id, text, wall_ms } => {
                let now_ms = self.now_ms;
                let row = self.segment_mut(id);
                if matches!(row.phase, TuiPhase::Final | TuiPhase::Incomplete) {
                    return false;
                }
                row.update_text(text, now_ms);
                row.phase = TuiPhase::Final;
                self.metrics.refinement_ms = wall_ms;
            }
            UiEvent::CommitTrace(trace) => {
                self.last_commit = Some(trace);
            }
            UiEvent::Incomplete { id, reason } => {
                let row = self.segment_mut(id);
                if row.phase == TuiPhase::Final {
                    return false;
                }
                row.phase = TuiPhase::Incomplete;
                row.note = bounded_text(sanitize_display(&reason).into_owned(), 4_096);
            }
            UiEvent::State(state) => {
                if self.state == state {
                    return false;
                }
                self.state = state;
            }
            UiEvent::Warning(warning) => {
                let warning = bounded_text(sanitize_display(&warning).into_owned(), 4_096);
                if self.warning == warning {
                    return false;
                }
                self.warning = warning;
            }
        }
        if id.is_some() {
            self.transcript_epoch = self.transcript_epoch.wrapping_add(1);
            self.invalidate_transcript_layout();
        }
        self.enforce_history_limit();
        true
    }

    pub fn history_bytes(&self) -> usize {
        self.history
            .iter()
            .map(|r| r.text.len() + r.note.len())
            .sum()
    }

    fn enforce_history_limit(&mut self) {
        let mut bytes = self.history_bytes();
        while self.history.len() > MAX_SEGMENTS || bytes > MAX_HISTORY_BYTES {
            if let Some(row) = self.history.pop_front() {
                bytes -= row.text.len() + row.note.len();
                self.evicted_through =
                    Some(self.evicted_through.map_or(row.id, |id| id.max(row.id)));
                self.evicted += 1;
            } else {
                break;
            }
        }
    }

    pub fn push_attention(&mut self, snap: AttentionSnapshot) {
        if self
            .attn_history
            .back()
            .is_some_and(|prev| prev.layer != snap.layer)
        {
            self.attn_history.clear();
        }
        if self.attn_history.len() == 32 {
            self.attn_history.pop_front();
        }
        self.attn_history.push_back(snap);
    }

    pub fn push_spectrum(&mut self, bins: &[f32]) {
        if self.spectrum_rows.len() == MAX_SPECTRUM_ROWS {
            self.spectrum_rows.pop_front();
        }
        self.spectrum_rows
            .push_back(bins.iter().copied().take(128).collect());
        self.spectrum_seq = self.spectrum_seq.wrapping_add(1);
    }

    pub fn mark_all_incomplete(&mut self, reason: &str) {
        self.transcript_epoch = self.transcript_epoch.wrapping_add(1);
        self.invalidate_transcript_layout();
        for row in &mut self.history {
            if matches!(row.phase, TuiPhase::Provisional | TuiPhase::Pending) {
                row.phase = TuiPhase::Incomplete;
                row.note = bounded_text(reason.to_owned(), 4_096);
            }
        }
        self.enforce_history_limit();
    }

    /// Existing key routing supplies positive PageUp and negative PageDown.
    pub fn scroll_page(&mut self, delta: i32, height: usize) {
        let amount = height.max(1).saturating_mul(delta.unsigned_abs() as usize);
        let limit = self.transcript_scroll_limit.get().unwrap_or(usize::MAX);
        let current = self.scroll.min(limit);
        self.scroll = if delta < 0 {
            current.saturating_add(amount).min(limit)
        } else {
            current.saturating_sub(amount)
        };
        self.follow = self.scroll == 0;
    }

    fn invalidate_transcript_layout(&mut self) {
        if let Some(limit) = self.transcript_scroll_limit.take() {
            self.scroll = self.scroll.min(limit);
        }
    }

    /// UI-only layout cache; discovering the end does not mutate transcript content.
    pub(super) fn transcript_scroll_limit(&self) -> Option<usize> {
        self.transcript_scroll_limit.get()
    }

    pub(super) fn cache_transcript_scroll_limit(&self, limit: Option<usize>) {
        self.transcript_scroll_limit.set(limit);
    }

    pub fn follow(&mut self) {
        self.follow = true;
        self.scroll = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn example() -> App {
        let mut app = App::new(
            "Built-in microphone".into(),
            "48,000 Hz · stereo · f32".into(),
            "v4.2.0 · live c4 / commit c16 B16".into(),
            "aarch64 · NEON · test-build".into(),
            PowerMode::Auto,
            false,
        );
        app.true_color = true;
        app
    }

    #[test]
    fn resource_selection_is_bounded_and_survives_saved_list_refresh() {
        let mut app = example();
        let saved = |name: &str| SavedSession {
            id: name.into(),
            path: format!("{name}.jsonl").into(),
            ..Default::default()
        };
        app.set_saved_sessions(vec![saved("one"), saved("two")]);
        assert_eq!(
            app.select_resource_session(i32::MAX),
            Some("two.jsonl".into())
        );
        assert!(app.history_loading);
        app.set_saved_sessions(vec![saved("two"), saved("one")]);
        assert_eq!(app.saved_selected, 1);
        assert_eq!(app.selected_resource_path(), Some("two.jsonl".into()));
        app.set_saved_sessions(vec![saved("one")]);
        assert_eq!(app.saved_selected, 0);
        assert!(!app.history_loading);
        assert_eq!(app.select_resource_session(i32::MIN), None);
        app.toggle_resources();
        assert!(app.resource_history);
        app.toggle_resources();
        assert!(!app.resource_history);
    }

    #[test]
    fn revisions_are_grapheme_safe_and_finals_are_immutable() {
        assert_eq!(
            common_prefix_bytes("cafe\u{301} 猫", "cafe\u{301} 犬"),
            "cafe\u{301} ".len()
        );
        let mut app = example();
        app.apply(UiEvent::Partial {
            id: 0,
            text: "HELLO CAT".into(),
        });
        app.apply(UiEvent::Partial {
            id: 0,
            text: "HELLO WORLD".into(),
        });
        assert_eq!(app.history[0].stable_prefix_bytes, 6);
        assert_eq!(app.history[0].revisions, 1);
        app.apply(UiEvent::Final {
            id: 0,
            text: "HELLO WORLD".into(),
            wall_ms: 12.0,
        });
        assert!(!app.apply(UiEvent::Final {
            id: 0,
            text: "WRONG".into(),
            wall_ms: 99.0
        }));
        assert_eq!(app.history[0].text, "HELLO WORLD");
    }

    #[test]
    fn truncation_remains_explicitly_incomplete() {
        let mut app = example();
        app.apply(UiEvent::Endpoint {
            id: 0,
            start_sample: 0,
            end_sample: 640_001,
            provisional: "PROVISIONAL".into(),
            truncated: true,
        });
        assert_eq!(app.history[0].phase, TuiPhase::Incomplete);
        assert!(!app.apply(UiEvent::Final {
            id: 0,
            text: "CLAIMED FINAL".into(),
            wall_ms: 0.0
        }));
    }

    #[test]
    fn display_clipping_keeps_the_stability_split_on_a_character_boundary() {
        let mut row = Segment::new(0);
        let prefix = "a".repeat(MAX_HISTORY_BYTES / 2);
        row.update_text(format!("{prefix}猫"), 0);
        row.update_text(format!("{prefix}犬"), 10);
        assert!(row.text.is_char_boundary(row.stable_prefix_bytes));
        assert_eq!(row.revisions, 0); // Both inputs have the same clipped display text.
    }

    #[test]
    fn display_limits_and_scrolling_do_not_need_complete_output_in_memory() {
        let mut app = example();
        for id in 0..2_010 {
            app.apply(UiEvent::Final {
                id,
                text: format!("segment {id}"),
                wall_ms: 0.0,
            });
        }
        assert_eq!(app.history.len(), MAX_SEGMENTS);
        assert_eq!(app.evicted, 10);
        assert!(!app.apply(UiEvent::Partial {
            id: 0,
            text: "RESURRECTED".into()
        }));
        assert_eq!(app.history.len(), MAX_SEGMENTS);
        for id in 2_010..2_014 {
            app.apply(UiEvent::Final {
                id,
                text: "猫".repeat(MAX_HISTORY_BYTES / 3),
                wall_ms: 0.0,
            });
        }
        assert!(app.history_bytes() <= MAX_HISTORY_BYTES);
        app.scroll_page(-1, 20);
        assert!(!app.follow);
        app.follow();
        assert_eq!(app.scroll, 0);
        for _ in 0..300 {
            app.push_spectrum(&[0.5; 64]);
        }
        assert_eq!(app.spectrum_rows.len(), MAX_SPECTRUM_ROWS);
    }
}
