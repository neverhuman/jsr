//! Real-time partial-stream Voice Pilot command router for the Observatory TUI.
//!
//! Fires directly off live `UiEvent::Partial` emissions (~160–250 ms) using a monotonic
//! word cursor so single-word commands and chained multi-command bursts ("cinema ember xray
//! slow mo") trigger once cleanly with zero double-fires, 3-mode Pilot/Wake/Off control,
//! bounded 1-edit fuzzy matching on >=6-char stems, and automatic Wake-word safety in Train.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::str::FromStr;

use super::render::EncoderMetric;
use super::theme::{ColormapKind, ThemeKind};
use super::tiers::{ViewMode, VisualTier, WaterfallMode, WaveGlyph};

#[path = "voice_vocab.rs"]
mod vocab;

use vocab::{
    is_two_word_prefix, match_command_at, match_single_word_or_fuzzy, match_two_words,
    match_wake_prefix, tokenize_voice,
};

const MAX_RECENT_EVENTS: usize = 6;
const SAME_ACTION_COOLDOWN_MS: u64 = 280;
const PREFIX_SETTLE_MS: u64 = 220;

/// Operating mode for the Voice Pilot router.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VoiceMode {
    /// Disabled (default): zero effect on dictation, benchmarks, or output.
    #[default]
    Off,
    /// Instant single-word driving off live streaming partials (~160 ms).
    Pilot,
    /// Free dictation; commands trigger only after a wake word ("isosyll ..." / "pilot ...").
    Wake,
}

impl VoiceMode {
    pub fn is_enabled(self) -> bool {
        self != Self::Off
    }

    pub fn cycle(self) -> Self {
        match self {
            Self::Off => Self::Pilot,
            Self::Pilot => Self::Wake,
            Self::Wake => Self::Off,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Pilot => "pilot",
            Self::Wake => "wake",
        }
    }
}

impl fmt::Display for VoiceMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

impl FromStr for VoiceMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "off" | "false" | "0" => Ok(Self::Off),
            "pilot" | "on" | "true" | "1" => Ok(Self::Pilot),
            "wake" | "dictate" | "hybrid" => Ok(Self::Wake),
            _ => Err(format!(
                "--voice-control must be off|pilot|wake (got '{value}')"
            )),
        }
    }
}

/// Multi-setting instant showcase preset scenes triggered by a single spoken word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VoiceScene {
    /// V5 Cinema + Phosphor CRT + Viridis + F2 Neural X-Ray.
    Cyber,
    /// V5 Cinema + Phosphor CRT + Viridis + Sweep + Braille + F2 Neural X-Ray.
    Matrix,
    /// V5 Cinema + Obsidian + Inferno + Sweep + Braille + Cockpit.
    Overdrive,
    /// V5 Cinema + Ember + Inferno + Scroll Waterfall + Cockpit.
    Volcano,
    /// V4 Lens + Obsidian + Ocean + F3 6-Head RoPE Attention Lens.
    Arctic,
    /// V2 Studio + Paper + Viridis + Scroll + Cockpit.
    Daylight,
    /// V0 Stealth + Obsidian + Cockpit (<0.5% CPU distraction-free focus).
    Focus,
}

impl VoiceScene {
    pub fn label(self) -> &'static str {
        match self {
            Self::Cyber => "Scene: Cyber X-Ray",
            Self::Matrix => "Scene: Matrix Spine",
            Self::Overdrive => "Scene: Cinema Overdrive",
            Self::Volcano => "Scene: Volcano Inferno",
            Self::Arctic => "Scene: Arctic Attention",
            Self::Daylight => "Scene: Daylight Studio",
            Self::Focus => "Scene: Stealth Focus",
        }
    }
}

/// Typed TUI command parsed from live speech.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VoiceAction {
    SetView(ViewMode),
    NextView,
    PrevView,
    Undo,
    SetTier(VisualTier),
    StepTierUp,
    StepTierDown,
    ToggleGovernor,
    SetTheme(ThemeKind),
    NextTheme,
    SetColormap(ColormapKind),
    NextColormap,
    SetWaterfall(WaterfallMode),
    SetWaveGlyph(WaveGlyph),
    ToggleSpectrum,
    TriggerSlowMo,
    SetEncoderMetric(EncoderMetric),
    NextEncoderMetric,
    SetAttnLayer(usize),
    StepAttnLayer(i32),
    TopAttnLayer,
    BottomAttnLayer,
    ZoomAttnHead(usize),
    NextAttnHead,
    ToggleZoomHead,
    AllAttnHeads,
    ApplyScene(VoiceScene),
    StartShowcaseTour,
    NextTourAct,
    StartThemeCycle,
    StopChoreography,
    ToggleSpotlight,
    Freeze,
    Resume,
    ScrollOlder,
    ScrollNewer,
    ScrollTop,
    SnapshotSvg,
    CopyTranscript,
    AddBookmark,
    ClearViewport,
    ToggleVisualDrawer,
    ToggleVoiceCheatsheet,
    DismissOverlay,
    SetVoiceMode(VoiceMode),
    TrainUndo,
    TrainKeep,
    TrainRedo,
    TrainSkip,
}

impl VoiceAction {
    pub fn label(self) -> String {
        match self {
            Self::SetView(v) => v.short_label().to_owned(),
            Self::NextView => "Next View".into(),
            Self::PrevView => "Previous View".into(),
            Self::Undo => "Undo Last Voice Action".into(),
            Self::SetTier(t) => format!("Tier {t}"),
            Self::StepTierUp => "Visuals Up".into(),
            Self::StepTierDown => "Visuals Down".into(),
            Self::ToggleGovernor => "Toggle Auto-Governor".into(),
            Self::SetTheme(t) => format!("Theme: {}", t.label()),
            Self::NextTheme => "Next Theme".into(),
            Self::SetColormap(c) => format!("Colormap: {}", c.label()),
            Self::NextColormap => "Next Colormap".into(),
            Self::SetWaterfall(m) => format!("Waterfall: {}", m.label()),
            Self::SetWaveGlyph(g) => format!("Wave: {}", g.label()),
            Self::ToggleSpectrum => "Toggle Spectrum".into(),
            Self::TriggerSlowMo => "3s Neural Slow-Mo".into(),
            Self::SetEncoderMetric(m) => format!("X-Ray: {}", m.label()),
            Self::NextEncoderMetric => "Next X-Ray Metric".into(),
            Self::SetAttnLayer(n) => format!("Attention Layer {}", n + 1),
            Self::StepAttnLayer(d) if d > 0 => "Layer Deeper".into(),
            Self::StepAttnLayer(_) => "Layer Shallower".into(),
            Self::TopAttnLayer => "Top Conformer Layer".into(),
            Self::BottomAttnLayer => "Bottom Conformer Layer".into(),
            Self::ZoomAttnHead(h) => format!("Attention Head {}", h + 1),
            Self::NextAttnHead => "Next Attention Head".into(),
            Self::ToggleZoomHead => "Toggle Head Zoom".into(),
            Self::AllAttnHeads => "All Heads Grid".into(),
            Self::ApplyScene(s) => s.label().to_owned(),
            Self::StartShowcaseTour => "18s Observatory Tour".into(),
            Self::NextTourAct => "Next Tour Act".into(),
            Self::StartThemeCycle => "OKLab Theme Cycle".into(),
            Self::StopChoreography => "Stop Tour / Cycle".into(),
            Self::ToggleSpotlight => "Spotlight Teleprompter".into(),
            Self::Freeze => "Display Frozen".into(),
            Self::Resume => "Display Resumed".into(),
            Self::ScrollOlder => "Scroll Older".into(),
            Self::ScrollNewer => "Scroll Newer".into(),
            Self::ScrollTop => "Jump To Latest".into(),
            Self::SnapshotSvg => "SVG Snapshot".into(),
            Self::CopyTranscript => "Copy (OSC-52)".into(),
            Self::AddBookmark => "Transcript Bookmark".into(),
            Self::ClearViewport => "Stage Cleared".into(),
            Self::ToggleVisualDrawer => "Visual Drawer".into(),
            Self::ToggleVoiceCheatsheet => "Voice Command Deck".into(),
            Self::DismissOverlay => "Dismiss Overlay".into(),
            Self::SetVoiceMode(VoiceMode::Off) => "Voice Pilot OFF".into(),
            Self::SetVoiceMode(VoiceMode::Wake) => "Voice Mode: WAKE".into(),
            Self::SetVoiceMode(VoiceMode::Pilot) => "Voice Mode: PILOT".into(),
            Self::TrainUndo => "Train: Undo Take".into(),
            Self::TrainKeep => "Train: Keep Take".into(),
            Self::TrainRedo => "Train: Redo Prompt".into(),
            Self::TrainSkip => "Train: Skip Prompt".into(),
        }
    }

    pub fn category(self) -> &'static str {
        match self {
            Self::SetView(_) | Self::NextView | Self::PrevView | Self::Undo => "VIEWS",
            Self::SetTier(_) | Self::StepTierUp | Self::StepTierDown | Self::ToggleGovernor => {
                "TIERS"
            }
            Self::SetTheme(_) | Self::NextTheme => "THEMES",
            Self::SetColormap(_)
            | Self::NextColormap
            | Self::SetWaterfall(_)
            | Self::SetWaveGlyph(_)
            | Self::ToggleSpectrum => "COLORMAPS",
            Self::TriggerSlowMo
            | Self::SetEncoderMetric(_)
            | Self::NextEncoderMetric
            | Self::SetAttnLayer(_)
            | Self::StepAttnLayer(_)
            | Self::TopAttnLayer
            | Self::BottomAttnLayer
            | Self::ZoomAttnHead(_)
            | Self::NextAttnHead
            | Self::ToggleZoomHead
            | Self::AllAttnHeads => "NEURAL",
            Self::ApplyScene(_)
            | Self::StartShowcaseTour
            | Self::NextTourAct
            | Self::StartThemeCycle
            | Self::StopChoreography
            | Self::ToggleSpotlight => "SCENES",
            _ => "STAGECRAFT",
        }
    }
}

/// Recorded fired voice command for the live Voice Pilot HUD and latency telemetry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceCommandEvent {
    pub spoken: String,
    pub label: String,
    pub action: VoiceAction,
    pub latency_ms: u64,
    pub at_ms: u64,
}

#[derive(Debug, Clone)]
struct PendingPrefix {
    segment_id: u64,
    word_index: usize,
    word: String,
    seen_at_ms: u64,
}

/// Stateful streaming partial-text command router with monotonic word cursor.
#[derive(Debug, Default, Clone)]
pub struct VoiceRouter {
    pub mode: VoiceMode,
    pub held_in_train: bool,
    last_segment_id: Option<u64>,
    consumed_words: usize,
    segment_last_word_ms: Option<u64>,
    pending_prefix: Option<PendingPrefix>,
    last_fired_ms: BTreeMap<String, u64>,
    pub recent: VecDeque<VoiceCommandEvent>,
    pub last_heard: String,
}

impl VoiceRouter {
    pub fn new(mode: VoiceMode) -> Self {
        Self {
            mode,
            ..Self::default()
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.mode.is_enabled()
    }

    pub fn effective_wake_only(&self) -> bool {
        self.mode == VoiceMode::Wake || self.held_in_train
    }

    pub fn cycle_mode(&mut self) -> VoiceMode {
        self.mode = self.mode.cycle();
        self.pending_prefix = None;
        self.mode
    }

    pub fn set_mode(&mut self, mode: VoiceMode) {
        self.mode = mode;
        if mode == VoiceMode::Off {
            self.pending_prefix = None;
        }
    }

    pub fn has_pending_prefix(&self) -> bool {
        self.pending_prefix.is_some()
    }

    pub fn last_event(&self) -> Option<&VoiceCommandEvent> {
        self.recent.front()
    }

    /// Consume a live streaming partial update and immediately return any matched commands.
    pub fn on_partial(
        &mut self,
        segment_id: u64,
        text: &str,
        now_ms: u64,
    ) -> Vec<VoiceCommandEvent> {
        if !self.is_enabled() {
            return Vec::new();
        }
        self.sync_segment(segment_id, now_ms);
        let words = tokenize_voice(text);
        self.update_last_heard(&words);
        self.scan_words(segment_id, &words, now_ms, false)
    }

    /// Consume a finalized segment boundary, flushing any trailing held 1-word command.
    pub fn on_endpoint(
        &mut self,
        segment_id: u64,
        text: &str,
        now_ms: u64,
    ) -> Vec<VoiceCommandEvent> {
        if !self.is_enabled() {
            self.pending_prefix = None;
            return Vec::new();
        }
        self.sync_segment(segment_id, now_ms);
        let words = tokenize_voice(text);
        self.update_last_heard(&words);
        let events = self.scan_words(segment_id, &words, now_ms, true);
        self.pending_prefix = None;
        events
    }

    /// Periodic tick (`~100 ms`) to settle any 1-word fallback waiting on a multi-word prefix.
    pub fn on_tick(&mut self, now_ms: u64) -> Option<VoiceCommandEvent> {
        if !self.is_enabled() || self.effective_wake_only() {
            self.pending_prefix = None;
            return None;
        }
        let pending = self.pending_prefix.as_ref()?;
        if now_ms.saturating_sub(pending.seen_at_ms) < PREFIX_SETTLE_MS {
            return None;
        }
        let pending = self.pending_prefix.take()?;
        if self.last_segment_id != Some(pending.segment_id)
            || pending.word_index < self.consumed_words
        {
            return None;
        }
        let action = match_single_word_or_fuzzy(&pending.word)?;
        self.consumed_words = pending.word_index + 1;
        self.emit(pending.word, action, now_ms)
    }

    fn sync_segment(&mut self, segment_id: u64, now_ms: u64) {
        if self.last_segment_id != Some(segment_id) {
            self.last_segment_id = Some(segment_id);
            self.consumed_words = 0;
            self.segment_last_word_ms = Some(now_ms);
            self.pending_prefix = None;
        }
    }

    fn update_last_heard(&mut self, words: &[String]) {
        let start = words.len().saturating_sub(4);
        self.last_heard = words[start..].join(" ");
    }

    fn scan_words(
        &mut self,
        segment_id: u64,
        words: &[String],
        now_ms: u64,
        is_final: bool,
    ) -> Vec<VoiceCommandEvent> {
        if words.len() < self.consumed_words {
            self.consumed_words = words.len();
            self.pending_prefix = None;
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut idx = self.consumed_words;
        let wake_only = self.effective_wake_only();
        let in_train = self.held_in_train;

        while idx < words.len() {
            if wake_only {
                let Some(after_wake) = match_wake_prefix(words, idx) else {
                    if idx + 1 < words.len() || is_final {
                        idx += 1;
                        self.consumed_words = idx;
                    } else {
                        break;
                    }
                    continue;
                };
                if after_wake >= words.len() {
                    if is_final {
                        self.consumed_words = words.len();
                    }
                    break;
                }
                if let Some((action, span)) =
                    match_command_at(words, after_wake, in_train, is_final)
                {
                    if span == 0 {
                        // Holding briefly for second word after wake.
                        break;
                    }
                    let spoken = words[idx..after_wake + span].join(" ");
                    idx = after_wake + span;
                    self.consumed_words = idx;
                    if let Some(ev) = self.emit(spoken, action, now_ms) {
                        out.push(ev);
                    }
                    continue;
                }
                if after_wake + 1 < words.len() || is_final {
                    idx = after_wake + 1;
                    self.consumed_words = idx;
                } else {
                    break;
                }
                continue;
            }

            // PILOT mode: instant single-word & 2-word streaming match.
            if idx + 1 < words.len() {
                if let Some(action) = match_two_words(&words[idx], &words[idx + 1]) {
                    let spoken = format!("{} {}", words[idx], words[idx + 1]);
                    self.pending_prefix = None;
                    idx += 2;
                    self.consumed_words = idx;
                    if let Some(ev) = self.emit(spoken, action, now_ms) {
                        out.push(ev);
                    }
                    continue;
                }
            }

            let w = &words[idx];
            if !is_final && idx + 1 == words.len() && is_two_word_prefix(w) {
                let seen_at = match &self.pending_prefix {
                    Some(p) if p.segment_id == segment_id && p.word_index == idx => p.seen_at_ms,
                    _ => now_ms,
                };
                self.pending_prefix = Some(PendingPrefix {
                    segment_id,
                    word_index: idx,
                    word: w.clone(),
                    seen_at_ms: seen_at,
                });
                break;
            }

            if let Some(action) = match_single_word_or_fuzzy(w) {
                self.pending_prefix = None;
                let spoken = w.clone();
                idx += 1;
                self.consumed_words = idx;
                if let Some(ev) = self.emit(spoken, action, now_ms) {
                    out.push(ev);
                }
                continue;
            }

            if idx + 1 < words.len() || is_final {
                self.pending_prefix = None;
                idx += 1;
                self.consumed_words = idx;
            } else {
                break;
            }
        }
        out
    }

    fn emit(
        &mut self,
        spoken: String,
        action: VoiceAction,
        now_ms: u64,
    ) -> Option<VoiceCommandEvent> {
        let key = action.label();
        if let Some(&prev_ms) = self.last_fired_ms.get(&key) {
            if now_ms.saturating_sub(prev_ms) < SAME_ACTION_COOLDOWN_MS {
                return None;
            }
        }
        self.last_fired_ms.insert(key.clone(), now_ms);
        let latency_ms = match self.segment_last_word_ms {
            Some(prev) => now_ms.saturating_sub(prev).clamp(40, 480),
            None => 120,
        };
        self.segment_last_word_ms = Some(now_ms);
        let ev = VoiceCommandEvent {
            spoken,
            label: key,
            action,
            latency_ms,
            at_ms: now_ms,
        };
        self.recent.push_front(ev.clone());
        while self.recent.len() > MAX_RECENT_EVENTS {
            self.recent.pop_back();
        }
        Some(ev)
    }
}

#[cfg(test)]
#[path = "voice_tests.rs"]
mod tests;
