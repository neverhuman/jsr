//! Real-time partial-stream Voice Pilot command router for the Observatory TUI.
//!
//! Fires directly off live `UiEvent::Partial` emissions (~160–250 ms) using a monotonic
//! word cursor so single-word commands and chained multi-command bursts ("cinema ember xray
//! slow mo") trigger once cleanly with zero double-fires and smart prefix disambiguation.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};

use super::render::EncoderMetric;
use super::theme::{ColormapKind, ThemeKind};
use super::tiers::{ViewMode, VisualTier, WaterfallMode, WaveGlyph};

const MAX_RECENT_EVENTS: usize = 6;
const SAME_ACTION_COOLDOWN_MS: u64 = 280;
const PREFIX_SETTLE_MS: u64 = 220;

/// Multi-setting instant showcase preset scenes triggered by a single spoken word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VoiceScene {
    /// V5 Cinema + Phosphor CRT + Viridis + F2 Neural X-Ray.
    Cyber,
    /// V5 Cinema + Ember + Inferno + Scroll Waterfall + Cockpit.
    Volcano,
    /// V4 Lens + Obsidian + Ocean + F3 6-Head RoPE Attention Lens.
    Arctic,
    /// V0 Stealth + Cockpit (<0.5% CPU distraction-free focus).
    Focus,
}

impl VoiceScene {
    pub fn label(self) -> &'static str {
        match self {
            Self::Cyber => "Scene: Cyber X-Ray",
            Self::Volcano => "Scene: Volcano Inferno",
            Self::Arctic => "Scene: Arctic Attention",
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
    SetTier(VisualTier),
    StepTierUp,
    StepTierDown,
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
    ZoomAttnHead(usize),
    AllAttnHeads,
    ApplyScene(VoiceScene),
    StartShowcaseTour,
    StartThemeCycle,
    StopChoreography,
    Freeze,
    Resume,
    SnapshotSvg,
    CopyTranscript,
    AddBookmark,
    ClearViewport,
    ToggleVisualDrawer,
    ToggleVoiceCheatsheet,
    VoiceOff,
}

impl VoiceAction {
    pub fn label(self) -> String {
        match self {
            Self::SetView(v) => v.short_label().to_owned(),
            Self::NextView => "Next View".into(),
            Self::PrevView => "Previous View".into(),
            Self::SetTier(t) => format!("Tier {t}"),
            Self::StepTierUp => "Visuals Up".into(),
            Self::StepTierDown => "Visuals Down".into(),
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
            Self::ZoomAttnHead(h) => format!("Attention Head {}", h + 1),
            Self::AllAttnHeads => "All Heads Grid".into(),
            Self::ApplyScene(s) => s.label().to_owned(),
            Self::StartShowcaseTour => "18s Observatory Tour".into(),
            Self::StartThemeCycle => "OKLab Theme Cycle".into(),
            Self::StopChoreography => "Stop Tour / Cycle".into(),
            Self::Freeze => "Display Frozen".into(),
            Self::Resume => "Display Resumed".into(),
            Self::SnapshotSvg => "SVG Snapshot".into(),
            Self::CopyTranscript => "Copy (OSC-52)".into(),
            Self::AddBookmark => "Transcript Bookmark".into(),
            Self::ClearViewport => "Stage Cleared".into(),
            Self::ToggleVisualDrawer => "Visual Drawer".into(),
            Self::ToggleVoiceCheatsheet => "Voice Commands".into(),
            Self::VoiceOff => "Voice Pilot OFF".into(),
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
    pub enabled: bool,
    pub held_in_train: bool,
    last_segment_id: Option<u64>,
    consumed_words: usize,
    segment_last_word_ms: Option<u64>,
    pending_prefix: Option<PendingPrefix>,
    last_fired_ms: BTreeMap<String, u64>,
    pub recent: VecDeque<VoiceCommandEvent>,
}

impl VoiceRouter {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ..Self::default()
        }
    }

    pub fn toggle(&mut self) -> bool {
        self.enabled = !self.enabled;
        self.pending_prefix = None;
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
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
        if !self.enabled || self.held_in_train {
            return Vec::new();
        }
        self.sync_segment(segment_id, now_ms);
        let words = tokenize_voice(text);
        self.scan_words(segment_id, &words, now_ms, false)
    }

    /// Consume a finalized segment boundary, flushing any trailing held 1-word command.
    pub fn on_endpoint(
        &mut self,
        segment_id: u64,
        text: &str,
        now_ms: u64,
    ) -> Vec<VoiceCommandEvent> {
        if !self.enabled || self.held_in_train {
            self.pending_prefix = None;
            return Vec::new();
        }
        self.sync_segment(segment_id, now_ms);
        let words = tokenize_voice(text);
        let events = self.scan_words(segment_id, &words, now_ms, true);
        self.pending_prefix = None;
        events
    }

    /// Periodic tick (`~100 ms`) to settle any 1-word fallback waiting on a multi-word prefix.
    pub fn on_tick(&mut self, now_ms: u64) -> Option<VoiceCommandEvent> {
        if !self.enabled || self.held_in_train {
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
        let action = match_single_word(&pending.word)?;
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

    fn scan_words(
        &mut self,
        segment_id: u64,
        words: &[String],
        now_ms: u64,
        is_final: bool,
    ) -> Vec<VoiceCommandEvent> {
        if words.len() < self.consumed_words {
            // Rare decoder revision shortened the partial; clamp safely without re-firing old words.
            self.consumed_words = words.len();
            self.pending_prefix = None;
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut idx = self.consumed_words;

        while idx < words.len() {
            // 1. Try 2-word commands first ("slow mo", "ice fire", "layer twelve", "head three", "voice off").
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
            // 2. If this word is at the very tail of a live partial and could start a 2-word
            // command, hold briefly (`220 ms` or next word) so "layer twelve" never misfires.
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

            // 3. Match unambiguous single-word command immediately!
            if let Some(action) = match_single_word(w) {
                self.pending_prefix = None;
                let spoken = w.clone();
                idx += 1;
                self.consumed_words = idx;
                if let Some(ev) = self.emit(spoken, action, now_ms) {
                    out.push(ev);
                }
                continue;
            }

            // Unrecognized filler word: advance cursor past it once a subsequent word arrives or at endpoint.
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

fn tokenize_voice(text: &str) -> Vec<String> {
    let mut cleaned = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_ascii_alphanumeric() {
            cleaned.push(c.to_ascii_lowercase());
        } else {
            cleaned.push(' ');
        }
    }
    cleaned.split_whitespace().map(str::to_owned).collect()
}

fn parse_spoken_number(w: &str) -> Option<usize> {
    if let Ok(n) = w.parse::<usize>() {
        return Some(n);
    }
    match w {
        "one" | "won" => Some(1),
        "two" | "to" | "too" => Some(2),
        "three" | "tree" => Some(3),
        "four" | "for" | "fore" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" | "ate" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        "thirteen" => Some(13),
        "fourteen" => Some(14),
        "fifteen" => Some(15),
        "sixteen" => Some(16),
        _ => None,
    }
}

fn is_two_word_prefix(w: &str) -> bool {
    matches!(
        w,
        "x" | "ex"
            | "slow"
            | "ice"
            | "high"
            | "voice"
            | "layer"
            | "head"
            | "next"
            | "all"
            | "deep"
            | "stop"
            | "go"
    )
}

fn match_two_words(a: &str, b: &str) -> Option<VoiceAction> {
    match (a, b) {
        ("x" | "ex", "ray" | "rays") => Some(VoiceAction::SetView(ViewMode::XRay)),
        ("slow", "mo" | "motion" | "mode") => Some(VoiceAction::TriggerSlowMo),
        ("ice", "fire") => Some(VoiceAction::SetColormap(ColormapKind::IceFire)),
        ("high", "contrast") => Some(VoiceAction::SetTheme(ThemeKind::HighContrast)),
        ("voice", "off" | "stop" | "disable" | "sleep") => Some(VoiceAction::VoiceOff),
        ("next", "theme") => Some(VoiceAction::NextTheme),
        ("next", "colormap" | "color" | "palette") => Some(VoiceAction::NextColormap),
        ("next", "view" | "tab" | "panel") => Some(VoiceAction::NextView),
        ("next", "metric") => Some(VoiceAction::NextEncoderMetric),
        ("all", "heads") => Some(VoiceAction::AllAttnHeads),
        ("deep", "sea") => Some(VoiceAction::ApplyScene(VoiceScene::Arctic)),
        ("layer", "up" | "deeper") => Some(VoiceAction::StepAttnLayer(1)),
        ("layer", "down" | "shallower") => Some(VoiceAction::StepAttnLayer(-1)),
        ("layer", n) => parse_spoken_number(n)
            .filter(|&v| (1..=32).contains(&v))
            .map(|v| VoiceAction::SetAttnLayer(v - 1)),
        ("head", n) => parse_spoken_number(n)
            .filter(|&v| (1..=16).contains(&v))
            .map(|v| VoiceAction::ZoomAttnHead(v - 1)),
        ("stop", "tour" | "demo" | "cycle" | "disco") => Some(VoiceAction::StopChoreography),
        ("go", "back") => Some(VoiceAction::PrevView),
        _ => None,
    }
}

fn match_single_word(w: &str) -> Option<VoiceAction> {
    match w {
        // Views (F1–F7)
        "cockpit" | "home" | "dashboard" => Some(VoiceAction::SetView(ViewMode::Cockpit)),
        "xray" | "neural" | "spine" => Some(VoiceAction::SetView(ViewMode::XRay)),
        "lens" | "attention" | "rope" => Some(VoiceAction::SetView(ViewMode::Lens)),
        "beam" | "canopy" | "decode" => Some(VoiceAction::SetView(ViewMode::Beam)),
        "resources" | "stats" | "telemetry" => Some(VoiceAction::SetView(ViewMode::Resources)),
        "night" | "ambient" | "zen" => Some(VoiceAction::SetView(ViewMode::Night)),
        "train" | "practice" => Some(VoiceAction::SetView(ViewMode::Train)),
        "next" => Some(VoiceAction::NextView),
        "back" | "previous" => Some(VoiceAction::PrevView),

        // Visual Tiers (V0–V5)
        "stealth" => Some(VoiceAction::SetTier(VisualTier::V0Stealth)),
        "crisp" => Some(VoiceAction::SetTier(VisualTier::V1Crisp)),
        "studio" => Some(VoiceAction::SetTier(VisualTier::V2Studio)),
        "cinema" | "maximum" | "overdrive" => Some(VoiceAction::SetTier(VisualTier::V5Cinema)),
        "enhance" | "boost" | "more" => Some(VoiceAction::StepTierUp),
        "minimal" | "less" => Some(VoiceAction::StepTierDown),

        // OKLab Themes
        "obsidian" => Some(VoiceAction::SetTheme(ThemeKind::Obsidian)),
        "ember" | "amber" => Some(VoiceAction::SetTheme(ThemeKind::Ember)),
        "phosphor" | "phosphorus" | "retro" | "matrix" => {
            Some(VoiceAction::SetTheme(ThemeKind::Phosphor))
        }
        "paper" | "light" | "daylight" => Some(VoiceAction::SetTheme(ThemeKind::Paper)),
        "contrast" => Some(VoiceAction::SetTheme(ThemeKind::HighContrast)),
        "theme" => Some(VoiceAction::NextTheme),

        // Spectrogram Colormaps
        "inferno" => Some(VoiceAction::SetColormap(ColormapKind::Inferno)),
        "viridis" | "viridian" => Some(VoiceAction::SetColormap(ColormapKind::Viridis)),
        "plasma" => Some(VoiceAction::SetColormap(ColormapKind::Plasma)),
        "ocean" => Some(VoiceAction::SetColormap(ColormapKind::Ocean)),
        "icefire" => Some(VoiceAction::SetColormap(ColormapKind::IceFire)),
        "colormap" | "palette" => Some(VoiceAction::NextColormap),

        // Signal & Waveform Geometry
        "sweep" => Some(VoiceAction::SetWaterfall(WaterfallMode::Sweep)),
        "scroll" => Some(VoiceAction::SetWaterfall(WaterfallMode::Scroll)),
        "braille" => Some(VoiceAction::SetWaveGlyph(WaveGlyph::Braille)),
        "blocks" | "bars" => Some(VoiceAction::SetWaveGlyph(WaveGlyph::Blocks)),
        "spectrum" => Some(VoiceAction::ToggleSpectrum),

        // Live Neural Inspection Controls
        "slowmo" | "replay" => Some(VoiceAction::TriggerSlowMo),
        "update" => Some(VoiceAction::SetEncoderMetric(EncoderMetric::Update)),
        "novelty" => Some(VoiceAction::SetEncoderMetric(EncoderMetric::Novelty)),
        "energy" => Some(VoiceAction::SetEncoderMetric(EncoderMetric::Energy)),
        "metric" => Some(VoiceAction::NextEncoderMetric),
        "deeper" => Some(VoiceAction::StepAttnLayer(1)),
        "shallower" => Some(VoiceAction::StepAttnLayer(-1)),
        "grid" => Some(VoiceAction::AllAttnHeads),

        // 1-Word Preset Scenes & Live Choreography
        "cyber" | "hacker" | "cyberpunk" => Some(VoiceAction::ApplyScene(VoiceScene::Cyber)),
        "volcano" | "heat" => Some(VoiceAction::ApplyScene(VoiceScene::Volcano)),
        "arctic" => Some(VoiceAction::ApplyScene(VoiceScene::Arctic)),
        "focus" => Some(VoiceAction::ApplyScene(VoiceScene::Focus)),
        "tour" | "showcase" | "demo" => Some(VoiceAction::StartShowcaseTour),
        "cycle" | "disco" | "rainbow" => Some(VoiceAction::StartThemeCycle),
        "stop" | "cancel" => Some(VoiceAction::StopChoreography),

        // Stagecraft & Utility
        "freeze" | "hold" => Some(VoiceAction::Freeze),
        "resume" | "unfreeze" | "live" => Some(VoiceAction::Resume),
        "snapshot" | "screenshot" | "photo" => Some(VoiceAction::SnapshotSvg),
        "copy" | "clipboard" => Some(VoiceAction::CopyTranscript),
        "bookmark" | "mark" => Some(VoiceAction::AddBookmark),
        "clear" | "reset" => Some(VoiceAction::ClearViewport),
        "drawer" | "settings" => Some(VoiceAction::ToggleVisualDrawer),
        "commands" | "cheatsheet" | "help" => Some(VoiceAction::ToggleVoiceCheatsheet),
        "dictate" | "disengage" => Some(VoiceAction::VoiceOff),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_breath_chained_commands_fire_once_each_on_live_partials() {
        let mut r = VoiceRouter::new(true);
        let e1 = r.on_partial(1, "cinema", 1_000);
        assert_eq!(e1.len(), 1);
        assert_eq!(e1[0].action, VoiceAction::SetTier(VisualTier::V5Cinema));

        // Repeated partial with same text must not re-fire.
        assert!(r.on_partial(1, "cinema", 1_120).is_empty());

        // User chains more commands without pausing!
        let e2 = r.on_partial(1, "cinema ember x ray slow mo", 1_400);
        let actions: Vec<VoiceAction> = e2.into_iter().map(|e| e.action).collect();
        assert_eq!(
            actions,
            vec![
                VoiceAction::SetTheme(ThemeKind::Ember),
                VoiceAction::SetView(ViewMode::XRay),
                VoiceAction::TriggerSlowMo,
            ]
        );
    }

    #[test]
    fn spoken_layer_head_and_prefix_hold_work_cleanly() {
        let mut r = VoiceRouter::new(true);
        // "layer" alone waits for the number instead of dropping.
        assert!(r.on_partial(2, "attention layer", 2_000).len() == 1);
        assert!(r.has_pending_prefix());

        let e = r.on_partial(2, "attention layer twelve head three", 2_180);
        let actions: Vec<VoiceAction> = e.into_iter().map(|ev| ev.action).collect();
        assert_eq!(
            actions,
            vec![VoiceAction::SetAttnLayer(11), VoiceAction::ZoomAttnHead(2)]
        );

        // "next" at tail waits 220 ms then fires NextView via on_tick.
        assert!(r.on_partial(3, "next", 3_000).is_empty());
        assert!(r.on_tick(3_150).is_none());
        let settled = r.on_tick(3_250).expect("prefix should settle");
        assert_eq!(settled.action, VoiceAction::NextView);
    }

    #[test]
    fn held_in_train_mode_suppresses_all_voice_commands() {
        let mut r = VoiceRouter::new(true);
        r.held_in_train = true;
        assert!(r.on_partial(1, "cinema xray snapshot", 1_000).is_empty());
        assert!(r.on_endpoint(1, "cinema xray snapshot", 1_500).is_empty());
    }
}
