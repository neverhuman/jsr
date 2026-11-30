//! Voice Pilot lexicon: wake-word detection, 2-word & 1-word matching, and bounded 1-edit fuzzy fallback.
#![forbid(unsafe_code)]

use super::super::render::EncoderMetric;
use super::super::theme::{ColormapKind, ThemeKind};
use super::super::tiers::{ViewMode, VisualTier, WaterfallMode, WaveGlyph};
use super::{VoiceAction, VoiceMode, VoiceScene};
use ultra_personal::RateBucket;

pub(super) fn match_wake_prefix(words: &[String], idx: usize) -> Option<usize> {
    let w = words[idx].as_str();
    if matches!(
        w,
        "isosyll" | "isosil" | "isosceles" | "pilot" | "command" | "wake"
    ) {
        return Some(idx + 1);
    }
    if idx + 1 < words.len()
        && w == "iso"
        && matches!(words[idx + 1].as_str(), "sill" | "syl" | "cell" | "seal")
    {
        return Some(idx + 2);
    }
    None
}

/// Match command right after a wake word. Returns `Some((action, word_span))`; `span == 0` means hold.
pub(super) fn match_command_at(
    words: &[String],
    pos: usize,
    in_train: bool,
    is_final: bool,
) -> Option<(VoiceAction, usize)> {
    let w = words[pos].as_str();
    if matches!(w, "pilot" | "engage" | "drive") {
        return Some((VoiceAction::SetVoiceMode(VoiceMode::Pilot), 1));
    }
    if in_train {
        if pos + 1 < words.len() {
            match (w, words[pos + 1].as_str()) {
                ("rate", "normal") => {
                    return Some((VoiceAction::TrainSetRate(RateBucket::Normal), 2))
                }
                ("rate", "fast") => return Some((VoiceAction::TrainSetRate(RateBucket::Fast), 2)),
                ("rate", "turbo") => {
                    return Some((VoiceAction::TrainSetRate(RateBucket::Turbo), 2))
                }
                ("rate", "all") => return Some((VoiceAction::TrainSetRate(RateBucket::All), 2)),
                ("hangover", "faster" | "shorter" | "down") => {
                    return Some((VoiceAction::TrainAdjustHangover(-50), 2));
                }
                ("hangover", "slower" | "longer" | "up") => {
                    return Some((VoiceAction::TrainAdjustHangover(50), 2));
                }
                ("mic", "info" | "profile" | "status") => {
                    return Some((VoiceAction::TrainToggleMicInfo, 2));
                }
                _ => {}
            }
        } else if !is_final && matches!(w, "rate" | "hangover" | "mic") {
            return Some((VoiceAction::NextView, 0));
        }
        match w {
            "undo" => return Some((VoiceAction::TrainUndo, 1)),
            "keep" | "save" => return Some((VoiceAction::TrainKeep, 1)),
            "redo" | "retry" => return Some((VoiceAction::TrainRedo, 1)),
            "skip" => return Some((VoiceAction::TrainSkip, 1)),
            _ => {}
        }
    }
    if pos + 1 < words.len() {
        if let Some(action) = match_two_words(w, &words[pos + 1]) {
            return Some((action, 2));
        }
    }
    if !is_final && pos + 1 == words.len() && is_two_word_prefix(w) {
        return Some((VoiceAction::NextView, 0));
    }
    match_single_word_or_fuzzy(w).map(|action| (action, 1))
}

/// Resolve a normalized 1- or 2-word built-in phrase (used by `voice_macros.toml`).
pub(crate) fn resolve_builtin_phrase(phrase: &str) -> Option<VoiceAction> {
    let words = tokenize_voice(phrase);
    match words.as_slice() {
        [a] => match_single_word_or_fuzzy(a),
        [a, b] => match_two_words(a, b),
        _ => None,
    }
}

pub(super) fn tokenize_voice(text: &str) -> Vec<String> {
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

pub(super) fn is_two_word_prefix(w: &str) -> bool {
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
            | "top"
            | "bottom"
            | "scroll"
            | "wake"
            | "auto"
            | "reload"
    )
}

pub(super) fn match_two_words(a: &str, b: &str) -> Option<VoiceAction> {
    match (a, b) {
        ("x" | "ex", "ray" | "rays") => Some(VoiceAction::SetView(ViewMode::XRay)),
        ("slow", "mo" | "motion" | "mode") => Some(VoiceAction::TriggerSlowMo),
        ("ice", "fire") => Some(VoiceAction::SetColormap(ColormapKind::IceFire)),
        ("high", "contrast") => Some(VoiceAction::SetTheme(ThemeKind::HighContrast)),
        ("voice", "off" | "stop" | "disable") => Some(VoiceAction::SetVoiceMode(VoiceMode::Off)),
        ("voice", "wake" | "sleep" | "dictate") => Some(VoiceAction::SetVoiceMode(VoiceMode::Wake)),
        ("wake", "pilot" | "up") => Some(VoiceAction::SetVoiceMode(VoiceMode::Pilot)),
        ("auto", "mode" | "governor") => Some(VoiceAction::ToggleGovernor),
        ("next", "theme") => Some(VoiceAction::NextTheme),
        ("next", "colormap" | "color" | "palette" | "map") => Some(VoiceAction::NextColormap),
        ("next", "view" | "tab" | "panel") => Some(VoiceAction::NextView),
        ("next", "metric") => Some(VoiceAction::NextEncoderMetric),
        ("next", "head") => Some(VoiceAction::NextAttnHead),
        ("next", "act" | "beat" | "step") => Some(VoiceAction::NextTourAct),
        ("all", "heads") => Some(VoiceAction::AllAttnHeads),
        ("deep", "sea") => Some(VoiceAction::ApplyScene(VoiceScene::Arctic)),
        ("top", "layer") => Some(VoiceAction::TopAttnLayer),
        ("bottom", "layer") => Some(VoiceAction::BottomAttnLayer),
        ("scroll", "down" | "older") => Some(VoiceAction::ScrollOlder),
        ("scroll", "up" | "newer") => Some(VoiceAction::ScrollNewer),
        ("layer", "up" | "deeper") => Some(VoiceAction::StepAttnLayer(1)),
        ("layer", "down" | "shallower") => Some(VoiceAction::StepAttnLayer(-1)),
        ("layer", n) => parse_spoken_number(n)
            .filter(|&v| (1..=32).contains(&v))
            .map(|v| VoiceAction::SetAttnLayer(v - 1)),
        ("head", n) => parse_spoken_number(n)
            .filter(|&v| (1..=16).contains(&v))
            .map(|v| VoiceAction::ZoomAttnHead(v - 1)),
        ("stop", "tour" | "demo" | "cycle" | "disco") => Some(VoiceAction::StopChoreography),
        ("go", "back") => Some(VoiceAction::Undo),
        ("reload", "macros" | "paths") => Some(VoiceAction::ReloadMacros),
        _ => None,
    }
}

fn match_single_word(w: &str) -> Option<VoiceAction> {
    match w {
        // Views & History (F1–F7)
        "cockpit" | "home" | "dashboard" => Some(VoiceAction::SetView(ViewMode::Cockpit)),
        "xray" | "neural" | "spine" => Some(VoiceAction::SetView(ViewMode::XRay)),
        "lens" | "attention" | "rope" => Some(VoiceAction::SetView(ViewMode::Lens)),
        "beam" | "beams" | "canopy" | "decode" => Some(VoiceAction::SetView(ViewMode::Beam)),
        "resources" | "stats" | "telemetry" => Some(VoiceAction::SetView(ViewMode::Resources)),
        "night" | "ambient" | "zen" => Some(VoiceAction::SetView(ViewMode::Night)),
        "train" | "practice" => Some(VoiceAction::SetView(ViewMode::Train)),
        "next" => Some(VoiceAction::NextView),
        "previous" => Some(VoiceAction::PrevView),
        "undo" | "back" => Some(VoiceAction::Undo),

        // Visual Tiers (V0–V5) & Governor
        "stealth" => Some(VoiceAction::SetTier(VisualTier::V0Stealth)),
        "crisp" => Some(VoiceAction::SetTier(VisualTier::V1Crisp)),
        "studio" => Some(VoiceAction::SetTier(VisualTier::V2Studio)),
        "cinema" | "maximum" | "cinematic" => Some(VoiceAction::SetTier(VisualTier::V5Cinema)),
        "enhance" | "boost" | "upgrade" => Some(VoiceAction::StepTierUp),
        "minimal" | "downgrade" => Some(VoiceAction::StepTierDown),
        "governor" => Some(VoiceAction::ToggleGovernor),

        // OKLab Themes
        "obsidian" => Some(VoiceAction::SetTheme(ThemeKind::Obsidian)),
        "ember" | "amber" => Some(VoiceAction::SetTheme(ThemeKind::Ember)),
        "phosphor" | "phosphorus" | "retro" => Some(VoiceAction::SetTheme(ThemeKind::Phosphor)),
        "paper" | "light" => Some(VoiceAction::SetTheme(ThemeKind::Paper)),
        "contrast" => Some(VoiceAction::SetTheme(ThemeKind::HighContrast)),
        "theme" => Some(VoiceAction::NextTheme),

        // Spectrogram Colormaps
        "inferno" => Some(VoiceAction::SetColormap(ColormapKind::Inferno)),
        "viridis" | "viridian" => Some(VoiceAction::SetColormap(ColormapKind::Viridis)),
        "plasma" => Some(VoiceAction::SetColormap(ColormapKind::Plasma)),
        "ocean" => Some(VoiceAction::SetColormap(ColormapKind::Ocean)),
        "icefire" => Some(VoiceAction::SetColormap(ColormapKind::IceFire)),
        "colormap" | "palette" => Some(VoiceAction::NextColormap),
        "heatmap" | "confidence" => Some(VoiceAction::CycleHeatMap),

        // Signal & Waveform Geometry
        "sweep" | "radar" => Some(VoiceAction::SetWaterfall(WaterfallMode::Sweep)),
        "scroll" | "waterfall" => Some(VoiceAction::SetWaterfall(WaterfallMode::Scroll)),
        "braille" | "brail" => Some(VoiceAction::SetWaveGlyph(WaveGlyph::Braille)),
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
        "zoom" => Some(VoiceAction::ToggleZoomHead),
        "grid" => Some(VoiceAction::AllAttnHeads),

        // 1-Word Preset Scenes & Live Choreography
        "cyber" | "hacker" | "cyberpunk" => Some(VoiceAction::ApplyScene(VoiceScene::Cyber)),
        "matrix" => Some(VoiceAction::ApplyScene(VoiceScene::Matrix)),
        "overdrive" => Some(VoiceAction::ApplyScene(VoiceScene::Overdrive)),
        "volcano" | "thermal" => Some(VoiceAction::ApplyScene(VoiceScene::Volcano)),
        "arctic" => Some(VoiceAction::ApplyScene(VoiceScene::Arctic)),
        "daylight" => Some(VoiceAction::ApplyScene(VoiceScene::Daylight)),
        "focus" => Some(VoiceAction::ApplyScene(VoiceScene::Focus)),
        "tour" | "showcase" | "demo" | "autopilot" => Some(VoiceAction::StartShowcaseTour),
        "cycle" | "disco" | "rainbow" => Some(VoiceAction::StartThemeCycle),
        "stop" | "cancel" => Some(VoiceAction::StopChoreography),
        "spotlight" | "spotlite" | "teleprompter" => Some(VoiceAction::ToggleSpotlight),

        // Stagecraft, Scroll & Mode Switching
        "freeze" | "hold" => Some(VoiceAction::Freeze),
        "resume" | "unfreeze" | "live" => Some(VoiceAction::Resume),
        "older" => Some(VoiceAction::ScrollOlder),
        "newer" => Some(VoiceAction::ScrollNewer),
        "top" | "latest" | "follow" => Some(VoiceAction::ScrollTop),
        "snapshot" | "screenshot" | "photo" => Some(VoiceAction::SnapshotSvg),
        "copy" | "clipboard" => Some(VoiceAction::CopyTranscript),
        "bookmark" | "mark" => Some(VoiceAction::AddBookmark),
        "clear" | "reset" => Some(VoiceAction::ClearViewport),
        "drawer" | "settings" => Some(VoiceAction::ToggleVisualDrawer),
        "commands" | "cheatsheet" | "help" => Some(VoiceAction::ToggleVoiceCheatsheet),
        "close" | "dismiss" => Some(VoiceAction::DismissOverlay),
        "dictate" | "dictation" => Some(VoiceAction::SetVoiceMode(VoiceMode::Wake)),
        "disengage" => Some(VoiceAction::SetVoiceMode(VoiceMode::Off)),
        _ => None,
    }
}

/// Bounded 1-edit Damerau-Levenshtein fallback strictly for distinctive >=6-char stems.
pub(super) fn match_single_word_or_fuzzy(w: &str) -> Option<VoiceAction> {
    if let Some(exact) = match_single_word(w) {
        return Some(exact);
    }
    if w.len() < 6 {
        return None;
    }
    const FUZZY_STEMS: &[(&str, VoiceAction)] = &[
        ("cockpit", VoiceAction::SetView(ViewMode::Cockpit)),
        ("attention", VoiceAction::SetView(ViewMode::Lens)),
        ("resources", VoiceAction::SetView(ViewMode::Resources)),
        ("telemetry", VoiceAction::SetView(ViewMode::Resources)),
        ("stealth", VoiceAction::SetTier(VisualTier::V0Stealth)),
        ("cinema", VoiceAction::SetTier(VisualTier::V5Cinema)),
        ("governor", VoiceAction::ToggleGovernor),
        ("obsidian", VoiceAction::SetTheme(ThemeKind::Obsidian)),
        ("phosphor", VoiceAction::SetTheme(ThemeKind::Phosphor)),
        ("contrast", VoiceAction::SetTheme(ThemeKind::HighContrast)),
        ("inferno", VoiceAction::SetColormap(ColormapKind::Inferno)),
        ("viridis", VoiceAction::SetColormap(ColormapKind::Viridis)),
        ("plasma", VoiceAction::SetColormap(ColormapKind::Plasma)),
        ("icefire", VoiceAction::SetColormap(ColormapKind::IceFire)),
        ("heatmap", VoiceAction::CycleHeatMap),
        ("confidence", VoiceAction::CycleHeatMap),
        ("braille", VoiceAction::SetWaveGlyph(WaveGlyph::Braille)),
        ("spectrum", VoiceAction::ToggleSpectrum),
        ("matrix", VoiceAction::ApplyScene(VoiceScene::Matrix)),
        ("overdrive", VoiceAction::ApplyScene(VoiceScene::Overdrive)),
        ("volcano", VoiceAction::ApplyScene(VoiceScene::Volcano)),
        ("arctic", VoiceAction::ApplyScene(VoiceScene::Arctic)),
        ("daylight", VoiceAction::ApplyScene(VoiceScene::Daylight)),
        ("showcase", VoiceAction::StartShowcaseTour),
        ("spotlight", VoiceAction::ToggleSpotlight),
        ("snapshot", VoiceAction::SnapshotSvg),
        ("bookmark", VoiceAction::AddBookmark),
        ("commands", VoiceAction::ToggleVoiceCheatsheet),
        ("dictate", VoiceAction::SetVoiceMode(VoiceMode::Wake)),
    ];
    for &(stem, action) in FUZZY_STEMS {
        if within_one_edit(w.as_bytes(), stem.as_bytes()) {
            return Some(action);
        }
    }
    None
}

fn within_one_edit(a: &[u8], b: &[u8]) -> bool {
    let diff = a.len().abs_diff(b.len());
    if diff > 1 {
        return false;
    }
    if a.len() == b.len() {
        let mut mismatches = Vec::with_capacity(2);
        for i in 0..a.len() {
            if a[i] != b[i] {
                mismatches.push(i);
                if mismatches.len() > 2 {
                    return false;
                }
            }
        }
        return match mismatches.as_slice() {
            [_] => true,
            [i, j] if *j == *i + 1 => a[*i] == b[*j] && a[*j] == b[*i],
            _ => false,
        };
    }
    let (short, long) = if a.len() < b.len() { (a, b) } else { (b, a) };
    let (mut i, mut j, mut skipped) = (0, 0, false);
    while i < short.len() && j < long.len() {
        if short[i] == long[j] {
            i += 1;
            j += 1;
        } else if !skipped {
            skipped = true;
            j += 1;
        } else {
            return false;
        }
    }
    true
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
            Self::CycleHeatMap => "Cycle Confidence Heat Map".into(),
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
            Self::TrainSetRate(r) => format!("Train Rate: {}", r.display_badge()),
            Self::TrainAdjustHangover(d) if d < 0 => "Train Hangover Faster".into(),
            Self::TrainAdjustHangover(_) => "Train Hangover Slower".into(),
            Self::TrainToggleMicInfo => "Train: Mic Info Overlay".into(),
            Self::RunPathMacro(i) => format!("Custom Path #{}", i + 1),
            Self::StartCustomTour(i) => format!("Custom Tour #{}", i + 1),
            Self::ReloadMacros => "Reload voice_macros.toml".into(),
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
            | Self::CycleHeatMap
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
            | Self::ToggleSpotlight
            | Self::RunPathMacro(_)
            | Self::StartCustomTour(_) => "SCENES",
            _ => "STAGECRAFT",
        }
    }
}
