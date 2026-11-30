//! Voice Pilot 1-word preset scenes and live Showcase Tour / Theme Cycle choreography.
#![forbid(unsafe_code)]

use super::super::app::App;
use super::super::render::EncoderMetric;
use super::super::theme::{ColormapKind, ThemeKind};
use super::super::tiers::{ViewMode, VisualTier, WaterfallMode, WaveGlyph};
use super::super::voice::VoiceScene;

pub(super) const TOUR_BEAT_MS: u64 = 3_600;
const CYCLE_BEAT_MS: u64 = 1_500;

/// Live hands-free visual choreography driven by `"tour"` or `"cycle"`.
#[derive(Debug, Default, Clone)]
pub enum Choreography {
    #[default]
    None,
    ShowcaseTour {
        started_ms: u64,
        step: usize,
        saved_theme: ThemeKind,
        saved_colormap: ColormapKind,
        saved_tier: VisualTier,
    },
    ThemeCycle {
        last_step_ms: u64,
    },
}

impl Choreography {
    pub fn is_active(&self) -> bool {
        !matches!(self, Self::None)
    }

    pub fn badge(&self) -> Option<String> {
        match self {
            Self::None => None,
            Self::ShowcaseTour { step, .. } => Some(format!("TOUR {}/5", (*step + 1).min(5))),
            Self::ThemeCycle { .. } => Some("CYCLE".into()),
        }
    }
}

pub(super) fn apply_scene(app: &mut App, scene: VoiceScene) {
    app.spotlight = false;
    match scene {
        VoiceScene::Cyber => {
            app.governor.set_requested(VisualTier::V5Cinema);
            app.theme = ThemeKind::Phosphor;
            app.colormap = ColormapKind::Viridis;
            app.encoder_metric = EncoderMetric::Update;
            app.set_view(ViewMode::XRay);
        }
        VoiceScene::Matrix => {
            app.governor.set_requested(VisualTier::V5Cinema);
            app.theme = ThemeKind::Phosphor;
            app.colormap = ColormapKind::Viridis;
            app.waterfall_mode = WaterfallMode::Sweep;
            app.wave_glyph = WaveGlyph::Braille;
            app.set_view(ViewMode::XRay);
        }
        VoiceScene::Overdrive => {
            app.governor.set_requested(VisualTier::V5Cinema);
            app.theme = ThemeKind::Obsidian;
            app.colormap = ColormapKind::Inferno;
            app.waterfall_mode = WaterfallMode::Sweep;
            app.wave_glyph = WaveGlyph::Braille;
            app.set_view(ViewMode::Cockpit);
        }
        VoiceScene::Volcano => {
            app.governor.set_requested(VisualTier::V5Cinema);
            app.theme = ThemeKind::Ember;
            app.colormap = ColormapKind::Inferno;
            app.waterfall_mode = WaterfallMode::Scroll;
            app.set_view(ViewMode::Cockpit);
        }
        VoiceScene::Arctic => {
            app.governor.set_requested(VisualTier::V4Lens);
            app.theme = ThemeKind::Obsidian;
            app.colormap = ColormapKind::Ocean;
            app.attn_zoom_head = None;
            app.set_view(ViewMode::Lens);
        }
        VoiceScene::Daylight => {
            app.governor.set_requested(VisualTier::V2Studio);
            app.theme = ThemeKind::Paper;
            app.colormap = ColormapKind::Viridis;
            app.waterfall_mode = WaterfallMode::Scroll;
            app.set_view(ViewMode::Cockpit);
        }
        VoiceScene::Focus => {
            app.governor.set_requested(VisualTier::V0Stealth);
            app.theme = ThemeKind::Obsidian;
            app.set_view(ViewMode::Cockpit);
        }
    }
}

pub(super) fn apply_tour_step(app: &mut App, step: usize) {
    match step {
        0 => {
            app.governor.set_requested(VisualTier::V5Cinema);
            app.theme = ThemeKind::Obsidian;
            app.colormap = ColormapKind::Inferno;
            app.waterfall_mode = WaterfallMode::Sweep;
            app.set_view(ViewMode::Cockpit);
            app.set_toast("✦ Tour 1/5 · V5 Cinema Cockpit (Obsidian + Inferno)");
        }
        1 => {
            app.theme = ThemeKind::Phosphor;
            app.colormap = ColormapKind::Plasma;
            app.set_view(ViewMode::XRay);
            app.trigger_slowmo();
            app.set_toast("✦ Tour 2/5 · Conformer Neural X-Ray + 3s Slow-Mo");
        }
        2 => {
            app.theme = ThemeKind::Obsidian;
            app.colormap = ColormapKind::Ocean;
            app.attn_zoom_head = None;
            app.set_view(ViewMode::Lens);
            app.set_toast("✦ Tour 3/5 · 6-Head RoPE Attention Lens Grid");
        }
        3 => {
            app.attn_zoom_head = Some(0);
            app.colormap = ColormapKind::IceFire;
            app.set_view(ViewMode::Lens);
            app.set_toast("✦ Tour 4/5 · RoPE Head 1 Zoom (IceFire)");
        }
        4 => {
            app.theme = ThemeKind::Ember;
            app.set_view(ViewMode::Beam);
            app.set_toast("✦ Tour 5/5 · Beam Canopy & Commit Surgery (Ember)");
        }
        _ => {}
    }
}

pub(super) fn finish_tour(
    app: &mut App,
    saved_theme: ThemeKind,
    saved_colormap: ColormapKind,
    saved_tier: VisualTier,
) {
    app.voice_choreo = Choreography::None;
    app.theme = saved_theme;
    app.colormap = saved_colormap;
    app.governor.set_requested(saved_tier);
    app.attn_zoom_head = None;
    app.set_view(ViewMode::Cockpit);
    app.set_toast("✦ Showcase Tour complete — voice ready!");
}

/// Advance active `ShowcaseTour` or `ThemeCycle` choreography. Returns `true` if UI changed.
pub(crate) fn tick_choreography(app: &mut App, now_ms: u64) -> bool {
    match app.voice_choreo.clone() {
        Choreography::None => false,
        Choreography::ShowcaseTour {
            started_ms,
            step,
            saved_theme,
            saved_colormap,
            saved_tier,
        } => {
            let target_step = (now_ms.saturating_sub(started_ms) / TOUR_BEAT_MS) as usize;
            if target_step <= step {
                return false;
            }
            if target_step >= 5 {
                finish_tour(app, saved_theme, saved_colormap, saved_tier);
                return true;
            }
            app.voice_choreo = Choreography::ShowcaseTour {
                started_ms,
                step: target_step,
                saved_theme,
                saved_colormap,
                saved_tier,
            };
            apply_tour_step(app, target_step);
            true
        }
        Choreography::ThemeCycle { last_step_ms } => {
            if now_ms.saturating_sub(last_step_ms) < CYCLE_BEAT_MS {
                return false;
            }
            app.theme = app.theme.next();
            app.voice_choreo = Choreography::ThemeCycle {
                last_step_ms: now_ms,
            };
            true
        }
    }
}
