//! Voice Pilot action executor, 1-word preset scenes, and live Showcase Tour choreography.
#![forbid(unsafe_code)]

use super::app::App;
use super::render::EncoderMetric;
use super::sanitize::osc52_sequence;
use super::scheduler::Scheduler;
use super::terminal::TerminalGuard;
use super::theme::{ColormapKind, ThemeKind};
use super::tiers::{ViewMode, VisualTier, WaterfallMode};
use super::voice::{VoiceAction, VoiceCommandEvent, VoiceScene};
use crate::monitor::{HistoryLoader, HistoryRequest};

const TOUR_BEAT_MS: u64 = 3_600;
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

    pub fn badge(&self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::ShowcaseTour { .. } => Some("TOUR"),
            Self::ThemeCycle { .. } => Some("CYCLE"),
        }
    }
}

/// Apply one fired `VoiceCommandEvent` to `App`, `Scheduler`, and terminal utilities.
pub(super) fn execute_voice_event(
    event: &VoiceCommandEvent,
    app: &mut App,
    schedule: &mut Scheduler,
    history: &HistoryLoader,
    terminal: &mut TerminalGuard,
) {
    // Any explicit manual command (other than starting a tour/cycle) cleanly stops choreography.
    if !matches!(
        event.action,
        VoiceAction::StartShowcaseTour | VoiceAction::StartThemeCycle
    ) {
        app.voice_choreo = Choreography::None;
    }

    match event.action {
        VoiceAction::SetView(view) => {
            apply_view_with_auto_tier(app, view, history);
        }
        VoiceAction::NextView => {
            let next = app.view.next();
            apply_view_with_auto_tier(app, next, history);
        }
        VoiceAction::PrevView => {
            let prev = app.view.prev();
            apply_view_with_auto_tier(app, prev, history);
        }
        VoiceAction::SetTier(tier) => app.set_tier(tier),
        VoiceAction::StepTierUp => app.set_tier(app.governor.requested.step_up()),
        VoiceAction::StepTierDown => app.set_tier(app.governor.requested.step_down()),
        VoiceAction::SetTheme(theme) => {
            app.theme = theme;
        }
        VoiceAction::NextTheme => {
            app.theme = app.theme.next();
        }
        VoiceAction::SetColormap(cm) => {
            app.colormap = cm;
        }
        VoiceAction::NextColormap => {
            app.colormap = app.colormap.next();
        }
        VoiceAction::SetWaterfall(mode) => {
            app.waterfall_mode = mode;
        }
        VoiceAction::SetWaveGlyph(glyph) => {
            app.wave_glyph = glyph;
        }
        VoiceAction::ToggleSpectrum => {
            app.spectrum = !app.spectrum;
        }
        VoiceAction::TriggerSlowMo => {
            ensure_min_tier(app, VisualTier::V3XRay);
            app.set_view(ViewMode::XRay);
            app.trigger_slowmo();
        }
        VoiceAction::SetEncoderMetric(metric) => {
            ensure_min_tier(app, VisualTier::V3XRay);
            app.encoder_metric = metric;
            app.set_view(ViewMode::XRay);
        }
        VoiceAction::NextEncoderMetric => {
            ensure_min_tier(app, VisualTier::V3XRay);
            app.encoder_metric = app.encoder_metric.next();
            app.set_view(ViewMode::XRay);
        }
        VoiceAction::SetAttnLayer(idx) => {
            ensure_min_tier(app, VisualTier::V4Lens);
            let max_l = app.arch.n_blocks.saturating_sub(1);
            app.attn_layer = idx.min(max_l);
            app.attn_history.clear();
            app.set_view(ViewMode::Lens);
        }
        VoiceAction::StepAttnLayer(delta) => {
            ensure_min_tier(app, VisualTier::V4Lens);
            let max_l = app.arch.n_blocks.saturating_sub(1);
            if delta > 0 {
                app.attn_layer = (app.attn_layer + 1).min(max_l);
            } else {
                app.attn_layer = app.attn_layer.saturating_sub(1);
            }
            app.attn_history.clear();
            app.set_view(ViewMode::Lens);
        }
        VoiceAction::ZoomAttnHead(head) => {
            ensure_min_tier(app, VisualTier::V4Lens);
            let heads = app.arch.heads.max(1);
            app.attn_zoom_head = Some(head % heads);
            app.set_view(ViewMode::Lens);
        }
        VoiceAction::AllAttnHeads => {
            ensure_min_tier(app, VisualTier::V4Lens);
            app.attn_zoom_head = None;
            app.set_view(ViewMode::Lens);
        }
        VoiceAction::ApplyScene(scene) => apply_scene(app, scene),
        VoiceAction::StartShowcaseTour => {
            app.voice_choreo = Choreography::ShowcaseTour {
                started_ms: app.now_ms,
                step: 0,
                saved_theme: app.theme,
                saved_colormap: app.colormap,
                saved_tier: app.governor.requested,
            };
            apply_tour_step(app, 0);
        }
        VoiceAction::StartThemeCycle => {
            app.voice_choreo = Choreography::ThemeCycle {
                last_step_ms: app.now_ms,
            };
            app.theme = app.theme.next();
        }
        VoiceAction::StopChoreography => {
            app.voice_choreo = Choreography::None;
        }
        VoiceAction::Freeze => {
            app.frozen = true;
            schedule.set_frozen(true);
        }
        VoiceAction::Resume => {
            app.frozen = false;
            schedule.set_frozen(false);
        }
        VoiceAction::SnapshotSvg => {
            let buf = terminal.terminal_mut().current_buffer_mut().clone();
            match super::export::save_svg_snapshot(&buf) {
                Ok(path) => {
                    app.snapshot_flash_until_ms = Some(app.now_ms.saturating_add(260));
                    app.set_toast(format!("🎙 Snapshot SVG → {}", path.display()));
                    return;
                }
                Err(e) => {
                    app.set_toast(format!("🎙 Snapshot failed: {e}"));
                    return;
                }
            }
        }
        VoiceAction::CopyTranscript => {
            let text = app.latest_transcript_text();
            if text.is_empty() {
                app.set_toast("🎙 Nothing to copy yet");
                return;
            }
            let seq = osc52_sequence(&text);
            if terminal.write_osc52(&seq).is_ok() {
                app.set_toast(format!("🎙 Copied {} chars (OSC-52)", text.len()));
            } else {
                app.set_toast("🎙 Clipboard copy failed");
            }
            return;
        }
        VoiceAction::AddBookmark => {
            app.add_bookmark();
        }
        VoiceAction::ClearViewport => {
            app.clear_visible_transcript();
        }
        VoiceAction::ToggleVisualDrawer => {
            app.visual_drawer = !app.visual_drawer;
            if app.visual_drawer {
                app.help = false;
                app.voice_cheatsheet = false;
            }
        }
        VoiceAction::ToggleVoiceCheatsheet => {
            app.voice_cheatsheet = !app.voice_cheatsheet;
            if app.voice_cheatsheet {
                app.help = false;
                app.visual_drawer = false;
            }
        }
        VoiceAction::VoiceOff => {
            app.voice.set_enabled(false);
            app.voice_choreo = Choreography::None;
            app.voice_cheatsheet = false;
        }
    }

    app.set_toast(format!(
        "🎙 \"{}\" → {} ({} ms)",
        event.spoken, event.label, event.latency_ms
    ));
}

fn ensure_min_tier(app: &mut App, min_tier: VisualTier) {
    if app.governor.requested < min_tier {
        app.governor.set_requested(min_tier);
    }
}

fn apply_view_with_auto_tier(app: &mut App, view: ViewMode, history: &HistoryLoader) {
    match view {
        ViewMode::XRay => ensure_min_tier(app, VisualTier::V3XRay),
        ViewMode::Lens => ensure_min_tier(app, VisualTier::V4Lens),
        ViewMode::Beam => ensure_min_tier(app, VisualTier::V2Studio),
        ViewMode::Train => app.ensure_train_session(app.now_ms),
        ViewMode::Resources => {
            let _ = history.requests.try_send(HistoryRequest::List);
        }
        ViewMode::Cockpit | ViewMode::Night => {}
    }
    app.set_view(view);
}

fn apply_scene(app: &mut App, scene: VoiceScene) {
    match scene {
        VoiceScene::Cyber => {
            app.governor.set_requested(VisualTier::V5Cinema);
            app.theme = ThemeKind::Phosphor;
            app.colormap = ColormapKind::Viridis;
            app.encoder_metric = EncoderMetric::Update;
            app.set_view(ViewMode::XRay);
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
        VoiceScene::Focus => {
            app.governor.set_requested(VisualTier::V0Stealth);
            app.set_view(ViewMode::Cockpit);
        }
    }
}

fn apply_tour_step(app: &mut App, step: usize) {
    match step {
        0 => {
            app.governor.set_requested(VisualTier::V5Cinema);
            app.theme = ThemeKind::Obsidian;
            app.colormap = ColormapKind::Inferno;
            app.waterfall_mode = WaterfallMode::Scroll;
            app.set_view(ViewMode::Cockpit);
            app.set_toast("🎙 Tour 1/5 · V5 Cinema Cockpit (Obsidian + Inferno)");
        }
        1 => {
            app.theme = ThemeKind::Phosphor;
            app.colormap = ColormapKind::Plasma;
            app.set_view(ViewMode::XRay);
            app.trigger_slowmo();
            app.set_toast("🎙 Tour 2/5 · Conformer Neural X-Ray + 3s Slow-Mo");
        }
        2 => {
            app.theme = ThemeKind::Obsidian;
            app.colormap = ColormapKind::Ocean;
            app.attn_zoom_head = None;
            app.set_view(ViewMode::Lens);
            app.set_toast("🎙 Tour 3/5 · 6-Head RoPE Attention Lens Grid");
        }
        3 => {
            app.attn_zoom_head = Some(0);
            app.colormap = ColormapKind::IceFire;
            app.set_view(ViewMode::Lens);
            app.set_toast("🎙 Tour 4/5 · RoPE Head 1 Zoom (IceFire)");
        }
        4 => {
            app.theme = ThemeKind::Ember;
            app.set_view(ViewMode::Beam);
            app.set_toast("🎙 Tour 5/5 · Beam Canopy & Commit Surgery (Ember)");
        }
        _ => {}
    }
}

/// Advance active `ShowcaseTour` or `ThemeCycle` choreography. Returns `true` if UI changed.
pub(super) fn tick_choreography(app: &mut App, now_ms: u64) -> bool {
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
                app.voice_choreo = Choreography::None;
                app.theme = saved_theme;
                app.colormap = saved_colormap;
                app.governor.set_requested(saved_tier);
                app.attn_zoom_head = None;
                app.set_view(ViewMode::Cockpit);
                app.set_toast("🎙 Showcase Tour complete — voice ready!");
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::scheduler::PowerMode;

    fn test_app() -> App {
        let mut app = App::new(
            "Mic".into(),
            "48kHz".into(),
            "v4.2.0".into(),
            "test".into(),
            PowerMode::Auto,
            false,
        );
        app.arch.n_blocks = 16;
        app.arch.heads = 6;
        app
    }

    #[test]
    fn preset_scenes_and_tour_choreography_drive_app_cleanly() {
        let mut app = test_app();
        apply_scene(&mut app, VoiceScene::Cyber);
        assert_eq!(app.view, ViewMode::XRay);
        assert_eq!(app.theme, ThemeKind::Phosphor);
        assert_eq!(app.governor.requested, VisualTier::V5Cinema);

        // Start tour and advance through all 5 beats + restore.
        app.voice_choreo = Choreography::ShowcaseTour {
            started_ms: 0,
            step: 0,
            saved_theme: ThemeKind::Obsidian,
            saved_colormap: ColormapKind::Inferno,
            saved_tier: VisualTier::V2Studio,
        };
        apply_tour_step(&mut app, 0);
        assert_eq!(app.view, ViewMode::Cockpit);

        assert!(tick_choreography(&mut app, TOUR_BEAT_MS));
        assert_eq!(app.view, ViewMode::XRay);

        assert!(tick_choreography(&mut app, TOUR_BEAT_MS * 2));
        assert_eq!(app.view, ViewMode::Lens);
        assert_eq!(app.attn_zoom_head, None);

        assert!(tick_choreography(&mut app, TOUR_BEAT_MS * 3));
        assert_eq!(app.attn_zoom_head, Some(0));

        assert!(tick_choreography(&mut app, TOUR_BEAT_MS * 4));
        assert_eq!(app.view, ViewMode::Beam);

        assert!(tick_choreography(&mut app, TOUR_BEAT_MS * 5));
        assert!(!app.voice_choreo.is_active());
        assert_eq!(app.view, ViewMode::Cockpit);
        assert_eq!(app.theme, ThemeKind::Obsidian);
    }
}
