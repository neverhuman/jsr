//! Voice Pilot action executor, 16-deep Voice Undo stack, preset scenes & Showcase Tour.
#![forbid(unsafe_code)]

use super::app::App;
use super::render::EncoderMetric;
use super::sanitize::osc52_sequence;
use super::scheduler::Scheduler;
use super::terminal::TerminalGuard;
use super::theme::{ColormapKind, ThemeKind};
use super::tiers::{ViewMode, VisualTier, WaterfallMode, WaveGlyph};
use super::voice::{VoiceAction, VoiceCommandEvent, VoiceMode, VoiceScene};
use crate::monitor::{HistoryLoader, HistoryRequest};

const TOUR_BEAT_MS: u64 = 3_600;
const CYCLE_BEAT_MS: u64 = 1_500;
pub const MAX_VOICE_UNDO: usize = 16;

/// Snapshot of display state pushed before mutable voice commands so `"undo"` restores cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoiceUndoState {
    pub view: ViewMode,
    pub requested_tier: VisualTier,
    pub theme: ThemeKind,
    pub colormap: ColormapKind,
    pub waterfall_mode: WaterfallMode,
    pub wave_glyph: WaveGlyph,
    pub spectrum: bool,
    pub encoder_metric: EncoderMetric,
    pub attn_layer: usize,
    pub attn_zoom_head: Option<usize>,
    pub frozen: bool,
    pub spotlight: bool,
}

impl VoiceUndoState {
    pub fn capture(app: &App) -> Self {
        Self {
            view: app.view,
            requested_tier: app.governor.requested,
            theme: app.theme,
            colormap: app.colormap,
            waterfall_mode: app.waterfall_mode,
            wave_glyph: app.wave_glyph,
            spectrum: app.spectrum,
            encoder_metric: app.encoder_metric,
            attn_layer: app.attn_layer,
            attn_zoom_head: app.attn_zoom_head,
            frozen: app.frozen,
            spotlight: app.spotlight,
        }
    }

    pub fn restore(self, app: &mut App, schedule: &mut Scheduler) {
        app.governor.set_requested(self.requested_tier);
        app.theme = self.theme;
        app.colormap = self.colormap;
        app.waterfall_mode = self.waterfall_mode;
        app.wave_glyph = self.wave_glyph;
        app.spectrum = self.spectrum;
        app.encoder_metric = self.encoder_metric;
        app.attn_layer = self.attn_layer;
        app.attn_zoom_head = self.attn_zoom_head;
        app.frozen = self.frozen;
        app.spotlight = self.spotlight;
        app.set_view(self.view);
        schedule.set_frozen(self.frozen);
    }
}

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

fn should_push_undo(action: VoiceAction) -> bool {
    !matches!(
        action,
        VoiceAction::Undo
            | VoiceAction::SnapshotSvg
            | VoiceAction::CopyTranscript
            | VoiceAction::AddBookmark
            | VoiceAction::ClearViewport
            | VoiceAction::ToggleVisualDrawer
            | VoiceAction::ToggleVoiceCheatsheet
            | VoiceAction::DismissOverlay
            | VoiceAction::SetVoiceMode(_)
            | VoiceAction::ScrollOlder
            | VoiceAction::ScrollNewer
            | VoiceAction::ScrollTop
            | VoiceAction::NextTourAct
            | VoiceAction::StopChoreography
            | VoiceAction::TrainUndo
            | VoiceAction::TrainKeep
            | VoiceAction::TrainRedo
            | VoiceAction::TrainSkip
    )
}

/// Apply one fired `VoiceCommandEvent` to `App`, `Scheduler`, and terminal utilities.
pub(super) fn execute_voice_event(
    event: &VoiceCommandEvent,
    app: &mut App,
    schedule: &mut Scheduler,
    history: &HistoryLoader,
    terminal: &mut TerminalGuard,
) {
    if !matches!(
        event.action,
        VoiceAction::StartShowcaseTour | VoiceAction::NextTourAct | VoiceAction::StartThemeCycle
    ) {
        app.voice_choreo = Choreography::None;
    }

    if should_push_undo(event.action) {
        app.push_voice_undo(VoiceUndoState::capture(app));
    }

    match event.action {
        VoiceAction::SetView(view) => {
            app.spotlight = false;
            apply_view_with_auto_tier(app, view, history);
        }
        VoiceAction::NextView => {
            app.spotlight = false;
            let next = app.view.next();
            apply_view_with_auto_tier(app, next, history);
        }
        VoiceAction::PrevView => {
            app.spotlight = false;
            let prev = app.view.prev();
            apply_view_with_auto_tier(app, prev, history);
        }
        VoiceAction::Undo => {
            if let Some(prev) = app.pop_voice_undo() {
                prev.restore(app, schedule);
            } else {
                app.set_toast("◉ Nothing to undo yet");
                return;
            }
        }
        VoiceAction::SetTier(tier) => app.set_tier(tier),
        VoiceAction::StepTierUp => app.set_tier(app.governor.requested.step_up()),
        VoiceAction::StepTierDown => app.set_tier(app.governor.requested.step_down()),
        VoiceAction::ToggleGovernor => {
            app.governor.mode = app.governor.mode.toggle();
        }
        VoiceAction::SetTheme(theme) => app.theme = theme,
        VoiceAction::NextTheme => app.theme = app.theme.next(),
        VoiceAction::SetColormap(cm) => app.colormap = cm,
        VoiceAction::NextColormap => app.colormap = app.colormap.next(),
        VoiceAction::SetWaterfall(mode) => app.waterfall_mode = mode,
        VoiceAction::SetWaveGlyph(glyph) => app.wave_glyph = glyph,
        VoiceAction::ToggleSpectrum => app.spectrum = !app.spectrum,
        VoiceAction::TriggerSlowMo => {
            app.spotlight = false;
            ensure_min_tier(app, VisualTier::V3XRay);
            app.set_view(ViewMode::XRay);
            app.trigger_slowmo();
        }
        VoiceAction::SetEncoderMetric(metric) => {
            app.spotlight = false;
            ensure_min_tier(app, VisualTier::V3XRay);
            app.encoder_metric = metric;
            app.set_view(ViewMode::XRay);
        }
        VoiceAction::NextEncoderMetric => {
            app.spotlight = false;
            ensure_min_tier(app, VisualTier::V3XRay);
            app.encoder_metric = app.encoder_metric.next();
            app.set_view(ViewMode::XRay);
        }
        VoiceAction::SetAttnLayer(idx) => {
            app.spotlight = false;
            ensure_min_tier(app, VisualTier::V4Lens);
            let max_l = app.arch.n_blocks.saturating_sub(1);
            app.attn_layer = idx.min(max_l);
            app.attn_history.clear();
            app.set_view(ViewMode::Lens);
        }
        VoiceAction::StepAttnLayer(delta) => {
            app.spotlight = false;
            ensure_min_tier(app, VisualTier::V4Lens);
            let max_l = app.arch.n_blocks.saturating_sub(1);
            app.attn_layer = if delta > 0 {
                (app.attn_layer + 1).min(max_l)
            } else {
                app.attn_layer.saturating_sub(1)
            };
            app.attn_history.clear();
            app.set_view(ViewMode::Lens);
        }
        VoiceAction::TopAttnLayer => {
            app.spotlight = false;
            ensure_min_tier(app, VisualTier::V4Lens);
            app.attn_layer = app.arch.n_blocks.saturating_sub(1);
            app.attn_history.clear();
            app.set_view(ViewMode::Lens);
        }
        VoiceAction::BottomAttnLayer => {
            app.spotlight = false;
            ensure_min_tier(app, VisualTier::V4Lens);
            app.attn_layer = 0;
            app.attn_history.clear();
            app.set_view(ViewMode::Lens);
        }
        VoiceAction::ZoomAttnHead(head) => {
            app.spotlight = false;
            ensure_min_tier(app, VisualTier::V4Lens);
            let heads = app.arch.heads.max(1);
            app.attn_zoom_head = Some(head % heads);
            app.set_view(ViewMode::Lens);
        }
        VoiceAction::NextAttnHead => {
            app.spotlight = false;
            ensure_min_tier(app, VisualTier::V4Lens);
            let heads = app.arch.heads.max(1);
            app.attn_zoom_head = Some(app.attn_zoom_head.map_or(0, |h| (h + 1) % heads));
            app.set_view(ViewMode::Lens);
        }
        VoiceAction::ToggleZoomHead => {
            app.spotlight = false;
            ensure_min_tier(app, VisualTier::V4Lens);
            app.attn_zoom_head = if app.attn_zoom_head.is_some() {
                None
            } else {
                Some(0)
            };
            app.set_view(ViewMode::Lens);
        }
        VoiceAction::AllAttnHeads => {
            app.spotlight = false;
            ensure_min_tier(app, VisualTier::V4Lens);
            app.attn_zoom_head = None;
            app.set_view(ViewMode::Lens);
        }
        VoiceAction::ApplyScene(scene) => apply_scene(app, scene),
        VoiceAction::StartShowcaseTour => {
            app.spotlight = false;
            app.voice_choreo = Choreography::ShowcaseTour {
                started_ms: app.now_ms,
                step: 0,
                saved_theme: app.theme,
                saved_colormap: app.colormap,
                saved_tier: app.governor.requested,
            };
            apply_tour_step(app, 0);
            return;
        }
        VoiceAction::NextTourAct => {
            if let Choreography::ShowcaseTour {
                step,
                saved_theme,
                saved_colormap,
                saved_tier,
                ..
            } = app.voice_choreo.clone()
            {
                let next_step = step + 1;
                if next_step >= 5 {
                    finish_tour(app, saved_theme, saved_colormap, saved_tier);
                } else {
                    app.voice_choreo = Choreography::ShowcaseTour {
                        started_ms: app.now_ms.saturating_sub((next_step as u64) * TOUR_BEAT_MS),
                        step: next_step,
                        saved_theme,
                        saved_colormap,
                        saved_tier,
                    };
                    apply_tour_step(app, next_step);
                }
                return;
            }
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
        VoiceAction::ToggleSpotlight => {
            app.spotlight = !app.spotlight;
            if app.spotlight {
                app.help = false;
                app.visual_drawer = false;
                app.voice_cheatsheet = false;
            }
        }
        VoiceAction::Freeze => {
            app.frozen = true;
            schedule.set_frozen(true);
        }
        VoiceAction::Resume => {
            app.frozen = false;
            schedule.set_frozen(false);
        }
        VoiceAction::ScrollOlder => app.scroll_page(-1, 10),
        VoiceAction::ScrollNewer => app.scroll_page(1, 10),
        VoiceAction::ScrollTop => app.follow(),
        VoiceAction::SnapshotSvg => {
            let buf = terminal.terminal_mut().current_buffer_mut().clone();
            match super::export::save_svg_snapshot(&buf) {
                Ok(path) => {
                    app.snapshot_flash_until_ms = Some(app.now_ms.saturating_add(260));
                    app.set_toast(format!("◉ Snapshot SVG → {}", path.display()));
                }
                Err(e) => app.set_toast(format!("◉ Snapshot failed: {e}")),
            }
            return;
        }
        VoiceAction::CopyTranscript => {
            let text = app.latest_transcript_text();
            if text.is_empty() {
                app.set_toast("◉ Nothing to copy yet");
            } else {
                let seq = osc52_sequence(&text);
                if terminal.write_osc52(&seq).is_ok() {
                    app.set_toast(format!("◉ Copied {} chars (OSC-52)", text.len()));
                } else {
                    app.set_toast("◉ Clipboard copy failed");
                }
            }
            return;
        }
        VoiceAction::AddBookmark => app.add_bookmark(),
        VoiceAction::ClearViewport => app.clear_visible_transcript(),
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
        VoiceAction::DismissOverlay => {
            app.help = false;
            app.visual_drawer = false;
            app.voice_cheatsheet = false;
            app.train_profile_overlay = false;
            app.spotlight = false;
            app.voice_choreo = Choreography::None;
        }
        VoiceAction::SetVoiceMode(mode) => {
            app.voice.set_mode(mode);
            if mode == VoiceMode::Off {
                app.voice_choreo = Choreography::None;
                app.voice_cheatsheet = false;
            }
            let note = match mode {
                VoiceMode::Off => "◉ Voice Pilot OFF (press V to re-arm)",
                VoiceMode::Wake => {
                    "◎ Voice Mode → WAKE (dictate freely; say \"isosyll pilot\" to drive)"
                }
                VoiceMode::Pilot => "◉ Voice Mode → PILOT (single-word rapid driving active)",
            };
            app.set_toast(note);
            return;
        }
        VoiceAction::TrainUndo => {
            let now = app.now_ms;
            if let Some(train) = app.train.as_mut() {
                let _ = train.undo_latest(now);
            }
        }
        VoiceAction::TrainKeep => {
            let now = app.now_ms;
            if let Some(train) = app.train.as_mut() {
                let _ = train.force_keep(now);
            }
        }
        VoiceAction::TrainRedo => {
            if let Some(train) = app.train.as_mut() {
                train.redo_current();
            }
        }
        VoiceAction::TrainSkip => {
            let now = app.now_ms;
            if let Some(train) = app.train.as_mut() {
                let _ = train.skip_top(now);
            }
        }
    }

    app.set_toast(format!(
        "◉ \"{}\" → {} ({} ms)",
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

fn apply_tour_step(app: &mut App, step: usize) {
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

fn finish_tour(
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
    fn preset_scenes_undo_and_tour_choreography_drive_app_cleanly() {
        let mut app = test_app();
        let mut schedule = Scheduler::new(PowerMode::Auto, 0);
        let snap = VoiceUndoState::capture(&app);
        app.push_voice_undo(snap);

        apply_scene(&mut app, VoiceScene::Matrix);
        assert_eq!(app.view, ViewMode::XRay);
        assert_eq!(app.theme, ThemeKind::Phosphor);
        assert_eq!(app.governor.requested, VisualTier::V5Cinema);

        // Undo restores exact prior multi-attribute state!
        app.pop_voice_undo()
            .expect("undo snapshot")
            .restore(&mut app, &mut schedule);
        assert_eq!(app.view, ViewMode::Cockpit);
        assert_eq!(app.theme, ThemeKind::Obsidian);
        assert_eq!(app.governor.requested, VisualTier::V2Studio);

        apply_scene(&mut app, VoiceScene::Overdrive);
        assert_eq!(app.waterfall_mode, WaterfallMode::Sweep);
        apply_scene(&mut app, VoiceScene::Daylight);
        assert_eq!(app.theme, ThemeKind::Paper);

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
        assert!(tick_choreography(&mut app, TOUR_BEAT_MS * 3));
        assert_eq!(app.attn_zoom_head, Some(0));
        assert!(tick_choreography(&mut app, TOUR_BEAT_MS * 4));
        assert_eq!(app.view, ViewMode::Beam);
        assert!(tick_choreography(&mut app, TOUR_BEAT_MS * 5));
        assert!(!app.voice_choreo.is_active());
        assert_eq!(app.view, ViewMode::Cockpit);
    }
}
