//! Voice Pilot action executor, 16-deep Voice Undo stack, preset scenes & Showcase Tour.
#![forbid(unsafe_code)]

use super::app::App;
use super::heatmap::HeatMapMode;
use super::render::EncoderMetric;
use super::sanitize::osc52_sequence;
use super::scheduler::Scheduler;
use super::terminal::TerminalGuard;
use super::theme::{ColormapKind, ThemeKind};
use super::tiers::{ViewMode, VisualTier, WaterfallMode, WaveGlyph};
use super::voice::{VoiceAction, VoiceCommandEvent, VoiceMode};
use super::voice_macros::VoiceMacroBank;
use crate::monitor::{HistoryLoader, HistoryRequest};

pub const MAX_VOICE_UNDO: usize = 16;

/// Snapshot of display state pushed before mutable voice commands so `"undo"` restores cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoiceUndoState {
    pub view: ViewMode,
    pub requested_tier: VisualTier,
    pub theme: ThemeKind,
    pub colormap: ColormapKind,
    pub heatmap_mode: HeatMapMode,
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
            heatmap_mode: app.heatmap_mode,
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
        app.heatmap_mode = self.heatmap_mode;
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

#[path = "voice_scenes.rs"]
mod scenes;
pub(super) use scenes::tick_choreography;
pub use scenes::Choreography;
use scenes::{apply_macro_phrases, apply_scene, apply_tour_step, finish_tour, TOUR_BEAT_MS};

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
            | VoiceAction::TrainSetRate(_)
            | VoiceAction::TrainAdjustHangover(_)
            | VoiceAction::TrainToggleMicInfo
            | VoiceAction::ReloadMacros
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
        VoiceAction::CycleHeatMap => app.heatmap_mode = app.heatmap_mode.next(),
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
            match super::showcase::save_snapshot(terminal, app) {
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
        VoiceAction::TrainSetRate(bucket) => {
            if let Some(train) = app.train.as_mut() {
                while train.target_rate() != bucket {
                    if train.cycle_target_rate() == bucket {
                        break;
                    }
                }
                let ms = train.hangover_ms();
                app.set_toast(format!(
                    "◎ Train rate → {} (hangover {ms} ms)",
                    bucket.display_badge()
                ));
                return;
            }
        }
        VoiceAction::TrainAdjustHangover(delta) => {
            if let Some(train) = app.train.as_mut() {
                let ms = train.adjust_hangover_ms(delta);
                app.set_toast(format!("◎ Train hangover → {ms} ms"));
                return;
            }
        }
        VoiceAction::TrainToggleMicInfo => {
            app.train_profile_overlay = !app.train_profile_overlay;
        }
        VoiceAction::RunPathMacro(idx) => {
            if let Some(path) = app.voice.macros.paths.get(idx).cloned() {
                let n = apply_macro_phrases(app, &path.steps);
                app.set_toast(format!("◉ {} ({n} steps)", path.label));
                return;
            }
        }
        VoiceAction::StartCustomTour(idx) => {
            if let Some(tour) = app.voice.macros.tours.get(idx).cloned() {
                app.spotlight = false;
                app.voice_choreo = Choreography::CustomTour {
                    tour_idx: idx,
                    started_ms: app.now_ms,
                    step: 0,
                    beat_ms: tour.beat_ms,
                    total_beats: tour.beats.len(),
                    saved_theme: app.theme,
                    saved_colormap: app.colormap,
                    saved_tier: app.governor.requested,
                };
                if let Some(first) = tour.beats.first() {
                    apply_macro_phrases(app, first);
                }
                app.set_toast(format!("✦ {} (1/{})", tour.label, tour.beats.len()));
                return;
            }
        }
        VoiceAction::ReloadMacros => {
            let path = app.voice.macros.source_path.clone();
            match VoiceMacroBank::load_optional(path.as_deref()) {
                Ok(bank) => {
                    let msg = format!(
                        "◉ Reloaded macros ({} paths, {} tours, {} aliases)",
                        bank.paths.len(),
                        bank.tours.len(),
                        bank.aliases.len()
                    );
                    app.voice.macros = bank;
                    app.set_toast(msg);
                }
                Err(e) => app.set_toast(format!("◉ Macro reload error: {e}")),
            }
            return;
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

#[cfg(test)]
#[path = "voice_exec_tests.rs"]
mod tests;
