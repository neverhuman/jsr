//! Keyboard event routing and per-thread UI CPU time measurement for the Adaptive Governor.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::app::{App, SourceState, UiEvent};
use super::resource_state::select_history;
use super::sanitize::osc52_sequence;
use super::scheduler::Scheduler;
use super::session::Control;
use super::terminal::TerminalGuard;
use super::tiers::{ViewMode, VisualTier};
use crate::monitor::{HistoryLoader, HistoryRequest};

pub(super) enum KeyOutcome {
    Continue,
    Break,
    Cancel,
    Stop,
    Pause(bool),
}

#[allow(clippy::too_many_arguments)]
pub(super) fn handle_key(
    key: KeyEvent,
    app: &mut App,
    schedule: &mut Scheduler,
    history: &HistoryLoader,
    terminal: &mut TerminalGuard,
    input_done: bool,
    final_done: bool,
    quitting: bool,
) -> Result<KeyOutcome, String> {
    if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
        app.apply(UiEvent::State(SourceState::Cancelled));
        return Ok(KeyOutcome::Cancel);
    }
    // Modal `[s]` Recordings & Teacher Scores review inside `F7 Train` intercepts keys before Esc/q.
    if app.view == ViewMode::Train && app.train_scores.open && !app.help && !app.visual_drawer {
        return Ok(super::train_scores::dispatch_key(app, key)
            .map_or(KeyOutcome::Continue, KeyOutcome::Pause));
    }
    if let Some(outcome) = super::live_learn::dispatch_live_learn_key(key, app) {
        return Ok(outcome);
    }
    if key.code == KeyCode::Esc {
        if app.help {
            app.help = false;
        } else if app.visual_drawer {
            app.visual_drawer = false;
        } else if app.voice_cheatsheet {
            app.voice_cheatsheet = false;
        } else if app.train_profile_overlay {
            app.train_profile_overlay = false;
        } else if app.voice_choreo.is_active() {
            app.voice_choreo = super::voice_exec::Choreography::None;
            app.set_toast("Voice tour / cycle stopped");
        } else if app.spotlight {
            app.spotlight = false;
        } else if app.view != ViewMode::Cockpit {
            app.set_view(ViewMode::Cockpit);
        }
        return Ok(KeyOutcome::Continue);
    }
    // Modal rapid-read keys active inside `F7 Train` (zero collision with Observatory global keys).
    if app.view == ViewMode::Train && !app.help && !app.visual_drawer {
        match key.code {
            KeyCode::Char('u') | KeyCode::Backspace => {
                let now = app.now_ms;
                if let Some(train) = app.train.as_mut() {
                    match train.undo_latest(now) {
                        Ok(true) => app.set_toast("Undid take — prompt restored to top"),
                        Ok(false) => app.set_toast("Nothing to undo yet"),
                        Err(e) => app.set_toast(format!("Undo failed: {e}")),
                    }
                }
                return Ok(KeyOutcome::Continue);
            }
            KeyCode::Char('k') | KeyCode::Enter => {
                let now = app.now_ms;
                if let Some(train) = app.train.as_mut() {
                    match train.force_keep(now) {
                        Ok(n) if n > 0 => app.set_toast(format!("Committed {n} pending save(s)")),
                        Ok(_) => app.set_toast("Kept take -> queued for save"),
                        Err(e) => app.set_toast(format!("Keep failed: {e}")),
                    }
                }
                return Ok(KeyOutcome::Continue);
            }
            KeyCode::Char('r') => {
                if let Some(train) = app.train.as_mut() {
                    train.redo_current();
                    app.set_toast("Re-armed top prompt");
                }
                return Ok(KeyOutcome::Continue);
            }
            KeyCode::Char('j') | KeyCode::Right => {
                let now = app.now_ms;
                if let Some(train) = app.train.as_mut() {
                    match train.skip_top(now) {
                        Ok(()) => app.set_toast("Skipped prompt"),
                        Err(e) => app.set_toast(format!("Skip failed: {e}")),
                    }
                }
                return Ok(KeyOutcome::Continue);
            }
            KeyCode::Char('f') => {
                if let Some(train) = app.train.as_mut() {
                    let rate = train.cycle_target_rate();
                    let ms = train.hangover_ms();
                    app.set_toast(format!(
                        "Read-rate → {} (hangover {ms} ms)",
                        rate.display_badge()
                    ));
                }
                return Ok(KeyOutcome::Continue);
            }
            KeyCode::Char('e') => {
                if let Some(train) = app.train.as_mut() {
                    let cat = train.cycle_prompt_category();
                    app.set_toast(format!("Prompt bank → {}", cat.display_badge()));
                }
                return Ok(KeyOutcome::Continue);
            }
            KeyCode::Char('d') => {
                app.train_profile_overlay = !app.train_profile_overlay;
                return Ok(KeyOutcome::Continue);
            }
            KeyCode::Char('s') => {
                return Ok(super::train_scores::open_from_train(app)
                    .map_or(KeyOutcome::Continue, KeyOutcome::Pause));
            }
            KeyCode::Char('+') | KeyCode::Char('=') => {
                if let Some(train) = app.train.as_mut() {
                    let ms = train.adjust_hangover_ms(50);
                    app.set_toast(format!("Endpoint hangover → {ms} ms"));
                }
                return Ok(KeyOutcome::Continue);
            }
            KeyCode::Char('-') => {
                if let Some(train) = app.train.as_mut() {
                    let ms = train.adjust_hangover_ms(-50);
                    app.set_toast(format!("Endpoint hangover → {ms} ms"));
                }
                return Ok(KeyOutcome::Continue);
            }
            _ => {}
        }
    }
    match key.code {
        KeyCode::Char('q') => {
            if input_done && final_done {
                return Ok(KeyOutcome::Break);
            }
            if !quitting {
                app.apply(UiEvent::State(SourceState::Draining));
                return Ok(KeyOutcome::Stop);
            }
        }
        KeyCode::Char('?') => {
            app.help = !app.help;
            if app.help {
                app.visual_drawer = false;
            }
        }
        KeyCode::Char('v') => {
            app.visual_drawer = !app.visual_drawer;
            if app.visual_drawer {
                app.help = false;
                app.voice_cheatsheet = false;
            }
        }
        KeyCode::Char('V') => {
            let mode = app.voice.cycle_mode();
            app.voice.held_in_train = app.view == ViewMode::Train;
            match mode {
                super::voice::VoiceMode::Off => {
                    app.voice_choreo = super::voice_exec::Choreography::None;
                    app.voice_cheatsheet = false;
                    app.set_toast("◉ Voice Pilot OFF");
                }
                super::voice::VoiceMode::Pilot if app.voice.held_in_train => {
                    app.set_toast(
                        "◎ Voice PILOT (WAKE safety inside F7 Train — say \"isosyll skip/cockpit\")",
                    );
                }
                super::voice::VoiceMode::Pilot => {
                    app.set_toast(
                        "◉ Voice PILOT ON — say \"overdrive\", \"xray\", \"spotlight\", \"tour\", or \"commands\"",
                    );
                }
                super::voice::VoiceMode::Wake => {
                    app.set_toast(
                        "◎ Voice WAKE ON — dictate freely; say \"isosyll <cmd>\" or \"isosyll pilot\"",
                    );
                }
            }
        }
        KeyCode::Char('/') | KeyCode::F(8) => {
            app.voice_cheatsheet = !app.voice_cheatsheet;
            if app.voice_cheatsheet {
                app.help = false;
                app.visual_drawer = false;
            }
        }
        KeyCode::Char('[') => app.set_tier(app.governor.requested.step_down()),
        KeyCode::Char(']') => app.set_tier(app.governor.requested.step_up()),
        KeyCode::Char('0') => app.set_tier(VisualTier::V0Stealth),
        KeyCode::Char('1') => app.set_tier(VisualTier::V1Crisp),
        KeyCode::Char('2') => app.set_tier(VisualTier::V2Studio),
        KeyCode::Char('3') => app.set_tier(VisualTier::V3XRay),
        KeyCode::Char('4') => app.set_tier(VisualTier::V4Lens),
        KeyCode::Char('5') => app.set_tier(VisualTier::V5Cinema),
        KeyCode::F(1) => {
            app.showcase = false;
            app.set_view(ViewMode::Cockpit);
        }
        KeyCode::F(9) => {
            if app.showcase && app.view == ViewMode::Cockpit {
                app.showcase = false;
            } else {
                super::showcase::enable(app);
            }
        }
        KeyCode::Char('+') | KeyCode::Char('=') if app.showcase => app.timeline.zoom_in(),
        KeyCode::Char('-') if app.showcase => app.timeline.zoom_out(),
        KeyCode::F(2) => app.set_view(ViewMode::XRay),
        KeyCode::F(3) => app.set_view(ViewMode::Lens),
        KeyCode::F(4) => app.set_view(ViewMode::Beam),
        KeyCode::F(5) => {
            app.set_view(ViewMode::Resources);
            let _ = history.requests.try_send(HistoryRequest::List);
        }
        KeyCode::F(6) | KeyCode::Char('n') => {
            let next = if app.view == ViewMode::Night {
                ViewMode::Cockpit
            } else {
                ViewMode::Night
            };
            app.set_view(next);
        }
        KeyCode::F(7) | KeyCode::Char('t') => {
            if app.view == ViewMode::Train {
                app.set_view(ViewMode::Cockpit);
            } else {
                app.ensure_train_session(app.now_ms);
                app.set_view(ViewMode::Train);
            }
        }
        KeyCode::Tab => {
            let next = app.view.next();
            if next == ViewMode::Train {
                app.ensure_train_session(app.now_ms);
            }
            app.set_view(next);
            if next == ViewMode::Resources {
                let _ = history.requests.try_send(HistoryRequest::List);
            }
        }
        KeyCode::BackTab => {
            let prev = app.view.prev();
            if prev == ViewMode::Train {
                app.ensure_train_session(app.now_ms);
            }
            app.set_view(prev);
            if prev == ViewMode::Resources {
                let _ = history.requests.try_send(HistoryRequest::List);
            }
        }
        KeyCode::Char('T') => {
            app.theme = app.theme.next();
            app.set_toast(format!("Theme → {}", app.theme.label()));
        }
        KeyCode::Char('C') => {
            app.colormap = app.colormap.next();
            app.set_toast(format!("Colormap → {}", app.colormap.label()));
        }
        KeyCode::Char('h') => {
            app.heatmap_mode = app.heatmap_mode.next();
            app.set_toast(format!(
                "Confidence Heat Map → {}",
                app.heatmap_mode.label()
            ));
        }
        KeyCode::Char('W') => {
            let path = match &app.voice.macros.source_path {
                Some(p) => p.clone(),
                None => super::voice_macros::VoiceMacroBank::default_path(),
            };
            match super::voice_macros::VoiceMacroBank::write_starter_template(&path) {
                Ok(created) => {
                    if let Ok(bank) =
                        super::voice_macros::VoiceMacroBank::load_optional(Some(&path))
                    {
                        app.voice.macros = bank;
                    }
                    if created {
                        app.set_toast(format!(
                            "Wrote starter voice_macros.toml → {}",
                            path.display()
                        ));
                    } else {
                        app.set_toast(format!(
                            "voice_macros.toml exists → {} ([R] reload)",
                            path.display()
                        ));
                    }
                }
                Err(e) => app.set_toast(format!("Macro template failed: {e}")),
            }
        }
        KeyCode::Char('R') => {
            let path = app.voice.macros.source_path.clone();
            match super::voice_macros::VoiceMacroBank::load_optional(path.as_deref()) {
                Ok(bank) => {
                    let msg = format!(
                        "Reloaded voice_macros.toml ({} paths, {} tours, {} aliases)",
                        bank.paths.len(),
                        bank.tours.len(),
                        bank.aliases.len()
                    );
                    app.voice.macros = bank;
                    app.set_toast(msg);
                }
                Err(e) => app.set_toast(format!("Macro reload failed: {e}")),
            }
        }
        KeyCode::Char('w') => {
            app.waterfall_mode = app.waterfall_mode.toggle();
            app.set_toast(format!(
                "Waterfall → {} ({})",
                app.waterfall_mode.label(),
                if app.effective_sweep() {
                    "sweep"
                } else {
                    "scroll"
                }
            ));
        }
        KeyCode::Char('b') => {
            app.wave_glyph = app.wave_glyph.toggle();
            app.set_toast(format!("Waveform → {}", app.wave_glyph.label()));
        }
        KeyCode::Char('a') => {
            app.governor.mode = app.governor.mode.toggle();
            app.set_toast(format!("Governor → {}", app.governor.mode.label()));
        }
        KeyCode::Char('M') => {
            app.reduced_motion = !app.reduced_motion;
            app.set_toast(if app.reduced_motion {
                "Motion → reduced"
            } else {
                "Motion → full"
            });
        }
        KeyCode::Char('E') => {
            app.encoder_metric = app.encoder_metric.next();
            app.set_toast(format!("X-Ray metric → {}", app.encoder_metric.label()));
        }
        KeyCode::Char('x') => {
            if app.layer_stats.is_empty() {
                app.set_toast("No tapped chunk yet (raise Visuals to V3 X-Ray)");
            } else {
                app.set_view(ViewMode::XRay);
                app.trigger_slowmo();
            }
        }
        KeyCode::Char('y') => {
            let text = app.latest_transcript_text();
            if text.is_empty() {
                app.set_toast("Nothing to copy yet");
            } else {
                let seq = osc52_sequence(&text);
                if terminal.write_osc52(&seq).is_ok() {
                    app.set_toast(format!("Copied {} chars (OSC-52)", text.len()));
                } else {
                    app.set_toast("Clipboard copy failed");
                }
            }
        }
        KeyCode::Char('S') => match super::showcase::save_snapshot(terminal, app) {
            Ok(path) => app.set_toast(format!("Saved SVG → {}", path.display())),
            Err(e) => app.set_toast(format!("SVG export failed: {e}")),
        },
        KeyCode::Char('s') => app.spectrum = !app.spectrum,
        KeyCode::Char('m') => {
            app.toggle_resources();
            if app.resource_history {
                let _ = history.requests.try_send(HistoryRequest::List);
            }
        }
        KeyCode::Char('H') if app.view == ViewMode::Lens => {
            app.attn_zoom_head = if app.attn_zoom_head.is_some() {
                None
            } else {
                Some(0)
            };
        }
        KeyCode::Up if app.view == ViewMode::XRay => {
            app.xray_scroll = app.xray_scroll.saturating_sub(1)
        }
        KeyCode::Down if app.view == ViewMode::XRay => {
            app.xray_scroll =
                (app.xray_scroll + 1).min(app.layer_stats.len().saturating_sub(1) as u16)
        }
        KeyCode::Up if app.view == ViewMode::Lens => {
            let max_l = app.arch.n_blocks.saturating_sub(1);
            app.attn_layer = (app.attn_layer + 1).min(max_l);
            app.attn_history.clear();
        }
        KeyCode::Down if app.view == ViewMode::Lens => {
            app.attn_layer = app.attn_layer.saturating_sub(1);
            app.attn_history.clear();
        }
        KeyCode::Left | KeyCode::Right
            if app.view == ViewMode::Lens && app.attn_zoom_head.is_some() =>
        {
            let heads = app.arch.heads.max(1);
            let cur = app.attn_zoom_head.unwrap_or(0);
            app.attn_zoom_head = Some(if key.code == KeyCode::Left {
                (cur + heads - 1) % heads
            } else {
                (cur + 1) % heads
            });
        }
        KeyCode::Left | KeyCode::Right if app.resource_history => {
            select_history(app, history, if key.code == KeyCode::Left { -1 } else { 1 });
        }
        KeyCode::Char(' ') => {
            app.frozen = !app.frozen;
            schedule.set_frozen(app.frozen);
        }
        KeyCode::Char('p') if !input_done && !quitting => {
            let paused = app.state != SourceState::Paused;
            app.apply(UiEvent::State(if paused {
                SourceState::Paused
            } else {
                SourceState::Listening
            }));
            schedule.set_paused(paused);
            return Ok(KeyOutcome::Pause(paused));
        }
        KeyCode::PageUp => {
            let h = terminal
                .terminal_mut()
                .size()
                .map_err(|e| e.to_string())?
                .height as usize
                / 2;
            app.scroll_page(1, h);
        }
        KeyCode::PageDown => {
            let h = terminal
                .terminal_mut()
                .size()
                .map_err(|e| e.to_string())?
                .height as usize
                / 2;
            app.scroll_page(-1, h);
        }
        KeyCode::Char('g') => app.follow(),
        _ => {}
    }
    Ok(KeyOutcome::Continue)
}

/// Real per-thread CPU nanoseconds (`CLOCK_THREAD_CPUTIME_ID`) on both Linux and macOS.
#[allow(unsafe_code)]
pub(super) fn ui_thread_cpu_ns() -> Option<u64> {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid aligned `timespec` pointer for `clock_gettime`.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    if rc == 0 && ts.tv_sec >= 0 && ts.tv_nsec >= 0 {
        Some(
            (ts.tv_sec as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(ts.tv_nsec as u64),
        )
    } else {
        None
    }
}

pub(super) fn control_for_outcome(outcome: &KeyOutcome) -> Option<Control> {
    match outcome {
        KeyOutcome::Cancel => Some(Control::Cancel),
        KeyOutcome::Stop => Some(Control::Stop),
        KeyOutcome::Pause(paused) => Some(Control::Pause(*paused)),
        KeyOutcome::Continue | KeyOutcome::Break => None,
    }
}
