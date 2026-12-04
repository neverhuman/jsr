//! Per-tick housekeeping for the interactive TUI loop (governor, auto-night, tap control, FPS).

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use ultra_engine::run_info;

use super::app::{App, SourceState, TrainUiConfig, UiEvent};
use super::cadence::{UiTimings, VisualClock};
use super::input::ui_thread_cpu_ns;
use super::resource_state::{activity, percentile, sleep_detail};
use super::scheduler::Scheduler;
use super::session::{Control, OrderedFinals, TapControl, Visual};
use super::terminal::TerminalGuard;
use super::tiers::{GovernorSample, ViewMode};
use super::voice_exec;
use super::voice_macros::VoiceMacroBank;
use crate::args::TuiArgs;
use crate::audio::AudioFormat;
use crate::monitor::{HistoryLoader, Monitor, ResourceView, ENERGY_SCOPE};
use crate::sleep::ModelState;

pub(super) fn next_wait(
    app: &App,
    schedule: &Scheduler,
    visual_clock: &VisualClock,
    elapsed: Duration,
    deadline: Option<Instant>,
    now: u64,
) -> Option<Duration> {
    let mut wait = schedule.next_wait_ms(now).map(Duration::from_millis);
    if let Some(sample_wait) = visual_clock.wait(elapsed) {
        wait = Some(wait.map_or(sample_wait, |render_wait| render_wait.min(sample_wait)));
    }
    if let Some(d) = deadline {
        let left = d.saturating_duration_since(Instant::now());
        wait = Some(wait.map_or(left, |v| v.min(left)));
    }
    // Keep smooth ~8 Hz ticks while undo grace saves, voice prefix holds, choreography, or flash are active.
    // While sleeping with no pending passive-learning work, allow the UI to sleep cleanly instead of waking at 8 Hz.
    let live_learn_busy = app.live_learn.is_active()
        && (app.sleep.state != ModelState::Sleeping || app.live_learn.has_pending_work());
    if app
        .train
        .as_ref()
        .is_some_and(|t| !t.pending_saves().is_empty() && app.train_error.is_none())
        || app.train_scores.open
        || app.train_scores.is_holding_input()
        || live_learn_busy
        || app.live_learn.is_holding_input()
        || app.voice.has_pending_prefix()
        || app.voice_choreo.is_active()
        || app.snapshot_flash_until_ms.is_some()
    {
        let grace_tick = Duration::from_millis(120);
        wait = Some(wait.map_or(grace_tick, |v| v.min(grace_tick)));
    }
    wait
}

pub(super) fn dispatch_voice_events(
    fired: &[super::voice::VoiceCommandEvent],
    app: &mut App,
    schedule: &mut Scheduler,
    history: &HistoryLoader,
    terminal: &mut TerminalGuard,
) {
    for ev in fired {
        voice_exec::execute_voice_event(ev, app, schedule, history, terminal);
        schedule.mark_input_dirty();
    }
}

pub(super) fn build_app(args: &TuiArgs, monitor: &Monitor) -> App {
    let mut app = App::new(
        "Opening audio input…".into(),
        String::new(),
        "v4.2.0 · c4 / c16 B16".into(),
        format!(
            "{} · {} · {} · PGO {}",
            ultra_engine::Isa::detect().name(),
            run_info::GIT_COMMIT
                .get(..8)
                .unwrap_or(run_info::GIT_COMMIT),
            run_info::build_identity()["lto"]
                .as_str()
                .unwrap_or("unknown"),
            run_info::build_identity()["pgo"].as_str().unwrap_or("none")
        ),
        args.power,
        args.no_color || std::env::var_os("NO_COLOR").is_some(),
    );
    app.configured_workers = args.threads;
    app.governor.set_requested(args.visuals);
    app.theme = args.theme;
    app.colormap = args.colormap;
    app.waterfall_mode = args.waterfall;
    app.no_ambient = args.no_ambient;
    app.reduced_motion = args.reduced_motion;
    app.show_phonemes = args.phonemes;
    if args.showcase {
        super::showcase::enable(&mut app);
    }
    if args.true_color {
        app.true_color = true;
    }
    app.voice.set_mode(args.voice_control);
    if let Ok(bank) = VoiceMacroBank::load_optional(args.voice_macros.as_deref()) {
        app.voice.macros = bank;
    }
    app.train_cfg = TrainUiConfig {
        profile: args.profile.clone(),
        rate: args.rate,
        undo_window_ms: args.undo_window_ms,
        personal_dir: args.personal_dir.clone(),
    };
    app.train_requested = args.train;
    if args.train {
        app.set_view(ViewMode::Train);
    }
    app.live_learn.cfg = super::live_learn::LiveLearnConfig {
        enabled: args.learn,
        teacher_model: args
            .teacher_model
            .clone()
            .unwrap_or_else(|| "thewhisper-large-v3-turbo".to_owned()),
        teacher_models_dir: args.teacher_models_dir.clone(),
        auto_pull: !args.no_auto_pull,
        allow_noncommercial: args.allow_noncommercial,
    };
    app.resources = monitor.snapshot();
    app
}

pub(super) fn apply_source_ready(app: &mut App, args: &TuiArgs, format: &AudioFormat, now: u64) {
    let initial = app.train_device.is_none();
    app.source = format.label.clone();
    app.input_format = format!(
        "{} Hz · {}ch · {}",
        format.sample_rate, format.channels, format.sample_format
    );
    app.train_device = Some(format.device_identity());
    if app.train_requested {
        app.ensure_train_session(now);
        app.set_view(ViewMode::Train);
    }
    let auto_learn =
        initial && (args.learn || (format.is_microphone && !args.no_learn && !args.showcase));
    if auto_learn {
        match super::live_learn_runtime::source_identity(args, format) {
            Ok(device) => app.live_learn.source_device = Some(device),
            Err(error) => {
                app.set_toast(format!("Live Learn source refused: {error}"));
                return;
            }
        }
        let msg = app.live_learn.set_enabled(
            true,
            &app.train_cfg,
            app.train_device.as_ref(),
            &app.source,
            now,
        );
        app.set_toast(msg);
    }
}

pub(super) fn apply_input_disconnected(app: &mut App, reason: &str) {
    if let Some(train) = app.train.as_mut() {
        train.invalidate_contexts();
    }
    app.apply(UiEvent::State(SourceState::Reconnecting));
    app.apply(UiEvent::Warning(format!(
        "{reason} · waiting to reconnect…"
    )));
    app.set_toast("Microphone disconnected · reconnecting… (p retry, q quit)");
}

pub(super) fn apply_input_reconnected(
    app: &mut App,
    format: &AudioFormat,
    identity_changed: bool,
    paused: bool,
    now: u64,
) {
    app.source = format.label.clone();
    app.input_format = format!(
        "{} Hz · {}ch · {}",
        format.sample_rate, format.channels, format.sample_format
    );
    if !identity_changed {
        app.train_device = Some(format.device_identity());
        app.train_device_changed = None;
        app.apply(UiEvent::Warning(String::new()));
        app.set_toast(format!("Microphone reconnected · {}", format.label));
    } else {
        if let Some(train) = app.train.as_mut() {
            if let Err(error) = train.flush_pending(now) {
                app.pause_training(format!(
                    "Pending take was not saved before mic switch: {error}"
                ));
            } else {
                app.train = None;
                app.train_requested = false;
            }
        } else {
            app.train_requested = false;
        }
        let notice = format!(
            "Microphone switched to {} ({} Hz) · Live Learn/Train paused; restart to collect for this mic",
            format.label, format.sample_rate
        );
        app.train_device_changed = Some(notice.clone());
        if app.view == ViewMode::Train {
            app.set_view(ViewMode::Cockpit);
        }
        if app.live_learn.is_active() {
            let _ = app.live_learn.set_enabled(
                false,
                &app.train_cfg,
                app.train_device.as_ref(),
                &app.source,
                now,
            );
        }
        app.train_device = Some(format.device_identity());
        app.apply(UiEvent::Warning(notice.clone()));
        app.set_toast(notice);
    }
    app.apply(UiEvent::State(if paused {
        SourceState::Paused
    } else {
        SourceState::Listening
    }));
}

pub(super) struct LoopHousekeeping {
    pub gov_window_ms: u64,
    pub gov_bytes: u64,
    pub gov_max_write_ms: f64,
    pub gov_last_cpu_ns: Option<u64>,
    pub quiet_since_ms: Option<u64>,
    pub last_voice_armed: bool,
    pub last_macro_fp: u64,
    pub last_mouse_capture: bool,
}

impl LoopHousekeeping {
    pub fn new() -> Self {
        Self {
            gov_window_ms: 0,
            gov_bytes: 0,
            gov_max_write_ms: 0.0,
            gov_last_cpu_ns: ui_thread_cpu_ns(),
            quiet_since_ms: None,
            last_voice_armed: false,
            last_macro_fp: 0,
            last_mouse_capture: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tick(
        &mut self,
        now: u64,
        app: &mut App,
        schedule: &mut Scheduler,
        history: &HistoryLoader,
        terminal: &mut TerminalGuard,
        tap_ctrl: &TapControl,
        _control_tx: &crossbeam_channel::Sender<Control>,
        ui_timings: &UiTimings,
        quitting: bool,
    ) -> u64 {
        // Adaptive governor 500 ms observation tick.
        if now.saturating_sub(self.gov_window_ms) >= 500 {
            let dt_s = (now.saturating_sub(self.gov_window_ms) as f64 / 1_000.0).max(0.05);
            let cpu_now = ui_thread_cpu_ns();
            if let (Some(prev), Some(curr)) = (self.gov_last_cpu_ns, cpu_now) {
                app.ui_cpu_pct =
                    (curr.saturating_sub(prev) as f64 * 1e-9 / dt_s * 100.0).clamp(0.0, 100.0);
            }
            self.gov_last_cpu_ns = cpu_now;
            app.tty_kibs = (self.gov_bytes as f64 / 1_024.0) / dt_s;
            let backlog_ms = app.sleep.pending_samples as f64 / 16.0;
            let render_ms = ui_timings.snapshot().render_p95_ms.unwrap_or(0.0);
            if app.governor.observe(GovernorSample {
                now_ms: now,
                ui_cpu_pct: app.ui_cpu_pct,
                render_ms,
                write_ms: self.gov_max_write_ms,
                tty_kibs: app.tty_kibs,
                audio_backlog_ms: backlog_ms,
            }) {
                let why = app.governor.reason();
                if why.is_empty() {
                    app.set_toast(format!("Governor restored → {}", app.governor.badge()));
                } else {
                    app.set_toast(format!("Governor → {} ({why})", app.governor.badge()));
                }
                schedule.mark_input_dirty();
            }
            self.gov_window_ms = now;
            self.gov_bytes = 0;
            self.gov_max_write_ms = 0.0;
        }
        // Auto Night Ambient after 20 s of silence in Cockpit (V2+), wakes instantly on speech.
        if !app.no_ambient && app.effective_tier().wants_mel() {
            if app.sleep.state == ModelState::Sleeping && schedule.quiet(now) {
                let since = *self.quiet_since_ms.get_or_insert(now);
                if app.view == ViewMode::Cockpit && now.saturating_sub(since) >= 20_000 {
                    app.view = ViewMode::Night;
                    app.auto_night_active = true;
                    schedule.mark_input_dirty();
                }
            } else {
                self.quiet_since_ms = None;
                if app.auto_night_active && app.view == ViewMode::Night {
                    app.view = ViewMode::Cockpit;
                    app.auto_night_active = false;
                    schedule.mark_input_dirty();
                }
            }
        }
        let tier = app.effective_tier();
        tap_ctrl.tier.store(tier.index() as u8, Ordering::Relaxed);
        tap_ctrl
            .layer_stride
            .store(app.governor.layer_stride() as u8, Ordering::Relaxed);
        tap_ctrl
            .attn_layer
            .store(app.attn_layer.min(255) as u8, Ordering::Relaxed);
        let train_on = app.view == ViewMode::Train
            && app.training_enabled()
            && !quitting
            && app.state != SourceState::Reconnecting
            && !app.train_scores.is_holding_input()
            && !app.live_learn.is_holding_input();
        if !train_on
            && !quitting
            && !app.train_scores.is_holding_input()
            && !app.live_learn.is_holding_input()
        {
            if let Ok(mut bridge) = tap_ctrl.training.lock() {
                bridge.request(None);
            }
        }
        tap_ctrl.train_active.store(train_on, Ordering::Relaxed);
        tap_ctrl
            .train_view
            .store(app.view == ViewMode::Train, Ordering::Release);
        tap_ctrl
            .phonemes_enabled
            .store(app.show_phonemes, Ordering::Relaxed);
        tap_ctrl.token_confidence.store(
            app.heatmap_mode != super::heatmap::HeatMapMode::Off || app.live_learn.is_active(),
            Ordering::Relaxed,
        );
        tap_ctrl.live_learn_active.store(
            app.live_learn.is_active()
                && app.view != ViewMode::Train
                && !train_on
                && !quitting
                && app.state != SourceState::Reconnecting
                && !app.train_scores.is_holding_input()
                && !app.live_learn.is_holding_input(),
            Ordering::Relaxed,
        );
        let want_hangover = if let Some(t) = app.train.as_ref().filter(|_| train_on) {
            t.hangover_ms()
        } else {
            600
        };
        tap_ctrl.hangover_ms.store(want_hangover, Ordering::Relaxed);
        let voice_armed = app.voice.is_enabled()
            && !app.train_scores.is_holding_input()
            && !app.live_learn.is_holding_input();
        let macro_fp = app.voice.macros.lexical_fingerprint();
        if voice_armed != self.last_voice_armed || (voice_armed && macro_fp != self.last_macro_fp) {
            self.last_voice_armed = voice_armed;
            self.last_macro_fp = macro_fp;
            tap_ctrl.voice_armed.store(voice_armed, Ordering::Relaxed);
            if let Ok(mut slot) = tap_ctrl.voice_lexicon.lock() {
                *slot = if voice_armed {
                    Some(app.voice.macros.build_voice_lexical_memory())
                } else {
                    None
                };
            }
            tap_ctrl.voice_lex_epoch.fetch_add(1, Ordering::Release);
        }
        // Auto-close `[s]` Recordings Review if user navigated away from `F7 Train`.
        if app.train_scores.open && app.view != ViewMode::Train {
            app.train_scores.close_view(now, None);
        }
        let (scores_dirty, pause_cmd) = app.train_scores.tick(app.train.as_ref(), now);
        if scores_dirty {
            schedule.mark_input_dirty();
        }
        debug_assert!(
            pause_cmd.is_none(),
            "review must use acknowledged park/resume"
        );
        let ll_out = app.live_learn.tick_with_session(
            app.sleep.state != ModelState::Sleeping,
            now,
            app.train.as_mut(),
        );
        if ll_out.dirty {
            app.transcript_epoch = app.transcript_epoch.wrapping_add(1);
            schedule.mark_input_dirty();
        }
        if let Some(msg) = ll_out.toast {
            app.set_toast(msg);
        }
        debug_assert!(
            ll_out.pause_mic.is_none(),
            "snippet playback requires acknowledged park/resume"
        );
        let want_mouse = app.view == ViewMode::Train && app.train_scores.open;
        if want_mouse != self.last_mouse_capture {
            self.last_mouse_capture = want_mouse;
            terminal.set_mouse_capture(want_mouse);
        }
        if let Some(ev) = (!app.train_scores.is_holding_input()
            && !app.live_learn.is_holding_input())
        .then(|| app.voice.on_tick(now))
        .flatten()
        {
            voice_exec::execute_voice_event(&ev, app, schedule, history, terminal);
            schedule.mark_input_dirty();
        }
        if !app.train_scores.is_holding_input()
            && !app.live_learn.is_holding_input()
            && voice_exec::tick_choreography(app, now)
        {
            schedule.mark_input_dirty();
        }
        if app.snapshot_flash_until_ms.is_some_and(|until| now > until) {
            app.snapshot_flash_until_ms = None;
            schedule.mark_input_dirty();
        }
        let is_quiet = schedule.quiet(now) || app.sleep.state == ModelState::Sleeping;
        if !app.terminal_focused {
            2
        } else if app.view == ViewMode::Night {
            5
        } else if is_quiet {
            let quiet_tier = tier.idle_fps();
            if quiet_tier == 0 {
                0
            } else {
                quiet_tier.min(schedule.fps(now))
            }
        } else {
            app.governor
                .fps_cap(app.terminal_focused)
                .min(schedule.fps(now).max(tier.active_fps()))
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sample_diagnostic_json(
    start: Instant,
    resource: &ResourceView,
    app: &App,
    fft_analyses: u64,
    captured: u64,
    published_at: Option<Instant>,
    ui_timings: &UiTimings,
) -> Value {
    json!({
        "kind": "sample",
        "elapsed_s": start.elapsed().as_secs_f64(),
        "resource": resource.samples.back(),
        "energy_scope": ENERGY_SCOPE,
        "redraws": app.metrics.draws,
        "fft_analyses": fft_analyses,
        "backlog": app.metrics.backlog,
        "refinements": app.metrics.queued_refinements,
        "source_position_samples": captured,
        "source_position_s": captured as f64 / 16_000.0,
        "process_cpu_s": resource.latest().and_then(|s| s.raw.as_ref()).map(|r| r.cpu_ns as f64 * 1e-9),
        "rss_bytes": resource.latest().and_then(|s| s.raw.as_ref()).and_then(|r| r.rss_bytes),
        "package_idle_wakeups": resource.latest().and_then(|s| s.raw.as_ref()).and_then(|r| r.package_idle_wakeups),
        "interrupt_wakeups": resource.latest().and_then(|s| s.raw.as_ref()).and_then(|r| r.interrupt_wakeups),
        "source_snapshot_age_ms": published_at.map(|at| at.elapsed().as_secs_f64() * 1000.0),
        "ui_timing": ui_timings.snapshot().json(),
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn complete_diagnostic_json(
    stats: &Visual,
    complete: bool,
    failure: &Option<String>,
    remaining_refinements: usize,
    ordered: &OrderedFinals,
    app: &App,
    fft_analyses: u64,
) -> Value {
    json!({
        "kind": "complete",
        "sleep": activity(&stats.sleep, stats.samples_16k),
        "sleep_detail": sleep_detail(&stats.sleep),
        "captured_samples": stats.samples_16k,
        "routed_samples": stats.sleep.captured_samples,
        "unrouted_captured_samples": stats.samples_16k.saturating_sub(stats.sleep.captured_samples),
        "asr_forwarded_samples": stats.sleep.forwarded_samples,
        "skipped_silence_samples": stats.sleep.skipped_samples,
        "pending_samples": stats.sleep.pending_samples,
        "detector_frames": stats.sleep.earshot_frames,
        "detector_hops": stats.sleep.sentinel_hops,
        "buffer_high_water": stats.sleep.journal_high_water,
        "max_asr_backlog_samples": stats.sleep.max_backlog_samples,
        "wake_count": stats.sleep.wake_count,
        "complete": complete,
        "reason": failure,
        "audio_samples": stats.samples_16k,
        "native_input_frames": stats.input_frames,
        "packets": stats.packets,
        "live_decode_calls": stats.live_decode_calls,
        "max_backlog_frames": stats.max_backlog,
        "remaining_refinements": remaining_refinements,
        "final_segments": ordered.segments,
        "final_text_bytes": ordered.bytes,
        "redraws": app.metrics.draws,
        "fft_analyses": fft_analyses,
        "ui_timing": app.metrics.ui_timing.json(),
        "chunk_p50_ms": percentile(&stats.chunk_ms, 0.5),
        "chunk_p95_ms": percentile(&stats.chunk_ms, 0.95),
        "chunk_p99_ms": percentile(&stats.chunk_ms, 0.99),
    })
}

#[cfg(test)]
mod reconnect_tests {
    use super::*;
    use crate::tui::scheduler::PowerMode;

    fn sample_app() -> App {
        App::new(
            "Bose NC 700 HP".into(),
            "48000 Hz · 1ch · f32".into(),
            "Baseline".into(),
            "test".into(),
            PowerMode::Auto,
            false,
        )
    }

    fn mic(id: &str, name: &str, rate: u32) -> AudioFormat {
        AudioFormat {
            label: name.into(),
            sample_rate: rate,
            channels: 1,
            sample_format: "f32".into(),
            is_microphone: true,
            device_id: Some(id.into()),
        }
    }

    #[test]
    fn disconnect_and_same_mic_reconnect_restores_listening_and_clears_warning() {
        let mut app = sample_app();
        let bose = mic("coreaudio:bose", "Bose NC 700 HP", 48_000);
        app.train_device = Some(bose.device_identity());

        apply_input_disconnected(&mut app, "microphone disconnected");
        assert_eq!(app.state, SourceState::Reconnecting);
        assert!(app.warning.contains("waiting to reconnect"));

        apply_input_reconnected(&mut app, &bose, false, false, 1_000);
        assert_eq!(app.state, SourceState::Listening);
        assert!(app.warning.is_empty());
        assert!(app.train_device_changed.is_none());
        assert_eq!(app.source, "Bose NC 700 HP");
    }

    #[test]
    fn reconnect_on_changed_mic_keeps_dictation_alive_guards_training_and_allows_clean_quit() {
        let mut app = sample_app();
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().canonicalize().expect("canonical tempdir");
        let bose = mic("coreaudio:bose", "Bose NC 700 HP", 48_000);
        let builtin = mic("coreaudio:builtin", "MacBook Pro Microphone", 48_000);
        app.train_cfg.personal_dir = Some(root);
        app.train_device = Some(bose.device_identity());
        app.ensure_train_session(10);
        app.set_view(ViewMode::Train);
        assert!(app.train.is_some());

        apply_input_disconnected(&mut app, "microphone disconnected");
        apply_input_reconnected(&mut app, &builtin, true, false, 20);

        assert_eq!(app.state, SourceState::Listening);
        assert_eq!(app.view, ViewMode::Cockpit);
        assert_eq!(app.source, "MacBook Pro Microphone");
        assert!(app.train.is_none());
        assert!(!app.train_requested);
        assert!(app.train_error.is_none());
        assert!(app.train_device_changed.is_some());
        assert!(app.warning.contains("MacBook Pro Microphone"));

        // Attempting to re-arm Train on the switched device refuses without setting a fatal error.
        app.ensure_train_session(30);
        assert!(app.train.is_none());
        assert!(app.train_error.is_none());

        // Clean quit still succeeds (no false storage failure).
        assert!(app.finish_training(40).is_ok());

        // Returning to the original device clears the device-change guard.
        apply_input_reconnected(&mut app, &bose, false, true, 50);
        assert_eq!(app.state, SourceState::Paused);
        assert!(app.train_device_changed.is_none());
        assert!(app.warning.is_empty());
    }

    #[test]
    fn sleeping_live_learn_without_pending_work_does_not_force_120ms_wakeups() {
        let mut app = sample_app();
        app.live_learn.active = true;
        app.sleep.state = ModelState::Sleeping;
        let mut schedule = Scheduler::new(PowerMode::Auto, 0);
        schedule.drawn(0);
        let clock = VisualClock::default();
        assert_eq!(
            next_wait(&app, &schedule, &clock, Duration::from_secs(5), None, 5_000),
            None,
            "sleeping Live Learn with empty queues must not force 120 ms wakeups"
        );
        app.sleep.state = ModelState::Active;
        assert_eq!(
            next_wait(&app, &schedule, &clock, Duration::from_secs(5), None, 5_000),
            Some(Duration::from_millis(120))
        );
    }
}
