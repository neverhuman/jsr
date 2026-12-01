//! Interactive orchestration. Reliable results never share the replaceable visual mailbox.
mod app;
mod cadence;
mod export;
mod fx;
pub mod heatmap;
mod input;
pub mod live_learn;
mod loop_tick;
mod output;
mod render;
mod resource_state;
mod sanitize;
pub mod scheduler;
mod session;
mod showcase;
mod telemetry;
mod terminal;
pub mod theme;
pub mod tiers;
mod timeline;
mod train_scores;
mod visual;
pub mod voice;
mod voice_exec;
pub mod voice_macros;

use std::io::IsTerminal;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, never};
use crossterm::event::{self, Event, KeyEventKind};
use serde_json::json;
use ultra_engine::run_info;
use ultra_engine::Workspace;

use crate::args::{AutoOff, TuiArgs};
use crate::monitor::{HistoryLoader, Monitor, ENERGY_SCOPE};
use crate::stream::Segmenter;
use app::{SourceState, UiEvent};
use cadence::{UiTimings, VisualClock};
use input::{control_for_outcome, handle_key, KeyOutcome};
use loop_tick::{
    apply_source_ready, build_app, complete_diagnostic_json, dispatch_voice_events,
    sample_diagnostic_json, LoopHousekeeping,
};
use output::{create, diagnostic, startup};
use resource_state::{activity, apply_resource, history_result};
use scheduler::Scheduler;
use session::{
    final_worker, refine_snapshot, source_worker, Control, OrderedFinals, TapControl, Visual, Wire,
};
use telemetry::{SignalMeter, Spectrum};
use tiers::ViewMode;

const DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

pub fn run(args: &TuiArgs) -> Result<bool, String> {
    if args.list_devices {
        for device in crate::audio::list_devices()? {
            println!(
                "{}\t{}{}",
                device.id,
                device.name,
                if device.is_default { " (default)" } else { "" }
            );
        }
        return Ok(true);
    }
    if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
        return Err("tui requires terminal stdin and stdout; run it in a terminal, or use `isosyll stream AUDIO` / `isosyll transcribe AUDIO` for redirected output".into());
    }
    // Collect startup/model-loading cost, independently of all display clocks.
    let resource_start = Instant::now();
    let mut monitor = Monitor::start(args.history == AutoOff::Auto);
    monitor.set_activity(crate::monitor::Activity {
        model_state: crate::monitor::ModelState::Waking,
        ..Default::default()
    });
    let mut diagnostics = create(args.diagnostics.as_deref())?;
    let dir = startup(
        &mut diagnostics,
        &monitor,
        "resolve_model",
        crate::resolve_model(args.model.as_deref()).map_err(|e| e.to_string()),
    )?;
    let mut segmenter = startup(
        &mut diagnostics,
        &monitor,
        "load_model",
        Segmenter::new(&dir, args.threads, false),
    )?;
    segmenter.set_token_confidence(true);
    let (engine, cfg) = segmenter.refiner(args.threads);
    let mut output = startup(
        &mut diagnostics,
        &monitor,
        "create_output",
        create(args.output.as_deref()),
    )?;
    diagnostic(
        &mut diagnostics,
        json!({"kind":"session", "exploratory":true, "build":run_info::build_identity(),
        "binary_sha256":run_info::exe_sha256(), "model_manifest_sha256":crate::model::sha256_file(&dir.manifest()).ok(),
        "threads":args.threads, "power":args.power.to_string(), "policy":"stream/live-model/c16-B16",
        "energy_scope":ENERGY_SCOPE,"sleep":format!("{:?}",args.sleep),"history":format!("{:?}",args.history),"publishable_receipt":null}),
    )?;
    let mut app = build_app(args, &monitor);
    let mut terminal = startup(
        &mut diagnostics,
        &monitor,
        "enter_terminal",
        terminal::TerminalGuard::enter().map_err(|e| e.to_string()),
    )?;
    let mut renderer = render::Renderer::default();
    let history = HistoryLoader::start();
    let (tx, mut events) = bounded(64);
    let (control_tx, controls) = bounded(8);
    let (keys_tx, keys) = bounded(8);
    let cancel = Arc::new(AtomicBool::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let visual = Arc::new(Mutex::new(Visual::default()));
    let tap_ctrl = Arc::new(TapControl::new(
        app.effective_tier().index() as u8,
        app.governor.layer_stride() as u8,
    ));
    let mut ws = Workspace::default();
    let (finals, final_thread) = final_worker(
        tx.clone(),
        Arc::clone(&cancel),
        Arc::clone(&tap_ctrl),
        move |snapshot| refine_snapshot(&engine, cfg, snapshot, &mut ws),
    );
    let outstanding = Arc::clone(&finals.outstanding);
    let (args_copy, visual_copy, tap_copy, cancel_copy, tx_copy) = (
        args.clone(),
        Arc::clone(&visual),
        Arc::clone(&tap_ctrl),
        Arc::clone(&cancel),
        tx.clone(),
    );
    let stop_copy = Arc::clone(&stop);
    let panic_events = tx.clone();
    let source_thread = thread::spawn(move || {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            source_worker(
                args_copy,
                segmenter,
                finals,
                controls,
                tx_copy,
                visual_copy,
                tap_copy,
                cancel_copy,
                stop_copy,
            )
        }));
        if result.is_err() {
            let _ = panic_events.send(Wire::Failure("source worker panicked".into()));
        }
    });
    drop(tx);
    // Blocking OS input; no polling timer. The process exits after the session, so a
    // thread blocked in read does not delay shutdown or terminal restoration.
    thread::spawn(move || {
        while let Ok(input) = event::read() {
            if keys_tx.send(input).is_err() {
                break;
            }
        }
    });
    let start = Instant::now();
    let mut schedule = Scheduler::new(args.power, 0);
    let mut meter = SignalMeter::new();
    let mut spectrum = Spectrum::new();
    let mut ordered = OrderedFinals::default();
    let (mut input_done, mut final_done, mut quitting) = (false, false, false);
    let mut failure = None::<String>;
    let mut deadline = None::<Instant>;
    let resource_events = monitor.notifications.clone();
    let mut fft_analyses = 0_u64;
    let mut source_ready = false;
    let mut last_visual_packet = 0_u64;
    let mut visual_clock = VisualClock::default();
    let mut ui_timings = UiTimings::new();
    let mut housekeeping = LoopHousekeeping::new();
    let result = (|| -> Result<bool, String> {
        loop {
            let now = start.elapsed().as_millis() as u64;
            app.now_ms = now;
            if terminal.is_restored() {
                failure = Some("worker panicked; terminal restored".into());
                app.mark_all_incomplete("worker panicked");
                break;
            }
            if deadline.is_some_and(|d| Instant::now() >= d) && !(input_done && final_done) {
                failure = Some(
                    "graceful stop exceeded five seconds; unfinished work is incomplete".into(),
                );
                app.mark_all_incomplete("shutdown deadline exceeded");
                cancel.store(true, Ordering::Release);
                let _ = control_tx.try_send(Control::Cancel);
                break;
            }
            if input_done && final_done {
                deadline = None;
                if quitting || failure.is_some() {
                    break;
                }
                if app.apply(UiEvent::State(SourceState::Finished)) {
                    schedule.mark_input_dirty();
                }
            }
            let target_fps = housekeeping.tick(
                now,
                &mut app,
                &mut schedule,
                &history,
                &mut terminal,
                &tap_ctrl,
                &control_tx,
                &ui_timings,
            );
            let clock_now = start.elapsed();
            let sampling = source_ready
                && !input_done
                && !app.frozen
                && target_fps > 0
                && !matches!(
                    app.state,
                    SourceState::Paused | SourceState::Cancelled | SourceState::Failed
                );
            if visual_clock.configure(sampling, target_fps.max(1), clock_now) {
                ui_timings.reset_phase();
            }
            let periodic_frame = if let Some(tick) = visual_clock.take_due(clock_now) {
                visual::sample_latest(
                    &mut app,
                    &visual,
                    &mut meter,
                    &mut spectrum,
                    &mut schedule,
                    now,
                    &mut last_visual_packet,
                    &mut fft_analyses,
                );
                ui_timings.sampled(tick);
                schedule.mark_sample_dirty();
                true
            } else {
                false
            };
            if schedule.draw_due(now) {
                app.refresh_fps = target_fps;
                app.metrics.draws += 1;
                let render_start = start.elapsed();
                let (bytes, write_ms) = terminal
                    .draw_synchronized(|frame| renderer.draw(frame, &app))
                    .map_err(|e| e.to_string())?;
                if app.view == ViewMode::Train {
                    if let Some(train) = app.train.as_mut() {
                        train.mark_presented();
                    }
                }
                housekeeping.gov_bytes = housekeeping.gov_bytes.saturating_add(bytes);
                housekeeping.gov_max_write_ms = housekeeping.gov_max_write_ms.max(write_ms);
                ui_timings.drawn(render_start, start.elapsed(), periodic_frame);
                schedule.drawn(start.elapsed().as_millis() as u64);
            }
            let mut wait = schedule.next_wait_ms(now).map(Duration::from_millis);
            if let Some(sample_wait) = visual_clock.wait(start.elapsed()) {
                wait = Some(wait.map_or(sample_wait, |render_wait| render_wait.min(sample_wait)));
            }
            if let Some(d) = deadline {
                let left = d.saturating_duration_since(Instant::now());
                wait = Some(wait.map_or(left, |v| v.min(left)));
            }
            // Keep smooth ~8 Hz ticks while undo grace saves, voice prefix holds, choreography, or flash are active.
            if app
                .train
                .as_ref()
                .is_some_and(|t| !t.pending_saves().is_empty())
                || app.train_scores.open
                || app.train_scores.resume_mic_at_ms.is_some()
                || app.live_learn.is_active()
                || app.live_learn.has_pending_mic_resume()
                || app.voice.has_pending_prefix()
                || app.voice_choreo.is_active()
                || app.snapshot_flash_until_ms.is_some()
            {
                let grace_tick = Duration::from_millis(120);
                wait = Some(wait.map_or(grace_tick, |v| v.min(grace_tick)));
            }
            let timer = wait.map(crossbeam_channel::after).unwrap_or_else(never);
            crossbeam_channel::select! {
                recv(keys) -> key => match key.map_err(|_| "terminal input closed")? {
                    Event::Key(key) if key.kind != KeyEventKind::Release => {
                        let outcome = handle_key(
                            key, &mut app, &mut schedule, &history, &mut terminal,
                            input_done, final_done, quitting,
                        )?;
                        if let Some(ctrl) = control_for_outcome(&outcome) {
                            let _ = control_tx.try_send(ctrl);
                        }
                        match outcome {
                            KeyOutcome::Break => break,
                            KeyOutcome::Cancel => {
                                failure = Some("session cancelled".into());
                                quitting = true;
                                cancel.store(true, Ordering::Release);
                                deadline = Some(Instant::now() + DRAIN_TIMEOUT);
                            }
                            KeyOutcome::Stop => {
                                quitting = true;
                                deadline = Some(Instant::now() + DRAIN_TIMEOUT);
                                stop.store(true, Ordering::Release);
                            }
                            KeyOutcome::Continue | KeyOutcome::Pause(_) => {}
                        }
                        schedule.mark_input_dirty();
                    }
                    Event::FocusGained => {
                        app.terminal_focused = true;
                        schedule.mark_input_dirty();
                    }
                    Event::FocusLost => {
                        app.terminal_focused = false;
                        schedule.mark_input_dirty();
                    }
                    Event::Mouse(mouse) if app.view == ViewMode::Train && app.train_scores.open => {
                        if let Some(p) = train_scores::dispatch_mouse(&mut app, mouse) {
                            let _ = control_tx.try_send(Control::Pause(p));
                        }
                        schedule.mark_input_dirty();
                    }
                    Event::Resize(_, _) => schedule.mark_input_dirty(),
                    _ => {}
                },
                recv(events) -> message => match message {
                    Ok(Wire::Ui(event)) => {
                        if quitting && matches!(event,UiEvent::State(SourceState::Listening | SourceState::Paused)) { continue; }
                        match &event {
                            UiEvent::Final { id,text,.. } => {
                                schedule.activity(now);
                                ordered.complete(*id, Some(text.clone()), &mut output)?;
                                diagnostic(&mut diagnostics,json!({"kind":"model_final","id":id,"text_bytes":text.len()}))?;
                            }
                            UiEvent::Incomplete { id,.. } => ordered.complete(*id, None, &mut output)?,
                            UiEvent::Partial { id, text } => {
                                schedule.activity(now);
                                if app.view == ViewMode::Train {
                                    if let Some(train) = app.train.as_mut() {
                                        train.on_live_partial(text);
                                    }
                                }
                                if app.voice.is_enabled() {
                                    let fired = app.voice.on_partial(*id, text, now);
                                    dispatch_voice_events(&fired, &mut app, &mut schedule, &history, &mut terminal);
                                }
                            }
                            UiEvent::Endpoint { id, provisional, .. } => {
                                schedule.activity(now);
                                if app.voice.is_enabled() {
                                    let fired = app.voice.on_endpoint(*id, provisional, now);
                                    dispatch_voice_events(&fired, &mut app, &mut schedule, &history, &mut terminal);
                                }
                            }
                            UiEvent::State(state) => { schedule.set_paused(*state == SourceState::Paused); schedule.mark_input_dirty(); }
                            _ => {}
                        }
                        if app.apply(event) { schedule.mark_dirty(); }
                    }
                    Ok(Wire::ModelPartial { id, source_end_sample, observed_at }) => {
                        diagnostic(&mut diagnostics,json!({"kind":"model_partial","id":id,
                            "source_end_sample":source_end_sample,
                            "resource_elapsed_s":observed_at.saturating_duration_since(resource_start).as_secs_f64()}))?;
                    }
                    Ok(Wire::TrainSegment { text, pcm_16k }) => {
                        if app.view == ViewMode::Train {
                            if let Some(train) = app.train.as_mut() {
                                if let Err(e) = train.on_segment_complete(&text, pcm_16k, now) {
                                    app.set_toast(format!("Self-Train error: {e}"));
                                }
                                schedule.mark_input_dirty();
                            }
                        }
                    }
                    Ok(Wire::LiveLearnClip { segment_id, start_sample, end_sample, text, words, pcm_16k }) => {
                        let out = app.live_learn.on_live_clip(segment_id, start_sample, end_sample, &text, &words, &pcm_16k, now);
                        if out.dirty { app.transcript_epoch = app.transcript_epoch.wrapping_add(1); schedule.mark_input_dirty(); }
                        if let Some(msg) = out.toast { app.set_toast(msg); }
                    }
                    Ok(Wire::Ready(format, opened_at)) => {
                        source_ready = true;
                        apply_source_ready(&mut app, args, &format, now);
                        diagnostic(&mut diagnostics,json!({"kind":"input","resource_elapsed_s":opened_at.saturating_duration_since(resource_start).as_secs_f64(),"sample_rate":format.sample_rate,"channels":format.channels,"format":format.sample_format,"microphone":format.is_microphone}))?;
                        schedule.mark_input_dirty();
                    }
                    Ok(Wire::InputDone) => {
                        input_done = true;
                        if !app.frozen {
                            visual::sample_latest(&mut app, &visual, &mut meter, &mut spectrum, &mut schedule,
                                now, &mut last_visual_packet, &mut fft_analyses);
                        }
                        deadline.get_or_insert(Instant::now() + DRAIN_TIMEOUT);
                    }
                    Ok(Wire::RefinerDone) => final_done = true,
                    Ok(Wire::Failure(reason)) => {
                        if reason.contains("panicked") { failure=Some(reason); app.mark_all_incomplete("worker panicked"); break; }
                        failure.get_or_insert(reason.clone()); quitting = true; stop.store(true, Ordering::Release); let _ = control_tx.try_send(Control::Stop);
                        app.apply(UiEvent::Warning(reason));
                        if app.state != SourceState::Cancelled { app.apply(UiEvent::State(SourceState::Failed)); }
                        deadline.get_or_insert(Instant::now() + DRAIN_TIMEOUT); schedule.mark_input_dirty();
                    }
                    Err(_) => {
                        if !(input_done && final_done) { failure.get_or_insert("ASR worker disconnected unexpectedly".into()); quitting=true; app.mark_all_incomplete("worker disconnected"); }
                        input_done = true; final_done = true; events=never();
                    }
                },
                recv(history.results) -> result => {
                    history_result(&mut app, result);
                    schedule.mark_input_dirty();
                },
                recv(resource_events) -> _ => {
                    let (sleep, captured, published_at) = visual.lock().map(|v| (v.sleep.refreshed(),v.samples_16k,v.published_at)).unwrap_or_default();
                    monitor.set_activity(activity(&sleep, captured));
                    let resource = monitor.snapshot();
                    if apply_resource(&mut app, &resource, sleep, ui_timings.snapshot()) {
                        schedule.mark_input_dirty();
                    }
                    diagnostic(
                        &mut diagnostics,
                        sample_diagnostic_json(
                            start,
                            &resource,
                            &app,
                            fft_analyses,
                            captured,
                            published_at,
                            &ui_timings,
                        ),
                    )?;
                },
                recv(timer) -> _ => {}
            }
            app.metrics.queued_refinements = outstanding.load(Ordering::Acquire);
        }
        Ok(failure.is_none())
    })();
    // Flush any remaining default-save pending takes cleanly before shutdown.
    if let Some(train) = app.train.as_mut() {
        let now = start.elapsed().as_millis() as u64;
        let _ = train.flush_pending(now);
    }
    app.live_learn.shutdown();
    // Every error path also cancels acquisition; no source survives terminal cleanup.
    cancel.store(true, Ordering::Release);
    if !result.as_ref().is_ok_and(|ok| *ok) {
        app.mark_all_incomplete("session incomplete");
    }
    let _ = control_tx.try_send(Control::Cancel);
    let stats = visual.lock().map(|v| v.clone()).unwrap_or_default();
    app.metrics.ui_timing = ui_timings.snapshot();
    diagnostic(
        &mut diagnostics,
        complete_diagnostic_json(
            &stats,
            result.as_ref().is_ok_and(|v| *v),
            &failure,
            outstanding.load(Ordering::Acquire),
            &ordered,
            &app,
            fft_analyses,
        ),
    )?;
    if source_thread.is_finished() {
        let _ = source_thread.join();
    }
    if final_thread.is_finished() {
        let _ = final_thread.join();
    }
    drop(terminal);
    monitor.set_activity(activity(&stats.sleep, stats.samples_16k));
    monitor.set_complete(result.as_ref().is_ok_and(|v| *v));
    let resources = monitor.finish();
    diagnostic(
        &mut diagnostics,
        json!({"kind":"resource_complete","energy_scope":ENERGY_SCOPE,"resources":resources}),
    )?;
    match result {
        Ok(false) => Err(failure.unwrap_or_else(|| "session incomplete".into())),
        other => other,
    }
}
