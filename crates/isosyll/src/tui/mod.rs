//! Interactive orchestration. Reliable results never share the replaceable visual mailbox.
mod app;
mod cadence;
mod export;
mod finish;
mod fx;
pub mod heatmap;
mod input;
pub mod live_learn;
mod live_learn_runtime;
mod loop_tick;
mod output;
mod render;
mod resource_state;
mod review_runtime;
mod sanitize;
pub mod scheduler;
mod session;
mod showcase;
mod startup_model;
mod telemetry;
mod terminal;
pub mod theme;
pub mod tiers;
mod timeline;
mod train_scores;
mod training;
mod visual;
pub mod voice;
mod voice_exec;
pub mod voice_macros;
mod workers;

use crossbeam_channel::never;
use crossterm::event::{Event, KeyEventKind};
use serde_json::json;
use std::sync::atomic::Ordering;
use std::time::Instant;

use crate::args::TuiArgs;
use crate::monitor::HistoryLoader;
use app::{SourceState, UiEvent};
use cadence::{UiTimings, VisualClock};
use input::{control_for_outcome, handle_key, KeyOutcome};
use loop_tick::{
    apply_input_disconnected, apply_input_reconnected, apply_source_ready, build_app,
    dispatch_voice_events, sample_diagnostic_json, LoopHousekeeping,
};
use output::diagnostic;
use resource_state::{activity, apply_resource, history_result};
use scheduler::Scheduler;
use session::{Control, OrderedFinals, Wire};
use telemetry::{SignalMeter, Spectrum};
use tiers::ViewMode;

pub fn run(args: &TuiArgs) -> Result<bool, String> {
    if let Some(done) = workers::preflight(args)? {
        return Ok(done);
    }
    let workers::Prepared {
        resource_start,
        monitor,
        mut diagnostics,
        mut output,
        segmenter,
        engine,
        cfg,
        expected_input,
        model_status,
    } = workers::prepare(args)?;
    let mut app = build_app(args, &monitor);
    app.model = model_status;
    let mut terminal = workers::enter_terminal(&mut diagnostics, &monitor)?;
    let mut renderer = render::Renderer::default();
    let history = HistoryLoader::start();
    let mut workers = workers::spawn(
        args,
        segmenter,
        engine,
        cfg,
        expected_input,
        app.effective_tier().index() as u8,
        app.governor.layer_stride() as u8,
    );
    let start = workers.start;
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
    let mut train_prompt_was_visible = false;
    let mut review = review_runtime::ReviewCoordinator::default();
    let result = (|| -> Result<bool, String> {
        loop {
            let now = start.elapsed().as_millis() as u64;
            app.now_ms = now;
            if terminal.is_restored() {
                failure = Some("worker panicked; terminal restored".into());
                app.mark_all_incomplete("worker panicked");
                break;
            }
            if deadline.is_some_and(|d| Instant::now() >= d)
                && (!(input_done && final_done)
                    || review.session_owned_elsewhere()
                    || app.live_learn.shutdown_pending())
            {
                failure = Some(
                    "graceful stop exceeded five seconds; unfinished work is incomplete".into(),
                );
                app.mark_all_incomplete("shutdown deadline exceeded");
                workers.cancel.store(true, Ordering::Release);
                let _ = workers.control_tx.try_send(Control::Cancel);
                break;
            }
            if input_done && final_done {
                if !review.session_owned_elsewhere() && !app.live_learn.shutdown_pending() {
                    deadline = None;
                }
                if (quitting || failure.is_some())
                    && !review.session_owned_elsewhere()
                    && !app.live_learn.shutdown_pending()
                {
                    break;
                }
                if app.apply(UiEvent::State(SourceState::Finished)) {
                    schedule.mark_input_dirty();
                }
            }
            if live_learn_runtime::tick_reviews(&mut app, &mut review, &workers, quitting, now)? {
                schedule.mark_input_dirty();
            }
            let target_fps = housekeeping.tick(
                now,
                &mut app,
                &mut schedule,
                &history,
                &mut terminal,
                &workers.tap_ctrl,
                &workers.control_tx,
                &ui_timings,
                quitting,
            );
            let clock_now = start.elapsed();
            let sampling = source_ready
                && !input_done
                && !app.frozen
                && target_fps > 0
                && !matches!(
                    app.state,
                    SourceState::Paused
                        | SourceState::Reconnecting
                        | SourceState::Cancelled
                        | SourceState::Failed
                );
            if visual_clock.configure(sampling, target_fps.max(1), clock_now) {
                ui_timings.reset_phase();
            }
            let periodic_frame = if let Some(tick) = visual_clock.take_due(clock_now) {
                visual::sample_latest(
                    &mut app,
                    &workers.visual,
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
                if !app.train_scores.is_holding_input()
                    && app.view == ViewMode::Train
                    && renderer.train_prompt_drawn
                    && app.train_error.is_none()
                {
                    if let Some(train) = app.train.as_mut() {
                        train.mark_presented();
                        if !quitting {
                            workers
                                .tap_ctrl
                                .training
                                .lock()
                                .map_err(|_| "training bridge poisoned")?
                                .request(train.capture_context(0));
                        }
                    }
                } else if let Some(train) = app
                    .train
                    .as_mut()
                    .filter(|_| !app.train_scores.is_holding_input())
                {
                    if train_prompt_was_visible {
                        train.invalidate_contexts();
                    }
                    workers
                        .tap_ctrl
                        .training
                        .lock()
                        .map_err(|_| "training bridge poisoned")?
                        .request(None);
                    if app.view == ViewMode::Train
                        && !app.help
                        && !app.visual_drawer
                        && !app.train_profile_overlay
                        && app.train_error.is_none()
                    {
                        app.set_toast(
                            "ARMING · enlarge terminal until all three prompts are visible",
                        );
                    }
                }
                train_prompt_was_visible = renderer.train_prompt_drawn;
                housekeeping.gov_bytes = housekeeping.gov_bytes.saturating_add(bytes);
                housekeeping.gov_max_write_ms = housekeeping.gov_max_write_ms.max(write_ms);
                ui_timings.drawn(render_start, start.elapsed(), periodic_frame);
                schedule.drawn(start.elapsed().as_millis() as u64);
            }
            let wait = loop_tick::next_wait(
                &app,
                &schedule,
                &visual_clock,
                start.elapsed(),
                deadline,
                now,
            );
            let timer = wait.map(crossbeam_channel::after).unwrap_or_else(never);
            // Process queued input before expiration; use its original read timestamp.
            crossbeam_channel::select_biased! {
                recv(workers.keys) -> key => {
                    let (received_at, event) = key.map_err(|_| "terminal input closed")?;
                    app.now_ms = received_at.saturating_duration_since(start).as_millis() as u64;
                    match event {
                    Event::Key(key) if key.kind != KeyEventKind::Release => {
                        let outcome = handle_key(
                            key, &mut app, &mut schedule, &history, &mut terminal,
                            input_done, final_done, quitting,
                        )?;
                        match &outcome {
                            KeyOutcome::Stop => workers.stop.store(true, Ordering::Release),
                            KeyOutcome::Cancel => workers.cancel.store(true, Ordering::Release),
                            _ => {}
                        }
                        if let Some(ctrl) = control_for_outcome(&outcome) {
                            let _ = workers.control_tx.try_send(ctrl);
                        }
                        match outcome {
                            KeyOutcome::Break => break,
                            KeyOutcome::Cancel => {
                                failure = Some("session cancelled".into());
                                quitting = true;
                                workers.cancel.store(true, Ordering::Release);
                                deadline = Some(Instant::now() + finish::DRAIN_TIMEOUT);
                            }
                            KeyOutcome::Stop => {
                                quitting = true;
                                if let Some(train) = app.train.as_mut() { train.begin_drain(); }
                                workers.tap_ctrl.training.lock().map_err(|_| "training bridge poisoned")?.begin_drain();
                                deadline = Some(Instant::now() + finish::DRAIN_TIMEOUT);
                                workers.stop.store(true, Ordering::Release);
                            }
                            KeyOutcome::Continue
                            | KeyOutcome::Pause(_)
                            | KeyOutcome::ReconnectNow => {}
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
                            let _ = workers.control_tx.try_send(Control::Pause(p));
                        }
                        schedule.mark_input_dirty();
                    }
                    Event::Resize(_, _) => schedule.mark_input_dirty(),
                    _ => {}
                    }
                    app.now_ms = now;
                    if !app.train_scores.is_holding_input() && !app.live_learn.is_holding_input() && (app.view != ViewMode::Train || !app.train_requested || failure.is_some()) {
                        workers.tap_ctrl.training.lock().map_err(|_| "training bridge poisoned")?.request(None);
                    }
                    workers.pending_inputs.fetch_sub(1, Ordering::AcqRel);
                },
                recv(workers.events) -> message => {
                    let now = start.elapsed().as_millis() as u64;
                    app.now_ms = now;
                    match message {
                    Ok(Wire::Ui(event)) => {
                        if quitting && matches!(event,UiEvent::State(SourceState::Listening | SourceState::Paused | SourceState::Reconnecting)) { continue; }
                        match &event {
                            UiEvent::Final { id,text,.. } => {
                                schedule.activity(now);
                                ordered.complete(*id, Some(text.clone()), &mut output)?;
                                diagnostic(&mut diagnostics,json!({"kind":"model_final","id":id,"text_bytes":text.len()}))?;
                            }
                            UiEvent::Incomplete { id,.. } => ordered.complete(*id, None, &mut output)?,
                            UiEvent::Partial { id, text } => {
                                schedule.activity(now);
                                if app.view == ViewMode::Train && app.train_error.is_none() {
                                    if let Some(train) = app.train.as_mut() {
                                        train.on_live_partial(text);
                                    }
                                }
                                if app.voice.is_enabled() && !app.train_scores.is_holding_input() && !app.live_learn.is_holding_input() {
                                    let fired = app.voice.on_partial(*id, text, now);
                                    dispatch_voice_events(&fired, &mut app, &mut schedule, &history, &mut terminal);
                                }
                            }
                            UiEvent::Endpoint { id, provisional, .. } => {
                                schedule.activity(now);
                                if app.voice.is_enabled() && !app.train_scores.is_holding_input() && !app.live_learn.is_holding_input() {
                                    let fired = app.voice.on_endpoint(*id, provisional, now);
                                    dispatch_voice_events(&fired, &mut app, &mut schedule, &history, &mut terminal);
                                }
                            }
                            UiEvent::State(state) => { schedule.set_paused(matches!(*state, SourceState::Paused | SourceState::Reconnecting)); schedule.mark_input_dirty(); }
                            _ => {}
                        }
                        if app.apply(event) { schedule.mark_dirty(); }
                    }
                    Ok(Wire::ModelPartial { id, source_end_sample, observed_at }) => {
                        diagnostic(&mut diagnostics,json!({"kind":"model_partial","id":id,
                            "source_end_sample":source_end_sample,
                            "resource_elapsed_s":observed_at.saturating_duration_since(resource_start).as_secs_f64()}))?;
                    }
                    Ok(Wire::TrainSegment { take, text, pcm_16k }) => {
                        let received_now = start.elapsed().as_millis() as u64;
                        app.receive_training_take(take, text, pcm_16k, received_now);
                        schedule.mark_input_dirty();
                    }
                    Ok(Wire::TrainReady(context)) => {
                        if let Some(train) = app.train.as_mut().filter(|_| app.train_error.is_none()) {
                            if train.capture_context(0).is_some_and(|current| training::same_attempt(&current, &context)) {
                                train.mark_source_ready(context.source_fence);
                                schedule.mark_input_dirty();
                            }
                        }
                    }
                    Ok(Wire::TrainProcessing(context)) => {
                        if let Some(train) = app.train.as_mut().filter(|_| app.train_error.is_none()) {
                            train.mark_processing(&context);
                            schedule.mark_input_dirty();
                        }
                    }
                    Ok(Wire::TrainEarlySpeech) => {
                        if let Some(train) = app.train.as_mut().filter(|_| app.train_error.is_none()) {
                            train.invalidate_contexts();
                            train.note_early_speech();
                        }
                        schedule.mark_input_dirty();
                    }
                    Ok(Wire::Parked(token)) => {
                        if !app.live_learn.playback.parked(token) { review.parked(token); }
                        app.apply(UiEvent::State(SourceState::Paused));
                        schedule.set_paused(true);
                        schedule.mark_input_dirty();
                    }
                    Ok(Wire::Resumed { token, format, opened_at }) => {
                        if live_learn_runtime::resumed(&mut app, token) || review.resumed(&mut app, token) {
                            apply_source_ready(&mut app, args, &format, now);
                            diagnostic(&mut diagnostics,json!({"kind":"input_resumed","resource_elapsed_s":opened_at.saturating_duration_since(resource_start).as_secs_f64(),"sample_rate":format.sample_rate,"channels":format.channels,"format":format.sample_format,"microphone":format.is_microphone}))?;
                            app.apply(UiEvent::State(SourceState::Listening));
                            schedule.set_paused(false);
                            schedule.mark_input_dirty();
                        }
                    }
                    Ok(Wire::ResumeFailed { token, reason }) => {
                        if app.live_learn.playback.resume_failed(token) { app.set_toast(format!("Input remains parked: {reason} · p retries dictation")); }
                        else { review.resume_failed(&mut app, token, reason); }
                        schedule.mark_input_dirty();
                    }
                    Ok(Wire::InputDisconnected { reason }) => {
                        if !quitting {
                            workers.tap_ctrl.training.lock().map_err(|_| "training bridge poisoned")?.request(None);
                            apply_input_disconnected(&mut app, &reason);
                            schedule.set_paused(true);
                            schedule.mark_input_dirty();
                        }
                        diagnostic(&mut diagnostics,json!({"kind":"input_disconnected","resource_elapsed_s":start.elapsed().as_secs_f64(),"reason":reason}))?;
                    }
                    Ok(Wire::InputReconnected { format, opened_at, identity_changed, paused }) => {
                        if !quitting {
                            apply_input_reconnected(&mut app, &format, identity_changed, paused, now);
                            schedule.set_paused(paused);
                            schedule.mark_input_dirty();
                        }
                        diagnostic(&mut diagnostics,json!({"kind":"input_reconnected","resource_elapsed_s":opened_at.saturating_duration_since(resource_start).as_secs_f64(),"device":format.label,"sample_rate":format.sample_rate,"channels":format.channels,"format":format.sample_format,"microphone":format.is_microphone,"identity_changed":identity_changed}))?;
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
                            visual::sample_latest(&mut app, &workers.visual, &mut meter, &mut spectrum, &mut schedule,
                                now, &mut last_visual_packet, &mut fft_analyses);
                        }
                        deadline.get_or_insert(Instant::now() + finish::DRAIN_TIMEOUT);
                    }
                    Ok(Wire::RefinerDone) => final_done = true,
                    Ok(Wire::Failure(reason)) => {
                        app.cancel_training();
                        workers.tap_ctrl.training.lock().map_err(|_| "training bridge poisoned")?.request(None);
                        workers.cancel.store(true, Ordering::Release);
                        if reason.contains("panicked") { failure=Some(reason); app.mark_all_incomplete("worker panicked"); break; }
                        failure.get_or_insert(reason.clone()); quitting = true; workers.stop.store(true, Ordering::Release); let _ = workers.control_tx.try_send(Control::Stop);
                        app.apply(UiEvent::Warning(reason));
                        if app.state != SourceState::Cancelled { app.apply(UiEvent::State(SourceState::Failed)); }
                        deadline.get_or_insert(Instant::now() + finish::DRAIN_TIMEOUT); schedule.mark_input_dirty();
                    }
                    Err(_) => {
                        if !(input_done && final_done) { failure.get_or_insert("ASR worker disconnected unexpectedly".into()); quitting=true; app.mark_all_incomplete("worker disconnected"); }
                        input_done = true; final_done = true; workers.events=never();
                    }
                    }
                },
                recv(history.results) -> result => {
                    history_result(&mut app, result);
                    schedule.mark_input_dirty();
                },
                recv(resource_events) -> _ => {
                    let (sleep, captured, published_at) = workers.visual.lock().map(|v| (v.sleep.refreshed(),v.samples_16k,v.published_at)).unwrap_or_default();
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
            // A key queued before a pending deadline must be handled before any save.
            // Freeze expiration time before inspecting receipts: later input cannot
            // precede a deadline already expired at this instant.
            let commit_now = start.elapsed().as_millis() as u64;
            if workers.pending_inputs.load(Ordering::Acquire) == 0
                && failure.is_none()
                && app.tick_training_commits(commit_now)
            {
                schedule.mark_input_dirty();
            }
            if app.train_error.is_some() {
                workers
                    .tap_ctrl
                    .train_active
                    .store(false, Ordering::Release);
                workers
                    .tap_ctrl
                    .training
                    .lock()
                    .map_err(|_| "training bridge poisoned")?
                    .request(None);
            }
            app.metrics.queued_refinements = workers.outstanding.load(Ordering::Acquire);
        }
        Ok(failure.is_none())
    })();
    finish::Finalization {
        app: &mut app,
        diagnostics: &mut diagnostics,
        monitor,
        terminal,
        workers,
        ui_timings,
        ordered,
        fft_analyses,
    }
    .finish(result, failure)
}
