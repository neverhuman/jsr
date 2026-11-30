//! Interactive orchestration. Reliable results never share the replaceable visual mailbox.
mod app;
mod cadence;
mod output;
mod render;
mod resource_state;
pub mod scheduler;
mod session;
mod telemetry;
mod terminal;
mod visual;

use std::io::IsTerminal;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, never};
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use serde_json::json;
use ultra_engine::commit::run_commit_pcm;
use ultra_engine::run_info;
use ultra_engine::Workspace;

use crate::args::{AutoOff, TuiArgs};
use crate::monitor::{HistoryLoader, HistoryRequest, Monitor, ENERGY_SCOPE};
use crate::stream::Segmenter;
use app::{App, SourceState, UiEvent};
use cadence::{UiTimings, VisualClock};
use output::{create, diagnostic, startup};
use resource_state::{
    activity, apply_resource, history_result, percentile, select_history, sleep_detail,
};
use scheduler::Scheduler;
use session::{final_worker, source_worker, Control, OrderedFinals, Visual, Wire};
use telemetry::{SignalMeter, Spectrum};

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
    let segmenter = startup(
        &mut diagnostics,
        &monitor,
        "load_model",
        Segmenter::new(&dir, args.threads, false),
    )?;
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
    app.resources = monitor.snapshot();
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
    let mut ws = Workspace::default();
    let (finals, final_thread) = final_worker(tx.clone(), Arc::clone(&cancel), move |snapshot| {
        let t0 = Instant::now();
        let text = run_commit_pcm(&engine, cfg, &snapshot.pcm, &mut ws)
            .map_err(|e| e.to_string())?
            .0;
        Ok((text, t0.elapsed().as_secs_f64() * 1000.0))
    });
    let outstanding = Arc::clone(&finals.outstanding);
    let (args_copy, visual_copy, cancel_copy, tx_copy) = (
        args.clone(),
        Arc::clone(&visual),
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
    let result = (|| -> Result<bool, String> {
        loop {
            let now = start.elapsed().as_millis() as u64;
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
            let clock_now = start.elapsed();
            let sampling = source_ready
                && !input_done
                && !app.frozen
                && !matches!(
                    app.state,
                    SourceState::Paused | SourceState::Cancelled | SourceState::Failed
                );
            if visual_clock.configure(sampling, schedule.fps(now), clock_now) {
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
                app.refresh_fps = schedule.fps(now);
                app.metrics.draws += 1;
                let render_start = start.elapsed();
                terminal
                    .terminal_mut()
                    .draw(|frame| renderer.draw(frame, &app))
                    .map_err(|e| e.to_string())?;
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
            let timer = wait.map(crossbeam_channel::after).unwrap_or_else(never);
            crossbeam_channel::select! {
                recv(keys) -> key => match key.map_err(|_| "terminal input closed")? {
                    Event::Key(key) if key.kind != KeyEventKind::Release => {
                        match key.code {
                            KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                                failure = Some("session cancelled".into()); quitting = true;
                                cancel.store(true, Ordering::Release); let _ = control_tx.try_send(Control::Cancel);
                                app.apply(UiEvent::State(SourceState::Cancelled));
                                deadline = Some(Instant::now() + DRAIN_TIMEOUT);
                            }
                            KeyCode::Char('q') => {
                                if input_done && final_done { break; }
                                if !quitting { quitting = true; deadline = Some(Instant::now() + DRAIN_TIMEOUT); stop.store(true, Ordering::Release); let _ = control_tx.try_send(Control::Stop); app.apply(UiEvent::State(SourceState::Draining)); }
                            }
                            KeyCode::Char('?') => app.help = !app.help,
                            KeyCode::Char('s') => app.spectrum = !app.spectrum,
                            KeyCode::Char('m') => {
                                app.toggle_resources();
                                if app.resource_history {
                                    let _ = history.requests.try_send(HistoryRequest::List);
                                }
                            }
                            KeyCode::Left | KeyCode::Right if app.resource_history => {
                                select_history(&mut app, &history, if key.code == KeyCode::Left { -1 } else { 1 });
                            },
                            KeyCode::Char(' ') => { app.frozen = !app.frozen; schedule.set_frozen(app.frozen); }
                            KeyCode::Char('p') if !input_done && !quitting => {
                                let paused = app.state != SourceState::Paused;
                                let _ = control_tx.try_send(Control::Pause(paused));
                                app.apply(UiEvent::State(if paused { SourceState::Paused } else { SourceState::Listening })); schedule.set_paused(paused);
                            }
                            KeyCode::PageUp => app.scroll_page(1, terminal.terminal_mut().size().map_err(|e| e.to_string())?.height as usize / 2),
                            KeyCode::PageDown => app.scroll_page(-1, terminal.terminal_mut().size().map_err(|e| e.to_string())?.height as usize / 2),
                            KeyCode::Char('g') => app.follow(),
                            _ => {}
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
                            UiEvent::Partial { .. } | UiEvent::Endpoint { .. } => schedule.activity(now),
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
                    Ok(Wire::Ready(format, opened_at)) => {
                        source_ready = true;
                        app.source = format.label.clone(); app.input_format = format!("{} Hz · {}ch · {}",format.sample_rate,format.channels,format.sample_format);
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
                    diagnostic(&mut diagnostics, json!({"kind":"sample",
                        "elapsed_s": start.elapsed().as_secs_f64(), "resource":resource.samples.back(),
                        "energy_scope":ENERGY_SCOPE,"redraws":app.metrics.draws,
                        "fft_analyses":fft_analyses,"backlog":app.metrics.backlog,
                        "refinements":app.metrics.queued_refinements,
                        "source_position_samples":captured,"source_position_s":captured as f64/16_000.0,
                        "process_cpu_s":resource.latest().and_then(|s| s.raw.as_ref()).map(|r| r.cpu_ns as f64*1e-9),
                        "rss_bytes":resource.latest().and_then(|s| s.raw.as_ref()).and_then(|r| r.rss_bytes),
                        "package_idle_wakeups":resource.latest().and_then(|s| s.raw.as_ref()).and_then(|r| r.package_idle_wakeups),
                        "interrupt_wakeups":resource.latest().and_then(|s| s.raw.as_ref()).and_then(|r| r.interrupt_wakeups),
                        "source_snapshot_age_ms":published_at.map(|at|at.elapsed().as_secs_f64()*1000.0),
                        "ui_timing":ui_timings.snapshot().json()}))?;
                },
                recv(timer) -> _ => {}
            }
            app.metrics.queued_refinements = outstanding.load(Ordering::Acquire);
        }
        Ok(failure.is_none())
    })();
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
        json!({"kind":"complete","sleep":activity(&stats.sleep, stats.samples_16k),"sleep_detail":sleep_detail(&stats.sleep),"captured_samples":stats.samples_16k,"routed_samples":stats.sleep.captured_samples,"unrouted_captured_samples":stats.samples_16k.saturating_sub(stats.sleep.captured_samples),"asr_forwarded_samples":stats.sleep.forwarded_samples,"skipped_silence_samples":stats.sleep.skipped_samples,"pending_samples":stats.sleep.pending_samples,"detector_frames":stats.sleep.earshot_frames,"detector_hops":stats.sleep.sentinel_hops,"buffer_high_water":stats.sleep.journal_high_water,"max_asr_backlog_samples":stats.sleep.max_backlog_samples,"wake_count":stats.sleep.wake_count,"complete":result.as_ref().is_ok_and(|v| *v),"reason":failure,"audio_samples":stats.samples_16k,"native_input_frames":stats.input_frames,"packets":stats.packets,"live_decode_calls":stats.live_decode_calls,"max_backlog_frames":stats.max_backlog,"remaining_refinements":outstanding.load(Ordering::Acquire),"final_segments":ordered.segments,"final_text_bytes":ordered.bytes,"redraws":app.metrics.draws,"fft_analyses":fft_analyses,"ui_timing":app.metrics.ui_timing.json(),"chunk_p50_ms":percentile(&stats.chunk_ms,0.5),"chunk_p95_ms":percentile(&stats.chunk_ms,0.95),"chunk_p99_ms":percentile(&stats.chunk_ms,0.99)}),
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
