//! Interactive orchestration. Reliable results never share the replaceable visual mailbox.
mod app;
mod cadence;
mod render;
pub mod scheduler;
mod session;
mod telemetry;
mod terminal;
mod visual;

use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{IsTerminal, Write};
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

use crate::args::TuiArgs;
use crate::stream::Segmenter;
use app::{App, SourceState, UiEvent};
use cadence::{UiTimings, VisualClock};
use scheduler::Scheduler;
use session::{final_worker, source_worker, Control, OrderedFinals, Visual, Wire};
use telemetry::{SignalMeter, Spectrum};

const DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

fn create(path: Option<&std::path::Path>) -> Result<Option<File>, String> {
    path.map(|p| {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(p)
            .map_err(|e| format!("{}: {e}; choose a new output path", p.display()))
    })
    .transpose()
}

fn diagnostic(file: &mut Option<File>, value: serde_json::Value) -> Result<(), String> {
    if let Some(file) = file {
        writeln!(file, "{value}")
            .and_then(|()| file.flush())
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn percentile(values: &VecDeque<f64>, fraction: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted: Vec<f64> = values.iter().copied().collect();
    sorted.sort_by(f64::total_cmp);
    Some(sorted[((sorted.len() - 1) as f64 * fraction).ceil() as usize])
}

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
    let dir = crate::resolve_model(args.model.as_deref())?;
    let segmenter = Segmenter::new(&dir, args.threads, false)?;
    let (engine, cfg) = segmenter.refiner(args.threads);
    let mut output = create(args.output.as_deref())?;
    let mut diagnostics = create(args.diagnostics.as_deref())?;
    diagnostic(
        &mut diagnostics,
        json!({"kind":"session", "exploratory":true, "build":run_info::build_identity(),
        "binary_sha256":run_info::exe_sha256(), "model_manifest_sha256":crate::model::sha256_file(&dir.manifest()).ok(),
        "threads":args.threads, "power":args.power.to_string(), "policy":"stream/live-model/c16-B16",
        "watts":null,"joules":null,"publishable_receipt":null}),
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
    let mut terminal = terminal::TerminalGuard::enter().map_err(|e| e.to_string())?;
    let mut renderer = render::Renderer::default();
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
    let mut last_metrics = (Instant::now(), run_info::process_metrics());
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
                            UiEvent::Final { id,text,.. } => { schedule.activity(now); ordered.complete(*id, Some(text.clone()), &mut output)?; }
                            UiEvent::Incomplete { id,.. } => ordered.complete(*id, None, &mut output)?,
                            UiEvent::Partial { .. } | UiEvent::Endpoint { .. } => schedule.activity(now),
                            UiEvent::State(state) => { schedule.set_paused(*state == SourceState::Paused); schedule.mark_input_dirty(); }
                            _ => {}
                        }
                        if app.apply(event) { schedule.mark_dirty(); }
                    }
                    Ok(Wire::Ready(format)) => {
                        source_ready = true;
                        app.source = format.label.clone(); app.input_format = format!("{} Hz · {}ch · {}",format.sample_rate,format.channels,format.sample_format);
                        diagnostic(&mut diagnostics,json!({"kind":"input","sample_rate":format.sample_rate,"channels":format.channels,"format":format.sample_format,"microphone":format.is_microphone}))?;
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
                recv(timer) -> _ => {}
            }
            app.metrics.queued_refinements = outstanding.load(Ordering::Acquire);
            if last_metrics.0.elapsed() >= Duration::from_secs(1)
                && !(app.frozen || app.state == SourceState::Paused)
            {
                app.metrics.ui_timing = ui_timings.snapshot();
                let sample = run_info::process_metrics();
                if let Some(metrics) = sample {
                    app.metrics.process_cpu_percent = last_metrics.1.map(|old| {
                        (metrics.cpu_s - old.cpu_s).max(0.0)
                            / last_metrics.0.elapsed().as_secs_f64()
                            * 100.0
                    });
                    app.metrics.rss_bytes = metrics.rss_bytes;
                    app.metrics.package_idle_wakeups = metrics.package_idle_wakeups;
                    app.metrics.interrupt_wakeups = metrics.interrupt_wakeups;
                    schedule.mark_dirty();
                    diagnostic(
                        &mut diagnostics,
                        json!({"kind":"sample","elapsed_s":start.elapsed().as_secs_f64(),"process_cpu_s":metrics.cpu_s,"rss_bytes":metrics.rss_bytes,"package_idle_wakeups":metrics.package_idle_wakeups,"interrupt_wakeups":metrics.interrupt_wakeups,"redraws":app.metrics.draws,"fft_analyses":fft_analyses,"backlog":app.metrics.backlog,"refinements":app.metrics.queued_refinements,
                            "source_position_samples":app.metrics.audio_samples,"source_position_s":app.metrics.audio_samples as f64/16_000.0,
                            "source_snapshot_age_ms":app.metrics.source_age_ms,"ui_timing":app.metrics.ui_timing.json()}),
                    )?;
                }
                last_metrics = (Instant::now(), sample);
            }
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
        json!({"kind":"complete","complete":result.as_ref().is_ok_and(|v| *v),"reason":failure,"audio_samples":stats.samples_16k,"native_input_frames":stats.input_frames,"packets":stats.packets,"live_decode_calls":stats.live_decode_calls,"max_backlog_frames":stats.max_backlog,"remaining_refinements":outstanding.load(Ordering::Acquire),"final_segments":ordered.segments,"final_text_bytes":ordered.bytes,"redraws":app.metrics.draws,"fft_analyses":fft_analyses,"ui_timing":app.metrics.ui_timing.json(),"chunk_p50_ms":percentile(&stats.chunk_ms,0.5),"chunk_p95_ms":percentile(&stats.chunk_ms,0.95),"chunk_p99_ms":percentile(&stats.chunk_ms,0.99)}),
    )?;
    if source_thread.is_finished() {
        let _ = source_thread.join();
    }
    if final_thread.is_finished() {
        let _ = final_thread.join();
    }
    drop(terminal);
    match result {
        Ok(false) => Err(failure.unwrap_or_else(|| "session incomplete".into())),
        other => other,
    }
}
