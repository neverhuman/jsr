//! Interactive orchestration. Reliable results never share the replaceable visual mailbox.
mod app;
mod render;
pub mod scheduler;
mod telemetry;
mod terminal;

use std::collections::{BTreeMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, never, Receiver, Sender};
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use serde_json::json;
use ultra_engine::commit::{run_commit_pcm, CommitSnapshot};
use ultra_engine::run_info;
use ultra_engine::Workspace;

use crate::args::TuiArgs;
use crate::audio::{AudioFormat, AudioPoll, AudioSource, NativeLevels};
use crate::stream::{SegAction, Segmenter};
use app::{App, SourceState, UiEvent};
use scheduler::Scheduler;
use telemetry::{SignalMeter, Spectrum};

const DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

enum Wire {
    Ui(UiEvent),
    Ready(AudioFormat),
    InputDone,
    RefinerDone,
    Failure(String),
}

#[derive(Clone, Copy)]
enum Control {
    Pause(bool),
    Stop,
    Cancel,
}

#[derive(Clone, Default)]
struct Visual {
    samples: Vec<f32>,
    native: NativeLevels,
    backlog: usize,
    max_backlog: usize,
    endpoint_ms: Option<u64>,
    chunk_ms: VecDeque<f64>,
    packets: u64,
    samples_16k: u64,
    input_frames: u64,
    meaningful: bool,
    current_id: u64,
    range: (u64, u64),
}

/// At most two accepted unresolved endpoints, independent of channel scheduling races.
struct Refinements {
    sender: Sender<(u64, CommitSnapshot)>,
    outstanding: Arc<AtomicUsize>,
}

impl Refinements {
    fn submit(&self, id: u64, snapshot: CommitSnapshot) -> Result<(), String> {
        self.outstanding
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < 2).then_some(n + 1)
            })
            .map_err(|_| {
                "refinement overloaded (one running and one queued); input stopped".to_owned()
            })?;
        if self.sender.try_send((id, snapshot)).is_err() {
            self.outstanding.fetch_sub(1, Ordering::AcqRel);
            return Err("refinement worker unavailable; input stopped".into());
        }
        Ok(())
    }
}

fn final_worker(
    events: Sender<Wire>,
    cancel: Arc<AtomicBool>,
    mut refine: impl FnMut(&CommitSnapshot) -> Result<(String, f64), String> + Send + 'static,
) -> (Refinements, thread::JoinHandle<()>) {
    let (sender, jobs) = bounded::<(u64, CommitSnapshot)>(2);
    let outstanding = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&outstanding);
    let handle = thread::spawn(move || {
        let mut poisoned = false;
        for (id, snapshot) in jobs {
            let mut result = if cancel.load(Ordering::Acquire) || poisoned {
                Err("refinement cancelled or worker failed".to_owned())
            } else {
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| refine(&snapshot))) {
                    Ok(result) => result,
                    Err(_) => {
                        poisoned = true;
                        Err("refinement worker panicked".into())
                    }
                }
            };
            if cancel.load(Ordering::Acquire) {
                result = Err("refinement cancelled".into());
            }
            let event = match result {
                Ok((text, wall_ms)) => UiEvent::Final {
                    id,
                    text: text.trim().to_owned(),
                    wall_ms,
                },
                Err(reason) => {
                    let _ = events.send(Wire::Failure(reason.clone()));
                    UiEvent::Incomplete { id, reason }
                }
            };
            let sent = events.send(Wire::Ui(event)).is_ok();
            count.fetch_sub(1, Ordering::AcqRel);
            if !sent {
                return;
            }
        }
        let _ = events.send(Wire::RefinerDone);
    });
    (
        Refinements {
            sender,
            outstanding,
        },
        handle,
    )
}

fn actions(
    actions: Vec<SegAction>,
    finals: &Refinements,
    events: &Sender<Wire>,
) -> Result<(), String> {
    for action in actions {
        match action {
            SegAction::Partial { id, text } => {
                events
                    .send(Wire::Ui(UiEvent::Partial { id, text }))
                    .map_err(|_| "UI closed")?;
            }
            SegAction::Endpoint { id, snapshot } => {
                let truncated = snapshot.pcm_truncated;
                events
                    .send(Wire::Ui(UiEvent::Endpoint {
                        id,
                        start_sample: snapshot.start_sample,
                        end_sample: snapshot.end_sample,
                        provisional: snapshot.provisional.clone(),
                        truncated,
                    }))
                    .map_err(|_| "UI closed")?;
                let reason = if truncated {
                    Some("PCM window truncated; required final text unavailable".to_owned())
                } else {
                    finals.submit(id, snapshot).err()
                };
                if let Some(reason) = reason {
                    let _ = events.send(Wire::Ui(UiEvent::Incomplete {
                        id,
                        reason: reason.clone(),
                    }));
                    return Err(reason);
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn source_worker(
    args: TuiArgs,
    mut segmenter: Segmenter,
    finals: Refinements,
    controls: Receiver<Control>,
    events: Sender<Wire>,
    visual: Arc<Mutex<Visual>>,
    notice: Sender<()>,
    cancel: Arc<AtomicBool>,
    frozen: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
) {
    let result = (|| -> Result<(), String> {
        let mut source = AudioSource::open(args.file.as_deref(), args.device.as_deref())?;
        events
            .send(Wire::Ready(source.format().clone()))
            .map_err(|_| "UI closed")?;
        let mut control = None;
        let mut stopping = false;
        let mut last_meaningful = Instant::now();
        let mut last_notice = None::<Instant>;
        loop {
            if cancel.load(Ordering::Acquire) {
                return Err("session cancelled".into());
            }
            if stop.swap(false, Ordering::AcqRel) && !stopping {
                source.stop().map_err(|e| e.to_string())?;
                stopping = true;
                events
                    .send(Wire::Ui(UiEvent::State(SourceState::Draining)))
                    .map_err(|_| "UI closed")?;
            }
            if let Some(command) = control.take().or_else(|| controls.try_recv().ok()) {
                match command {
                    Control::Pause(paused) => {
                        if stopping {
                            continue;
                        }
                        source.set_paused(paused).map_err(|e| e.to_string())?;
                        events
                            .send(Wire::Ui(UiEvent::State(if paused {
                                SourceState::Paused
                            } else {
                                SourceState::Listening
                            })))
                            .map_err(|_| "UI closed")?;
                    }
                    Control::Stop => {
                        source.stop().map_err(|e| e.to_string())?;
                        stopping = true;
                        events
                            .send(Wire::Ui(UiEvent::State(SourceState::Draining)))
                            .map_err(|_| "UI closed")?;
                    }
                    Control::Cancel => return Err("session cancelled".into()),
                }
            }
            match source.poll().map_err(|e| {
                if let Ok(mut v) = visual.lock() {
                    v.input_frames = source.input_frames();
                    v.backlog = source.backlog_frames();
                    v.max_backlog = v.max_backlog.max(v.backlog);
                }
                e.to_string()
            })? {
                AudioPoll::Packet(packet) => {
                    let meaningful = packet.native.rms > 0.005 || packet.native.peak > 0.02;
                    if meaningful {
                        last_meaningful = Instant::now();
                    }
                    let t0 = Instant::now();
                    actions(segmenter.push_actions(&packet.pcm)?, &finals, &events)?;
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if let Ok(mut v) = visual.lock() {
                        v.samples.clear();
                        v.samples
                            .extend(packet.pcm.iter().map(|&s| f32::from(s) / 32768.0));
                        v.native = packet.native;
                        v.backlog = source.backlog_frames();
                        v.max_backlog = v.max_backlog.max(v.backlog);
                        v.endpoint_ms = segmenter.endpoint_remaining_ms();
                        if v.chunk_ms.len() == 256 {
                            v.chunk_ms.pop_front();
                        }
                        v.chunk_ms.push_back(ms);
                        v.packets += 1;
                        v.samples_16k += packet.pcm.len() as u64;
                        v.input_frames = packet.input_frames;
                        v.meaningful = meaningful;
                        v.current_id = segmenter.current_id();
                        v.range = segmenter.open_range();
                    }
                    let fps = if last_meaningful.elapsed() >= Duration::from_secs(2) {
                        args.power.quiet_fps()
                    } else {
                        args.power.active_fps()
                    };
                    if !frozen.load(Ordering::Relaxed)
                        && last_notice.is_none_or(|last| {
                            last.elapsed() >= Duration::from_millis(1000_u64.div_ceil(fps))
                        })
                    {
                        let _ = notice.try_send(());
                        last_notice = Some(Instant::now());
                    }
                }
                AudioPoll::Wait(wait) => match controls.recv_timeout(wait) {
                    Ok(c) => control = Some(c),
                    Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                        return Err("session controls closed".into())
                    }
                    Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
                },
                AudioPoll::Paused => {
                    control = Some(controls.recv().map_err(|_| "session controls closed")?)
                }
                AudioPoll::Eof => {
                    actions(segmenter.finish_actions()?, &finals, &events)?;
                    break;
                }
            }
        }
        Ok(())
    })();
    if let Err(reason) = result {
        // The open interval is incomplete; never refine or publish provisional text after a gap.
        let (s0, s1) = segmenter.open_range();
        if s1 > s0 {
            let _ = events.send(Wire::Ui(UiEvent::Incomplete {
                id: segmenter.current_id(),
                reason: reason.clone(),
            }));
        }
        let _ = events.send(Wire::Failure(reason));
    }
    drop(finals);
    let _ = events.send(Wire::InputDone);
}

#[derive(Default)]
struct OrderedFinals {
    next: u64,
    waiting: BTreeMap<u64, Option<String>>,
    segments: u64,
    bytes: u64,
}

impl OrderedFinals {
    fn complete(
        &mut self,
        id: u64,
        text: Option<String>,
        output: &mut Option<File>,
    ) -> Result<(), String> {
        if id < self.next || self.waiting.contains_key(&id) {
            return Ok(());
        }
        if self.waiting.len() >= 3 {
            return Err("final-result ordering bound exceeded".into());
        }
        self.waiting.insert(id, text);
        while let Some(text) = self.waiting.remove(&self.next) {
            self.next += 1;
            if let Some(text) = text.filter(|t| !t.is_empty()) {
                self.segments += 1;
                self.bytes += text.len() as u64 + 1;
                if let Some(file) = output {
                    writeln!(file, "{text}")
                        .and_then(|()| file.flush())
                        .map_err(|e| e.to_string())?;
                }
            }
        }
        Ok(())
    }
}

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
    let (tx, mut events) = bounded(64);
    let (control_tx, controls) = bounded(8);
    let (notice_tx, mut notices) = bounded(1);
    let (keys_tx, keys) = bounded(8);
    let cancel = Arc::new(AtomicBool::new(false));
    let frozen = Arc::new(AtomicBool::new(false));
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
    let (args_copy, visual_copy, cancel_copy, frozen_copy, tx_copy) = (
        args.clone(),
        Arc::clone(&visual),
        Arc::clone(&cancel),
        Arc::clone(&frozen),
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
                notice_tx,
                cancel_copy,
                frozen_copy,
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
            if schedule.draw_due(now) {
                app.refresh_fps = schedule.fps(now);
                app.metrics.draws += 1;
                terminal
                    .terminal_mut()
                    .draw(|frame| render::draw(frame, &app))
                    .map_err(|e| e.to_string())?;
                schedule.drawn(now);
            }
            let mut wait = schedule.next_wait_ms(now).map(Duration::from_millis);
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
                            KeyCode::Char(' ') => { app.frozen = !app.frozen; frozen.store(app.frozen, Ordering::Relaxed); schedule.set_frozen(app.frozen); }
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
                        app.source = format.label.clone(); app.input_format = format!("{} Hz · {}ch · {}",format.sample_rate,format.channels,format.sample_format);
                        diagnostic(&mut diagnostics,json!({"kind":"input","sample_rate":format.sample_rate,"channels":format.channels,"format":format.sample_format,"microphone":format.is_microphone}))?;
                        schedule.mark_input_dirty();
                    }
                    Ok(Wire::InputDone) => { input_done = true; deadline.get_or_insert(Instant::now() + DRAIN_TIMEOUT); }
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
                recv(notices) -> notice => if notice.is_err() { notices=never(); } else if !app.frozen {
                    let previous=app.signal.clone();
                    let old=(app.metrics.backlog,app.metrics.endpoint_remaining_ms,(app.metrics.chunk_p50_ms*10.0).round() as u64,(app.metrics.chunk_p95_ms*10.0).round() as u64);
                    let mut analyzed=false;
                    if let Ok(v) = visual.lock() {
                        meter.update(&v.samples); app.signal = meter.snapshot();
                        app.signal.peak=v.native.peak; app.signal.rms=v.native.rms; app.signal.clipped=v.native.clipped;
                        if v.meaningful { schedule.activity(now); }
                        if app.spectrum { spectrum.push(&v.samples); }
                        if schedule.spectrum_due(now, app.spectrum) { app.push_spectrum(spectrum.analyze()); fft_analyses += 1; analyzed=true; }
                        app.metrics.backlog=v.backlog; app.metrics.endpoint_remaining_ms=v.endpoint_ms;
                        app.metrics.chunk_p50_ms=percentile(&v.chunk_ms,0.5).unwrap_or(0.0);
                        app.metrics.chunk_p95_ms=percentile(&v.chunk_ms,0.95).unwrap_or(0.0);
                        if let Some(row)=app.history.iter_mut().find(|r| r.id==v.current_id && r.phase==app::Phase::Provisional) { row.start_sample=v.range.0; row.end_sample=v.range.1; }
                    }
                    let current=(app.metrics.backlog,app.metrics.endpoint_remaining_ms,(app.metrics.chunk_p50_ms*10.0).round() as u64,(app.metrics.chunk_p95_ms*10.0).round() as u64);
                    if previous!=app.signal || old!=current || analyzed { schedule.mark_dirty(); }
                },
                recv(timer) -> _ => {}
            }
            app.metrics.queued_refinements = outstanding.load(Ordering::Acquire);
            if last_metrics.0.elapsed() >= Duration::from_secs(1)
                && !(app.frozen || app.state == SourceState::Paused)
            {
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
                        json!({"kind":"sample","elapsed_s":start.elapsed().as_secs_f64(),"process_cpu_s":metrics.cpu_s,"rss_bytes":metrics.rss_bytes,"package_idle_wakeups":metrics.package_idle_wakeups,"interrupt_wakeups":metrics.interrupt_wakeups,"redraws":app.metrics.draws,"fft_analyses":fft_analyses,"backlog":app.metrics.backlog,"refinements":app.metrics.queued_refinements}),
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
    diagnostic(
        &mut diagnostics,
        json!({"kind":"complete","complete":result.as_ref().is_ok_and(|v| *v),"reason":failure,"audio_samples":stats.samples_16k,"native_input_frames":stats.input_frames,"packets":stats.packets,"max_backlog_frames":stats.max_backlog,"remaining_refinements":outstanding.load(Ordering::Acquire),"final_segments":ordered.segments,"final_text_bytes":ordered.bytes,"redraws":app.metrics.draws,"fft_analyses":fft_analyses,"chunk_p50_ms":percentile(&stats.chunk_ms,0.5),"chunk_p95_ms":percentile(&stats.chunk_ms,0.95),"chunk_p99_ms":percentile(&stats.chunk_ms,0.99)}),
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

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot() -> CommitSnapshot {
        CommitSnapshot {
            provisional: String::new(),
            pcm: vec![0],
            pcm_truncated: false,
            start_sample: 0,
            end_sample: 1,
            forced_advances: 0,
        }
    }

    #[test]
    fn delayed_refinement_accepts_two_then_reports_overload_and_orders_empty_finals() {
        let (events_tx, events) = bounded(16);
        let (release_tx, release) = bounded(2);
        let (queue, handle) =
            final_worker(events_tx, Arc::new(AtomicBool::new(false)), move |_| {
                release.recv().expect("release");
                Ok((String::new(), 1.0))
            });
        queue.submit(0, snapshot()).expect("first");
        queue.submit(1, snapshot()).expect("second");
        assert!(queue
            .submit(2, snapshot())
            .expect_err("overload")
            .contains("overloaded"));
        release_tx.send(()).expect("release0");
        release_tx.send(()).expect("release1");
        drop(queue);
        let mut ids = Vec::new();
        while let Ok(message) = events.recv_timeout(Duration::from_secs(2)) {
            match message {
                Wire::Ui(UiEvent::Final { id, text, .. }) => {
                    assert!(text.is_empty());
                    ids.push(id);
                }
                Wire::RefinerDone => break,
                _ => {}
            }
        }
        handle.join().expect("worker");
        assert_eq!(ids, [0, 1]);
    }

    #[test]
    fn errors_and_cancel_close_each_accepted_job_once() {
        for cancelled in [false, true] {
            let (tx, rx) = bounded(16);
            let (queue, handle) = final_worker(tx, Arc::new(AtomicBool::new(cancelled)), |_| {
                Err("fake delayed error".into())
            });
            queue.submit(0, snapshot()).expect("accepted");
            drop(queue);
            handle.join().expect("worker");
            assert_eq!(
                rx.try_iter()
                    .filter(|event| matches!(event, Wire::Ui(UiEvent::Incomplete { id: 0, .. })))
                    .count(),
                1
            );
        }
    }

    #[test]
    fn ordered_output_skips_empty_and_incomplete_without_losing_later_finals() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("transcript.txt");
        let mut output = create(Some(&path)).expect("output");
        let mut ordered = OrderedFinals::default();
        ordered
            .complete(2, Some("LAST".into()), &mut output)
            .expect("later");
        ordered
            .complete(0, Some(String::new()), &mut output)
            .expect("empty");
        ordered.complete(1, None, &mut output).expect("incomplete");
        ordered
            .complete(2, Some("DUPLICATE".into()), &mut output)
            .expect("duplicate");
        assert_eq!(std::fs::read_to_string(path).expect("read"), "LAST\n");
        assert_eq!(ordered.next, 3);
    }

    #[test]
    fn cancellation_during_refinement_cannot_publish_late_text() {
        let (tx, rx) = bounded(16);
        let (started_tx, started) = bounded(1);
        let (release_tx, release) = bounded(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let (queue, handle) = final_worker(tx, Arc::clone(&cancel), move |_| {
            started_tx.send(()).expect("started");
            release.recv().expect("release");
            Ok(("LATE".into(), 1.0))
        });
        queue.submit(0, snapshot()).expect("accepted");
        started.recv().expect("running");
        cancel.store(true, Ordering::Release);
        release_tx.send(()).expect("release");
        drop(queue);
        handle.join().expect("worker");
        let messages: Vec<_> = rx.try_iter().collect();
        assert!(!messages
            .iter()
            .any(|m| matches!(m, Wire::Ui(UiEvent::Final { .. }))));
        assert_eq!(
            messages
                .iter()
                .filter(|m| matches!(m, Wire::Ui(UiEvent::Incomplete { id: 0, .. })))
                .count(),
            1
        );
    }

    #[test]
    fn panicked_refiner_closes_accepted_jobs_instead_of_hanging() {
        let (tx, rx) = bounded(16);
        let (queue, handle) = final_worker(tx, Arc::new(AtomicBool::new(false)), |_| {
            panic!("fake refiner panic")
        });
        queue.submit(0, snapshot()).expect("first");
        queue.submit(1, snapshot()).expect("second");
        drop(queue);
        handle.join().expect("caught panic");
        let messages: Vec<_> = rx.try_iter().collect();
        assert_eq!(
            messages
                .iter()
                .filter(|m| matches!(m, Wire::Ui(UiEvent::Incomplete { .. })))
                .count(),
            2
        );
        assert!(messages.iter().any(|m| matches!(m, Wire::RefinerDone)));
    }
}
