//! Startup resources and worker ownership. The UI retains shutdown control and joins.
use super::output::{create, diagnostic, startup};
use super::session::{
    final_worker, refine_snapshot, source_worker, Control, TapControl, Visual, Wire,
};
use crate::args::{AutoOff, TuiArgs};
use crate::audio::AudioFormat;
use crate::monitor::{Monitor, ENERGY_SCOPE};
use crate::stream::Segmenter;
use crossbeam_channel::{bounded, Receiver, Sender};
use crossterm::event::{self, Event};
use serde_json::json;
use std::fs::File;
use std::io::IsTerminal;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;
use ultra_engine::{commit::CommitConfig, run_info, Engine, Workspace};

pub(super) struct Prepared {
    pub resource_start: Instant,
    pub monitor: Monitor,
    pub diagnostics: Option<File>,
    pub output: Option<File>,
    pub segmenter: Segmenter,
    pub engine: Engine,
    pub cfg: CommitConfig,
    pub expected_input: Option<AudioFormat>,
    pub model_status: String,
}

pub(super) struct Workers {
    pub events: Receiver<Wire>,
    pub control_tx: Sender<Control>,
    pub keys: Receiver<(Instant, Event)>,
    pub pending_inputs: Arc<AtomicUsize>,
    pub cancel: Arc<AtomicBool>,
    pub stop: Arc<AtomicBool>,
    pub visual: Arc<Mutex<Visual>>,
    pub tap_ctrl: Arc<TapControl>,
    pub outstanding: Arc<AtomicUsize>,
    pub source_thread: JoinHandle<()>,
    pub final_thread: JoinHandle<()>,
    pub start: Instant,
}

pub(super) fn preflight(args: &TuiArgs) -> Result<Option<bool>, String> {
    if args.list_devices {
        for device in crate::audio::list_devices()? {
            println!(
                "{}\t{}{}",
                device.id,
                device.name,
                if device.is_default { " (default)" } else { "" }
            );
        }
        return Ok(Some(true));
    }
    if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
        return Err("tui requires terminal stdin and stdout; run it in a terminal, or use `isosyll stream AUDIO` / `isosyll transcribe AUDIO` for redirected output".into());
    }
    Ok(None)
}

pub(super) fn enter_terminal(
    diagnostics: &mut Option<File>,
    monitor: &Monitor,
) -> Result<super::terminal::TerminalGuard, String> {
    startup(
        diagnostics,
        monitor,
        "enter_terminal",
        super::terminal::TerminalGuard::enter().map_err(|e| e.to_string()),
    )
}

pub(super) fn prepare(args: &TuiArgs) -> Result<Prepared, String> {
    // Collect startup/model-loading cost, independently of all display clocks.
    let resource_start = Instant::now();
    let monitor = Monitor::start(args.history == AutoOff::Auto);
    monitor.set_activity(crate::monitor::Activity {
        model_state: crate::monitor::ModelState::Waking,
        ..Default::default()
    });
    let mut diagnostics = create(args.diagnostics.as_deref())?;
    let choice = startup(
        &mut diagnostics,
        &monitor,
        "select_personal_model",
        super::startup_model::choose(args),
    )?;
    let dir = startup(
        &mut diagnostics,
        &monitor,
        "resolve_model",
        crate::resolve_model(choice.path.as_deref()).map_err(|e| e.to_string()),
    )?;
    choice.verify(&dir)?;
    let mut segmenter = startup(
        &mut diagnostics,
        &monitor,
        "load_model",
        Segmenter::new(&dir, args.threads, false),
    )?;
    segmenter.set_phonemes_enabled(args.phonemes);
    let (engine, cfg) = segmenter.refiner(args.threads);
    choice.verify(&dir)?;
    let model_status = choice.status(&dir, args);
    let output = startup(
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
        "model_selection":model_status, "personal_model_profile":choice.selected.as_ref().map(|selection| &selection.profile_id),
        "energy_scope":ENERGY_SCOPE,"sleep":format!("{:?}",args.sleep),"history":format!("{:?}",args.history),"publishable_receipt":null}),
    )?;
    Ok(Prepared {
        resource_start,
        monitor,
        diagnostics,
        output,
        segmenter,
        engine,
        cfg,
        expected_input: choice.expected_input,
        model_status,
    })
}

pub(super) fn spawn(
    args: &TuiArgs,
    segmenter: Segmenter,
    engine: Engine,
    cfg: CommitConfig,
    expected_input: Option<AudioFormat>,
    tier: u8,
    layer_stride: u8,
) -> Workers {
    let (tx, events) = bounded(64);
    let (control_tx, controls) = bounded(8);
    let (keys_tx, keys) = bounded(8);
    let pending_inputs = Arc::new(AtomicUsize::new(0));
    let cancel = Arc::new(AtomicBool::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let visual = Arc::new(Mutex::new(Visual::default()));
    let tap_ctrl = Arc::new(TapControl::new(tier, layer_stride).with_phonemes(args.phonemes));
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
                expected_input,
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
    let start = Instant::now();
    let input_receipts = Arc::clone(&pending_inputs);
    thread::spawn(move || {
        while let Ok(input) = event::read() {
            // Count receipts before timestamping/sending: a backpressured sender
            // is still pending input even when the bounded channel becomes empty.
            input_receipts.fetch_add(1, Ordering::AcqRel);
            let received_at = Instant::now();
            if keys_tx.send((received_at, input)).is_err() {
                input_receipts.fetch_sub(1, Ordering::AcqRel);
                break;
            }
        }
    });
    Workers {
        events,
        control_tx,
        keys,
        pending_inputs,
        cancel,
        stop,
        visual,
        tap_ctrl,
        outstanding,
        source_thread,
        final_thread,
        start,
    }
}
