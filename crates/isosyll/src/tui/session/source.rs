//! Independent acquisition and live-inference workers.

use super::super::visual::append_audio_window;
use super::*;
use crate::args::{AutoOff, TuiArgs};
use crate::audio::{AudioPoll, AudioSource};
use crate::sleep::Route;
use crate::stream::Segmenter;

/// Inference owns the segmenter. The journal lock is held only while copying bounded PCM.
#[allow(clippy::too_many_arguments)]
fn live_worker(
    mut segmenter: Segmenter,
    finals: Refinements,
    events: Sender<Wire>,
    route: Arc<Mutex<Route>>,
    notifications: Receiver<()>,
    visual: Arc<Mutex<Visual>>,
    cancel: Arc<AtomicBool>,
) -> Result<(), String> {
    let result = (|| -> Result<(), String> {
        loop {
            if cancel.load(Ordering::Acquire) {
                return Err("session cancelled".into());
            }
            let (chunk, done) = {
                let mut router = route.lock().map_err(|_| "speech journal poisoned")?;
                let chunk = router.next_chunk()?;
                (chunk, router.is_done())
            };
            let Some(chunk) = chunk else {
                if done {
                    break;
                }
                notifications
                    .recv()
                    .map_err(|_| "speech router disconnected")?;
                continue;
            };
            if chunk.begin_epoch {
                segmenter.begin_epoch_at(chunk.start_sample)?;
            }
            let started = Instant::now();
            let produced = segmenter.push_actions(&chunk.pcm)?;
            let observed_at = Instant::now();
            for action in &produced {
                if let SegAction::Partial { id, .. } = action {
                    events
                        .send(Wire::ModelPartial {
                            id: *id,
                            source_end_sample: chunk.end_sample(),
                            observed_at,
                        })
                        .map_err(|_| "UI closed")?;
                }
            }
            actions(produced, &finals, &events)?;
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            let mut router = route.lock().map_err(|_| "speech journal poisoned")?;
            router.complete_chunk(
                chunk.end_sample(),
                segmenter.speech_armed(),
                segmenter.model_activity(),
            )?;
            let sleep = router.stats();
            if let Ok(mut v) = visual.lock() {
                v.endpoint_ms = segmenter.endpoint_remaining_ms();
                if segmenter.last_push_steps() > 0 {
                    if v.chunk_ms.len() == 256 {
                        v.chunk_ms.pop_front();
                    }
                    v.chunk_ms.push_back(elapsed_ms);
                    v.live_decode_calls += segmenter.last_push_steps() as u64;
                }
                v.current_id = segmenter.current_id();
                v.range = segmenter.open_range();
                v.sleep = sleep;
            }
        }
        // A sleeping epoch has already let the 600ms endpointer close speech.
        // Do not refine its obsolete idle tail when later silence was skipped.
        let stats = route.lock().map_err(|_| "speech journal poisoned")?.stats();
        if stats.enabled
            && !segmenter.speech_armed()
            && segmenter.open_range().1 < stats.captured_samples
        {
            segmenter.begin_epoch_at(stats.captured_samples)?;
        }
        actions(segmenter.finish_actions()?, &finals, &events)?;
        Ok(())
    })();
    if let Err(reason) = &result {
        let (s0, s1) = segmenter.open_range();
        let pending = route.lock().map(|r| r.stats().pending_samples).unwrap_or(0);
        if s1 > s0 || pending > 0 {
            let _ = events.send(Wire::Ui(UiEvent::Incomplete {
                id: segmenter.current_id(),
                reason: reason.clone(),
            }));
        }
        let _ = events.send(Wire::Failure(reason.clone()));
    }
    drop(finals);
    result
}

#[allow(clippy::too_many_arguments)]
pub(in crate::tui) fn source_worker(
    args: TuiArgs,
    segmenter: Segmenter,
    finals: Refinements,
    controls: Receiver<Control>,
    events: Sender<Wire>,
    visual: Arc<Mutex<Visual>>,
    cancel: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
) {
    let route = Arc::new(Mutex::new(Route::new(args.sleep == AutoOff::Auto)));
    if let (Ok(router), Ok(mut v)) = (route.lock(), visual.lock()) {
        v.sleep = router.stats();
    }
    let (notify, notifications) = bounded(1);
    let (live_route, live_events, live_visual, live_cancel) = (
        Arc::clone(&route),
        events.clone(),
        Arc::clone(&visual),
        Arc::clone(&cancel),
    );
    let live = thread::spawn(move || {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            live_worker(
                segmenter,
                finals,
                live_events,
                live_route,
                notifications,
                live_visual,
                live_cancel,
            )
        }))
        .unwrap_or_else(|_| Err("live inference worker panicked".into()))
    });
    let result = (|| -> Result<(), String> {
        let mut source = AudioSource::open(args.file.as_deref(), args.device.as_deref())?;
        events
            .send(Wire::Ready(source.format().clone(), Instant::now()))
            .map_err(|_| "UI closed")?;
        let mut control = None;
        let mut stopping = false;
        let mut detector_warning_shown = false;
        loop {
            if cancel.load(Ordering::Acquire) {
                return Err("session cancelled".into());
            }
            if live.is_finished() {
                return Err("live inference stopped before input completed".into());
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
                    let mut router = route.lock().map_err(|_| "speech journal poisoned")?;
                    let ingestion = router.ingest(&packet.pcm);
                    let sleep = router.stats();
                    let has_work = router.has_work();

                    if let Ok(mut v) = visual.lock() {
                        append_audio_window(&mut v.samples, &packet.pcm);
                        v.published_at = Some(Instant::now());
                        v.native = packet.native;
                        v.backlog = source.backlog_frames();
                        v.max_backlog = v.max_backlog.max(v.backlog);
                        v.packets += 1;
                        v.samples_16k += packet.pcm.len() as u64;
                        v.input_frames = packet.input_frames;
                        v.meaningful = packet.native.rms > 0.005 || packet.native.peak > 0.02;
                        v.sleep = sleep.clone();
                    }
                    drop(router);
                    if has_work {
                        let _ = notify.try_send(());
                    }
                    ingestion?;
                    if let Some(warning) = sleep
                        .warning
                        .as_ref()
                        .filter(|_| sleep.detector_failed && !detector_warning_shown)
                    {
                        detector_warning_shown = true;
                        // App deduplicates unchanged warnings; audio routing stays continuous.
                        let _ = events.try_send(Wire::Ui(UiEvent::Warning(warning.clone())));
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
                    route
                        .lock()
                        .map_err(|_| "speech journal poisoned")?
                        .finish_input()?;
                    let _ = notify.try_send(());
                    break;
                }
            }
        }
        Ok(())
    })();
    if let Err(reason) = &result {
        if let Ok(mut router) = route.lock() {
            router.fail(reason.clone());
        }
        let _ = notify.try_send(());
        let _ = events.send(Wire::Failure(reason.clone()));
    }
    drop(notify);
    let live_result = live
        .join()
        .unwrap_or_else(|_| Err("live inference worker panicked".into()));
    if let Err(reason) = live_result {
        if result.is_ok() {
            let _ = events.send(Wire::Failure(reason));
        }
    }
    if let (Ok(router), Ok(mut v)) = (route.lock(), visual.lock()) {
        v.sleep = router.stats();
    }
    let _ = events.send(Wire::InputDone);
}
