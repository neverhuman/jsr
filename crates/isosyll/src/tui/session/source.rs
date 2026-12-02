//! Independent acquisition and live-inference workers.

use super::super::visual::append_audio_window;
use super::*;
use crate::args::{AutoOff, TuiArgs};
use crate::audio::{AudioPoll, AudioSource};
use crate::sleep::Route;
use crate::stream::Segmenter;

#[path = "source_live.rs"]
mod live;
use live::live_worker;
#[path = "source_park.rs"]
mod park;
use park::SourcePark;
#[path = "source_reconnect.rs"]
mod reconnect;
use reconnect::ReconnectState;

#[allow(clippy::too_many_arguments)]
pub(in crate::tui) fn source_worker(
    args: TuiArgs,
    expected_input: Option<crate::audio::AudioFormat>,
    segmenter: Segmenter,
    finals: Refinements,
    controls: Receiver<Control>,
    events: Sender<Wire>,
    visual: Arc<Mutex<Visual>>,
    tap_ctrl: Arc<TapControl>,
    cancel: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
) {
    let route = Arc::new(Mutex::new(Route::new(args.sleep == AutoOff::Auto)));
    if let (Ok(router), Ok(mut v)) = (route.lock(), visual.lock()) {
        v.sleep = router.stats();
    }
    let (notify, notifications) = bounded(1);
    let (live_route, live_events, live_visual, live_tap, live_cancel) = (
        Arc::clone(&route),
        events.clone(),
        Arc::clone(&visual),
        Arc::clone(&tap_ctrl),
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
                live_tap,
                live_cancel,
            )
        }))
        .unwrap_or_else(|_| Err("live inference worker panicked".into()))
    });
    let result = (|| -> Result<(), String> {
        let mut source = match expected_input.as_ref() {
            Some(expected) => AudioSource::open_expected(
                args.file.as_deref(),
                args.device.as_deref(),
                Some(expected),
            )?,
            None => AudioSource::open(args.file.as_deref(), args.device.as_deref())?,
        };
        let initial_format = source.format().clone();
        let mut last_device_id = initial_format.device_id.clone();
        let explicit_device = args.device.is_some();
        events
            .send(Wire::Ready(initial_format.clone(), Instant::now()))
            .map_err(|_| "UI closed")?;
        let mut control = None;
        let mut stopping = false;
        let mut user_paused = false;
        let mut park = SourcePark::default();
        let mut reconnect = ReconnectState::default();
        reconnect.mark_connected(Instant::now());
        let mut detector_warning_shown = false;
        loop {
            if cancel.load(Ordering::Acquire) {
                return Err("session cancelled".into());
            }
            if live.is_finished() {
                return Err("live inference stopped before input completed".into());
            }
            if (park.parked() || reconnect.active()) && stop.swap(false, Ordering::AcqRel) {
                if park.parked() {
                    route
                        .lock()
                        .map_err(|_| "speech journal poisoned")?
                        .finish_parked_input()?;
                } else {
                    route
                        .lock()
                        .map_err(|_| "speech journal poisoned")?
                        .finish_disconnected_input()?;
                }
                let _ = notify.try_send(());
                break;
            }
            // A parked device owns no capture handle. No timers, model reloads,
            // or polling are needed until a real control arrives.
            if park.parked() && control.is_none() {
                control = Some(controls.recv().map_err(|_| "session controls closed")?);
            }
            let wake_start = {
                let router = route.lock().map_err(|_| "speech journal poisoned")?;
                (router.stats().state == crate::sleep::ModelState::Sleeping)
                    .then(|| router.next_wake_start())
            };
            let ready = if park.active() || reconnect.active() || stopping {
                None
            } else {
                let mut bridge = tap_ctrl
                    .training
                    .lock()
                    .map_err(|_| "training bridge poisoned")?;
                bridge.fence(source.training_fence_16k());
                // When inference is asleep no chunk can acknowledge the new prompt.
                // Its next wake resets to an epoch bounded by the real one-second
                // pre-roll, so that earliest future retained start is sufficient.
                wake_start.and_then(|start| bridge.ready(start, false))
            };
            if let Some(context) = ready {
                // Publish the reliable UI acknowledgment before inference can bind it.
                events
                    .send(Wire::TrainReady(context.clone()))
                    .map_err(|_| "UI closed")?;
                tap_ctrl
                    .training
                    .lock()
                    .map_err(|_| "training bridge poisoned")?
                    .activate(context);
            }
            if stop.swap(false, Ordering::AcqRel) && !stopping {
                if park.parked() {
                    route
                        .lock()
                        .map_err(|_| "speech journal poisoned")?
                        .finish_parked_input()?;
                    let _ = notify.try_send(());
                    break;
                }
                if reconnect.active() {
                    route
                        .lock()
                        .map_err(|_| "speech journal poisoned")?
                        .finish_disconnected_input()?;
                    let _ = notify.try_send(());
                    break;
                }
                source.stop().map_err(|e| e.to_string())?;
                stopping = true;
                park.clear();
                events
                    .send(Wire::Ui(UiEvent::State(SourceState::Draining)))
                    .map_err(|_| "UI closed")?;
            }
            let next_cmd = match control.take() {
                Some(cmd) => Some(cmd),
                None => controls.try_recv().ok(),
            };
            if let Some(command) = next_cmd {
                match command {
                    Control::Pause(paused) => {
                        if stopping || park.active() {
                            continue;
                        }
                        user_paused = paused;
                        if reconnect.active() {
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
                    Control::ReconnectNow => {
                        if reconnect.active() {
                            reconnect.retry_now(Instant::now());
                        }
                    }
                    Control::Park(token) => {
                        if reconnect.active() {
                            let can_park = route
                                .lock()
                                .map_err(|_| "speech journal poisoned")?
                                .can_reconnect();
                            if !can_park {
                                control = Some(Control::Park(token));
                                reconnect.wait_boundary(Instant::now());
                                continue;
                            }
                            match park.request(token) {
                                Ok(true) => {
                                    source.park().map_err(|e| e.to_string())?;
                                    let _ = park.drain_complete();
                                    route
                                        .lock()
                                        .map_err(|_| "speech journal poisoned")?
                                        .park_disconnected_input(token)?;
                                    reconnect.clear();
                                    let _ = notify.try_send(());
                                }
                                Ok(false) => {}
                                Err(reason) => {
                                    let _ = events.send(Wire::ResumeFailed { token, reason });
                                }
                            }
                            continue;
                        }
                        let requested = if stopping {
                            Err("input is stopping".into())
                        } else {
                            park.request(token)
                        };
                        match requested {
                            Ok(true) => source.park().map_err(|e| e.to_string())?,
                            Ok(false) => {}
                            Err(reason) => {
                                let _ = events.send(Wire::ResumeFailed { token, reason });
                            }
                        }
                    }
                    Control::Resume(token) => {
                        let resumed = (|| {
                            park.can_resume(token)?;
                            let mut router = route
                                .lock()
                                .map_err(|_| "speech journal poisoned".to_owned())?;
                            router.can_resume(token)?;
                            let format = source.resume().map_err(|e| e.to_string())?;
                            router.resume_input(token)?;
                            Ok::<_, String>(format)
                        })();
                        match resumed {
                            Ok(format) => {
                                park.clear();
                                last_device_id = format.device_id.clone();
                                user_paused = false;
                                reconnect.mark_connected(Instant::now());
                                events
                                    .send(Wire::Resumed {
                                        token,
                                        format,
                                        opened_at: Instant::now(),
                                    })
                                    .map_err(|_| "UI closed")?;
                                let _ = notify.try_send(());
                            }
                            Err(reason) => {
                                events
                                    .send(Wire::ResumeFailed { token, reason })
                                    .map_err(|_| "UI closed")?;
                            }
                        }
                    }
                    Control::Stop => {
                        if park.parked() {
                            route
                                .lock()
                                .map_err(|_| "speech journal poisoned")?
                                .finish_parked_input()?;
                            let _ = notify.try_send(());
                            break;
                        }
                        if reconnect.active() {
                            route
                                .lock()
                                .map_err(|_| "speech journal poisoned")?
                                .finish_disconnected_input()?;
                            let _ = notify.try_send(());
                            break;
                        }
                        source.stop().map_err(|e| e.to_string())?;
                        stopping = true;
                        park.clear();
                        events
                            .send(Wire::Ui(UiEvent::State(SourceState::Draining)))
                            .map_err(|_| "UI closed")?;
                    }
                    Control::Cancel => return Err("session cancelled".into()),
                }
            }
            if park.parked() {
                continue;
            }
            if reconnect.active() {
                let now = Instant::now();
                if let Some(wait) = reconnect.wait_duration(now) {
                    match controls.recv_timeout(wait) {
                        Ok(cmd) => control = Some(cmd),
                        Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                            return Err("session controls closed".into())
                        }
                        Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
                    }
                    continue;
                }
                let ready_to_reconnect = route
                    .lock()
                    .map_err(|_| "speech journal poisoned")?
                    .can_reconnect();
                if !ready_to_reconnect {
                    reconnect.wait_boundary(Instant::now());
                    continue;
                }
                let (preferred, allow_fallback) = reconnect.next_plan(
                    initial_format.device_id.as_deref(),
                    last_device_id.as_deref(),
                    explicit_device,
                );
                match source.reconnect(&preferred, allow_fallback) {
                    Ok(format) => {
                        route
                            .lock()
                            .map_err(|_| "speech journal poisoned")?
                            .reconnect_input()?;
                        if user_paused {
                            let _ = source.set_paused(true);
                        }
                        let opened_at = Instant::now();
                        last_device_id = format.device_id.clone();
                        let identity_changed =
                            format.device_identity() != initial_format.device_identity();
                        reconnect.mark_connected(opened_at);
                        events
                            .send(Wire::InputReconnected {
                                format,
                                opened_at,
                                identity_changed,
                                paused: user_paused,
                            })
                            .map_err(|_| "UI closed")?;
                        let _ = notify.try_send(());
                    }
                    Err(error) if error.is_permission_denied() => {
                        return Err(error.to_string());
                    }
                    Err(_) => {
                        reconnect.schedule_retry(Instant::now());
                    }
                }
                continue;
            }
            let poll = match source.poll() {
                Ok(poll) => poll,
                Err(error) => {
                    if let Ok(mut v) = visual.lock() {
                        v.input_frames = source.input_frames();
                        v.backlog = source.backlog_frames();
                        v.max_backlog = v.max_backlog.max(v.backlog);
                    }
                    if error.is_recoverable_disconnect() && source.is_microphone() {
                        let reason = error.to_string();
                        if stopping {
                            route
                                .lock()
                                .map_err(|_| "speech journal poisoned")?
                                .finish_input()?;
                            let _ = notify.try_send(());
                            break;
                        }
                        if park.active() {
                            source.mark_disconnected();
                            source.park().map_err(|e| e.to_string())?;
                            if let Some(token) = park.drain_complete() {
                                route
                                    .lock()
                                    .map_err(|_| "speech journal poisoned")?
                                    .park_input(token)?;
                                let _ = notify.try_send(());
                            }
                            continue;
                        }
                        source.mark_disconnected();
                        tap_ctrl
                            .training
                            .lock()
                            .map_err(|_| "training bridge poisoned")?
                            .request(None);
                        route
                            .lock()
                            .map_err(|_| "speech journal poisoned")?
                            .disconnect_input(reason.clone())?;
                        let _ = notify.try_send(());
                        reconnect.begin(Instant::now());
                        events
                            .send(Wire::InputDisconnected { reason })
                            .map_err(|_| "UI closed")?;
                        continue;
                    }
                    return Err(error.to_string());
                }
            };
            match poll {
                AudioPoll::Packet(packet) => {
                    let mut router = route.lock().map_err(|_| "speech journal poisoned")?;
                    let ingestion = router.ingest(&packet.pcm);
                    let sleep = router.stats();
                    let has_work = router.has_work();

                    if let Ok(mut v) = visual.lock() {
                        if tap_ctrl.tier.load(Ordering::Relaxed) >= 1 {
                            let start = v.samples_16k;
                            v.timeline.push_audio(
                                start,
                                &packet.pcm,
                                sleep.state != crate::sleep::ModelState::Sleeping,
                            );
                        }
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
                    if let Some(token) = park.drain_complete() {
                        route
                            .lock()
                            .map_err(|_| "speech journal poisoned")?
                            .park_input(token)?;
                        let _ = notify.try_send(());
                        continue;
                    }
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
