//! Independent acquisition and live-inference workers.

use ultra_engine::telemetry::{LayerCollector, PhaseProfile};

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
    tap_ctrl: Arc<TapControl>,
    cancel: Arc<AtomicBool>,
) -> Result<(), String> {
    let arch = segmenter.arch_summary();
    if let Ok(mut v) = visual.lock() {
        v.arch = arch.clone();
    }
    let mut collector = LayerCollector::new(arch.lower, arch.mid);
    let mut prev_profile = PhaseProfile::default();
    let mut profiling_on = false;
    let mut attn_target: Option<usize> = None;
    let mut active_hangover_ms: u32 = 600;
    let mut tapped_chunks = 0_u64;
    let mut voice_lex: Option<ultra_engine::commit::SessionLexicalMemory> = None;
    let mut voice_lex_epoch: u64 = 0;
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
            let tier = tap_ctrl.tier.load(Ordering::Relaxed);
            let want_prof = tier >= 3;
            if want_prof != profiling_on {
                segmenter.set_profiling(want_prof);
                profiling_on = want_prof;
                if want_prof {
                    prev_profile = segmenter.live_profile();
                }
            }
            let want_attn = if tier >= 4 {
                let layer = usize::from(tap_ctrl.attn_layer.load(Ordering::Relaxed));
                Some(layer.min(arch.n_blocks.saturating_sub(1)))
            } else {
                None
            };
            if want_attn != attn_target {
                segmenter.set_attention_tap(want_attn);
                attn_target = want_attn;
            }
            let want_hangover = tap_ctrl.hangover_ms.load(Ordering::Relaxed);
            if want_hangover != active_hangover_ms {
                segmenter.set_hangover_ms(want_hangover);
                active_hangover_ms = want_hangover;
            }
            let cur_lex_epoch = tap_ctrl.voice_lex_epoch.load(Ordering::Acquire);
            if cur_lex_epoch != voice_lex_epoch {
                voice_lex_epoch = cur_lex_epoch;
                voice_lex = if tap_ctrl.voice_armed.load(Ordering::Relaxed) {
                    tap_ctrl.voice_lexicon.lock().ok().and_then(|g| g.clone())
                } else {
                    None
                };
            }
            let stride = u64::from(tap_ctrl.layer_stride.load(Ordering::Relaxed));
            let do_tap = tier >= 3 && stride > 0 && tapped_chunks.is_multiple_of(stride);
            let started = Instant::now();
            let mut produced = if do_tap {
                collector.begin_chunk();
                let mut cb = |stage: usize, data: &[f32], rows: usize| {
                    collector.record(stage, data, rows);
                };
                segmenter.push_actions_tapped(&chunk.pcm, Some(&mut cb))?
            } else {
                segmenter.push_actions(&chunk.pcm)?
            };
            if let Some(ref mem) = voice_lex {
                let cands = segmenter.live_beam_text_candidates(12);
                for action in &mut produced {
                    if let SegAction::Partial { text, .. } = action {
                        *text = crate::tui::voice_macros::rerank_beam_for_voice(mem, &cands, text);
                    }
                }
            }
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
            let word_updates: Vec<_> = produced
                .iter()
                .filter_map(|action| match action {
                    crate::stream::SegAction::Partial { id, text, .. } if tier >= 2 => {
                        Some((*id, text.clone()))
                    }
                    _ => None,
                })
                .collect();
            actions(produced, &finals, &events)?;
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            let mut router = route.lock().map_err(|_| "speech journal poisoned")?;
            router.complete_chunk(
                chunk.end_sample(),
                segmenter.speech_armed(),
                segmenter.model_activity(),
            )?;
            let sleep = router.stats();
            let steps = segmenter.last_push_steps();
            let kv = if tier >= 2 {
                Some(segmenter.live_kv_occupancy())
            } else {
                None
            };
            let beam = if tier >= 2 && steps > 0 {
                let max_h = if tier >= 4 { 8 } else { 4 };
                Some(segmenter.live_beam_snapshot(max_h))
            } else {
                None
            };
            let mel_packed: Vec<Vec<f32>> = if tier >= 2 {
                let rows = segmenter.live_mel_rows();
                if rows.is_empty() {
                    Vec::new()
                } else {
                    // Pool the packet's 10 ms mel rows into one normalized [0, 1] display column.
                    let mut pooled = vec![0.0_f32; ultra_frontend::MEL_BINS];
                    for row in rows {
                        for (dst, &val) in pooled.iter_mut().zip(row) {
                            let norm = ((val + 3.5) / 7.0).clamp(0.0, 1.0);
                            *dst = dst.max(norm);
                        }
                    }
                    vec![pooled]
                }
            } else {
                Vec::new()
            };
            let flow_mel_start = segmenter
                .live_mel_center_start_sample()
                .map(|center| center.saturating_sub(80));
            let flow_mel: Vec<Vec<f32>> = if tier >= 2 {
                segmenter
                    .live_mel_rows()
                    .iter()
                    .map(|row| {
                        row.iter()
                            .map(|&v| ((v + 3.5) / 7.0).clamp(0.0, 1.0))
                            .collect()
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let phase_delta = if want_prof && steps > 0 {
                let cur = segmenter.live_profile();
                let delta = cur.delta_since(prev_profile);
                prev_profile = cur;
                Some(delta)
            } else {
                None
            };
            let attn_snap = if want_attn.is_some() && steps > 0 {
                segmenter.take_attention_snapshot()
            } else {
                None
            };
            if steps > 0 {
                tapped_chunks = tapped_chunks.wrapping_add(1);
            }
            if let Ok(mut v) = visual.lock() {
                let end = chunk.end_sample();
                // Each display bucket spans 10 ms around the actual 25 ms analysis-window center.
                let mel_start = flow_mel_start.unwrap_or(end);
                for (i, bins) in flow_mel.into_iter().enumerate() {
                    let start = mel_start + i as u64 * 160;
                    v.timeline.push_mel(start, start + 160, &bins);
                }
                for (id, text) in word_updates {
                    v.timeline.push_words(id, end, &text);
                }
                v.endpoint_ms = segmenter.endpoint_remaining_ms();
                if steps > 0 {
                    if v.chunk_ms.len() == 256 {
                        v.chunk_ms.pop_front();
                    }
                    v.chunk_ms.push_back(elapsed_ms);
                    v.live_decode_calls += steps as u64;
                }
                v.current_id = segmenter.current_id();
                v.range = segmenter.open_range();
                v.sleep = sleep;
                if let Some(kv) = kv {
                    v.kv = kv;
                }
                if let Some(beam) = beam {
                    v.beam = beam;
                }
                for col in mel_packed {
                    if v.mel_rows.len() == 32 {
                        v.mel_rows.pop_front();
                    }
                    v.mel_rows.push_back(col);
                }
                if do_tap && !collector.stats.is_empty() {
                    v.layer_stats.clone_from(&collector.stats);
                    if let Some((start, stop)) = segmenter.last_visual_source_range() {
                        v.timeline
                            .push_layers(start, stop.min(end), &collector.stats);
                    }
                }
                if let Some(delta) = phase_delta {
                    v.phase_delta = delta;
                }
                if let Some(snap) = attn_snap {
                    v.timeline.set_attention(end, snap.clone());
                    v.attention = Some(snap);
                }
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
            let next_cmd = match control.take() {
                Some(cmd) => Some(cmd),
                None => controls.try_recv().ok(),
            };
            if let Some(command) = next_cmd {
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
