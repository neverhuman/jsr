//! Resident inference consumer and FIFO park boundary.

use super::*;
use ultra_engine::telemetry::{LayerCollector, PhaseProfile};

/// Inference owns the segmenter. The journal lock is held only while copying bounded PCM.
#[allow(clippy::too_many_arguments)]
pub(super) fn live_worker(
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
    let mut phonemes_on = tap_ctrl.phonemes_enabled.load(Ordering::Relaxed);
    let mut confidence_on = tap_ctrl.token_confidence.load(Ordering::Relaxed);
    segmenter.set_phonemes_enabled(phonemes_on);
    segmenter.set_token_confidence(confidence_on);
    let mut attn_target: Option<usize> = None;
    let mut active_hangover_ms: u32 = 600;
    let mut tapped_chunks = 0_u64;
    let mut voice_lex: Option<ultra_engine::commit::SessionLexicalMemory> = None;
    let mut voice_lex_epoch: u64 = 0;
    let mut segment_training = None;
    let mut segment_passive = false;
    let mut discontinuous = false;
    let mut previous_end = None;
    let mut early_notified = false;
    let result = (|| -> Result<(), String> {
        loop {
            if cancel.load(Ordering::Acquire) {
                return Err("session cancelled".into());
            }
            let (chunk, done, park, disconnect) = {
                let mut router = route.lock().map_err(|_| "speech journal poisoned")?;
                let chunk = router.next_chunk()?;
                (
                    chunk,
                    router.is_done(),
                    router.take_park_boundary(),
                    router.take_disconnect_boundary(),
                )
            };
            if let Some(reason) = disconnect {
                let end = route
                    .lock()
                    .map_err(|_| "speech journal poisoned")?
                    .stats()
                    .captured_samples;
                if let Some(id) = segmenter.abort_open_epoch_at(end) {
                    let _ = events.send(Wire::Ui(UiEvent::Incomplete { id, reason }));
                }
                segment_training = None;
                segment_passive = false;
                previous_end = None;
                discontinuous = false;
                early_notified = false;
                continue;
            }
            if let Some(token) = park {
                finish_boundary(
                    &mut segmenter,
                    &route,
                    &finals,
                    &events,
                    &mut segment_training,
                    discontinuous,
                    segment_passive,
                )?;
                let end = route
                    .lock()
                    .map_err(|_| "speech journal poisoned")?
                    .stats()
                    .captured_samples;
                segmenter.begin_epoch_at(end)?;
                segment_training = None;
                segment_passive = false;
                previous_end = None;
                discontinuous = false;
                early_notified = false;
                // Same FIFO as every prior endpoint. Only its consumer publishes
                // Parked after all TrainSegment results and the handle's closure.
                finals.park_fence(token)?;
                continue;
            }
            let Some(chunk) = chunk else {
                if done {
                    break;
                }
                notifications
                    .recv()
                    .map_err(|_| "speech router disconnected")?;
                continue;
            };
            if previous_end.is_some_and(|end| end != chunk.start_sample) {
                discontinuous = segmenter.speech_armed();
            }
            previous_end = Some(chunk.end_sample());
            if chunk.begin_epoch {
                segmenter.begin_epoch_at(chunk.start_sample)?;
                segment_training = None;
                segment_passive = false;
                early_notified = false;
            }
            // Refresh while only idle PCM is retained, then freeze before the decode
            // that first arms speech. Later view/rate changes cannot relabel this take.
            if !segmenter.speech_armed() {
                let retained_start = segmenter.retained_start_sample();
                let ready = tap_ctrl
                    .training
                    .lock()
                    .map_err(|_| "training bridge poisoned")?
                    .ready(retained_start, false);
                if let Some(context) = ready {
                    events
                        .send(Wire::TrainReady(context.clone()))
                        .map_err(|_| "UI closed")?;
                    tap_ctrl
                        .training
                        .lock()
                        .map_err(|_| "training bridge poisoned")?
                        .activate(context);
                }
                segment_training = tap_ctrl
                    .training
                    .lock()
                    .map_err(|_| "training bridge poisoned")?
                    .active()
                    .filter(|context| {
                        chunk.start_sample >= context.source_fence
                            && retained_start >= context.source_fence
                    });
                segment_passive = segment_training.is_none()
                    && !tap_ctrl.train_view.load(Ordering::Acquire)
                    && !tap_ctrl.train_active.load(Ordering::Acquire)
                    && tap_ctrl.live_learn_active.load(Ordering::Acquire);
            }
            // Entering a visible prompt view may revoke passive custody, never opt
            // an already-armed utterance in. This prevents mixed-mode held-out audio.
            if tap_ctrl.train_view.load(Ordering::Acquire) {
                segment_passive = false;
            }
            let segment_id = segmenter.current_id();
            let tier = tap_ctrl.tier.load(Ordering::Relaxed);
            let want_prof = tier >= 3;
            if want_prof != profiling_on {
                segmenter.set_profiling(want_prof);
                profiling_on = want_prof;
                if want_prof {
                    prev_profile = segmenter.live_profile();
                }
            }
            let want_phonemes = tap_ctrl.phonemes_enabled.load(Ordering::Relaxed);
            if want_phonemes != phonemes_on {
                segmenter.set_phonemes_enabled(want_phonemes);
                phonemes_on = want_phonemes;
            }
            let want_conf = tap_ctrl.token_confidence.load(Ordering::Relaxed);
            if want_conf != confidence_on {
                segmenter.set_token_confidence(want_conf);
                confidence_on = want_conf;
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
            if segmenter.speech_armed()
                && segment_training.is_none()
                && tap_ctrl.train_active.load(Ordering::Acquire)
                && !early_notified
            {
                let _ = events.send(Wire::TrainEarlySpeech);
                early_notified = true;
            }
            actions(
                produced,
                &finals,
                &events,
                &mut segment_training,
                discontinuous,
                segment_passive,
            )?;
            if segmenter.current_id() != segment_id {
                early_notified = false;
                discontinuous = false;
            }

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
        finish_boundary(
            &mut segmenter,
            &route,
            &finals,
            &events,
            &mut segment_training,
            discontinuous,
            segment_passive,
        )?;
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

fn finish_boundary(
    segmenter: &mut Segmenter,
    route: &Arc<Mutex<Route>>,
    finals: &Refinements,
    events: &Sender<Wire>,
    training: &mut Option<TrainingContext>,
    discontinuous: bool,
    passive: bool,
) -> Result<(), String> {
    let stats = route.lock().map_err(|_| "speech journal poisoned")?.stats();
    if stats.enabled
        && !segmenter.speech_armed()
        && segmenter.open_range().1 < stats.captured_samples
    {
        segmenter.begin_epoch_at(stats.captured_samples)?;
    }
    actions(
        segmenter.finish_actions()?,
        finals,
        events,
        training,
        discontinuous,
        passive,
    )
}
