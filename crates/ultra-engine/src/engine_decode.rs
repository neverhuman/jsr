//! Streaming/tapped decode, commit projection replay, beam snapshots, and CTC log-probs for `Engine`.

use super::{CommitProjection, DecodeProgress, Engine, EngineStream, Workspace};
use crate::decoder::{greedy_chunk, DecState};
use crate::encoder::{encode_chunk, ChunkJob, EncState, Tap};
use crate::EngineError;

impl Engine {
    /// Run one chunk for every ready stream in `streams` (one batched weight pass per
    /// layer). Returns how many streams advanced.
    pub fn decode(
        &self,
        streams: &mut [&mut EngineStream],
        ws: &mut Workspace,
    ) -> Result<usize, EngineError> {
        self.decode_tapped(streams, ws, None)
    }

    /// [`Engine::decode`] with an optional per-layer tap (parity tests).
    pub fn decode_tapped(
        &self,
        streams: &mut [&mut EngineStream],
        ws: &mut Workspace,
        tap: Option<Tap<'_>>,
    ) -> Result<usize, EngineError> {
        let a = &self.model.arch;
        let per = |n: usize| (4 * n + 3) * a.n_mels;
        ws.ready.clear();
        let mut total = 0;
        if streams.iter().any(|s| s.failed) {
            return Err(EngineError::Lifecycle(
                "a stream in the batch has failed".into(),
            ));
        }
        for (i, s) in streams.iter().enumerate() {
            if let Some((t0, t1)) = self.next_chunk(s) {
                ws.ready.push((i, t1 - t0));
                total += per(t1 - t0);
            }
        }
        if ws.ready.is_empty() {
            return Ok(0);
        }
        if ws.feats.len() < total {
            ws.feats.resize(total, 0.0);
        }
        let mut off = 0;
        for &(i, n) in &ws.ready {
            let s = &mut *streams[i];
            let t0 = s.enc.t;
            s.ring
                .extract_chunk_into(t0, n, &mut ws.feats[off..off + per(n)]);
            off += per(n);
        }
        // Split the borrowed streams into encoder and decoder halves, in ready order.
        let mut encs: Vec<(&mut EncState, &mut DecState)> = Vec::with_capacity(ws.ready.len());
        {
            let mut it = streams.iter_mut().enumerate();
            for &(i, _) in &ws.ready {
                for (k, s) in it.by_ref() {
                    if k == i {
                        let s: &mut EngineStream = s;
                        encs.push((&mut s.enc, &mut s.dec));
                        break;
                    }
                }
            }
        }
        ws.ns.clear();
        ws.ns.extend(ws.ready.iter().map(|&(_, n)| n));
        let mut decs: Vec<&mut DecState> = Vec::with_capacity(encs.len());
        let mut jobs: Vec<ChunkJob<'_>> = Vec::with_capacity(encs.len());
        let mut off = 0;
        for ((enc, dec), &n) in encs.into_iter().zip(&ws.ns) {
            jobs.push(ChunkJob {
                state: enc,
                feats: &ws.feats[off..off + per(n)],
                n,
            });
            decs.push(dec);
            off += per(n);
        }
        ws.enc.q.act7 = self.act7;
        ws.dec.q.act7 = self.act7;
        ws.dec.track_confidence = self.track_confidence;
        let split = self.pool.clone().map(|p| (p, self.model.clone()));
        ws.enc.q.split = split.clone();
        ws.dec.q.split = split;
        ws.prev_tok_lens.clear();
        ws.prev_tok_lens.extend(decs.iter().map(|d| d.tokens.len()));
        ws.hyp_changed.clear();
        ws.hyp_changed.resize(decs.len(), false);
        let m = &self.model;
        let result = encode_chunk(
            m,
            self.isa,
            self.precision,
            &mut jobs,
            &mut ws.enc,
            &mut ws.enc_out,
            tap,
        )
        .and_then(|_| {
            if self.phonemes_enabled {
                if let Some(ph) = &m.phone_head {
                    let d = m.arch.d;
                    let enc_x = ws.enc.last_enc_x();
                    let mut row_off = 0usize;
                    for (dec, &n) in decs.iter_mut().zip(&ws.ns) {
                        let slice = &enc_x[row_off * d..(row_off + n) * d];
                        ph.step_chunk(self.isa, slice, n, &mut dec.phone_state);
                        row_off += n;
                    }
                }
            }
            if self.uses_beam_state() {
                let mut bs: Vec<&mut crate::beam::BeamState> = decs
                    .iter_mut()
                    .map(|d| d.beam.get_or_insert_with(|| crate::beam::BeamState::new(m)))
                    .collect();
                let lm_ref = self.lm.as_ref().map(|(l, c)| (l.as_ref(), *c));
                crate::beam::beam_chunk_with_lm_and_bias(
                    m,
                    self.isa,
                    self.precision,
                    self.beam,
                    self.beam_max_symbols,
                    self.beam_margin,
                    lm_ref,
                    self.context_bias.as_deref(),
                    &mut bs,
                    &ws.ns,
                    &ws.enc_out,
                    &mut ws.dec,
                )?;
                for (d, changed) in decs.iter_mut().zip(&mut ws.hyp_changed) {
                    if let Some(b) = &d.beam {
                        let best_hyp = b.best_hyp();
                        let best = &best_hyp.tokens;
                        if d.tokens != *best {
                            d.tokens.clone_from(best);
                            *changed = true;
                        }
                        if self.track_confidence {
                            d.token_p_q16.clone_from(&best_hyp.token_p_q16);
                        }
                        d.last_non_blank_step = b.last_non_blank_step;
                    }
                }
                Ok(())
            } else {
                greedy_chunk(
                    m,
                    self.isa,
                    self.precision,
                    &mut decs,
                    &ws.ns,
                    &ws.enc_out,
                    &mut ws.dec,
                )?;
                for ((d, &prev_len), changed) in
                    decs.iter().zip(&ws.prev_tok_lens).zip(&mut ws.hyp_changed)
                {
                    *changed = d.tokens.len() != prev_len;
                }
                Ok(())
            }
        });
        drop(jobs);
        drop(decs);
        if let Err(e) = result {
            // Features were consumed and caches may have advanced: these streams are terminal.
            for &(i, _) in &ws.ready {
                streams[i].failed = true;
            }
            return Err(e);
        }
        for ((&(i, n), &prev_len), &changed) in
            ws.ready.iter().zip(&ws.prev_tok_lens).zip(&ws.hyp_changed)
        {
            let s = &mut *streams[i];
            s.last_progress = DecodeProgress {
                frames_advanced: n,
                emitted_new_tokens: s.dec.tokens.len() > prev_len,
                hypothesis_changed: changed,
                non_blank_step: s.dec.last_non_blank_step,
            };
        }
        if self.endpoint_reset_ms > 0 {
            let threshold_ms = self.endpoint_reset_ms as usize;
            let replay_target_frames = if self.endpoint_replay_ms > 0 {
                ((self.endpoint_replay_ms as usize) / 40 / self.chunk) * self.chunk
            } else {
                0
            };
            let periodic = self.endpoint_replay_ms > 0;
            for &(i, n) in &ws.ready {
                let s = &mut *streams[i];
                if s.last_progress.has_activity() {
                    s.blank_frames = 0;
                    s.reset_armed = true;
                } else if periodic || s.reset_armed {
                    s.blank_frames += n;
                    if s.blank_frames * 40 >= threshold_ms && s.enc.kv_len > 0 {
                        let saved_t = s.enc.t;
                        let r_frames = if periodic && replay_target_frames > 0 {
                            let avail = s.blank_frames.min(saved_t);
                            (replay_target_frames.min(avail) / self.chunk) * self.chunk
                        } else {
                            0
                        };
                        s.enc.reset_caches();
                        s.dec.reset_context(m);
                        if r_frames > 0 {
                            s.enc.t = saved_t - r_frames;
                            s.enc.rope_origin = s.enc.t;
                            let mut rem = r_frames;
                            let step_c = self.chunk;
                            let mut tmp_feats = vec![0.0f32; (4 * step_c + 3) * a.n_mels];
                            let mut tmp_out = Vec::new();
                            while rem > 0 {
                                let cur_n = rem.min(step_c);
                                let f_len = (4 * cur_n + 3) * a.n_mels;
                                s.extract_replay_chunk_into(
                                    s.enc.t,
                                    cur_n,
                                    &mut tmp_feats[..f_len],
                                );
                                let mut rjobs = [ChunkJob {
                                    state: &mut s.enc,
                                    feats: &tmp_feats[..f_len],
                                    n: cur_n,
                                }];
                                encode_chunk(
                                    m,
                                    self.isa,
                                    self.precision,
                                    &mut rjobs,
                                    &mut ws.enc,
                                    &mut tmp_out,
                                    None,
                                )?;
                                rem -= cur_n;
                            }
                            debug_assert_eq!(s.enc.t, saved_t);
                        }
                        s.blank_frames = 0;
                        s.reset_armed = false;
                        s.endpoint_resets += 1;
                    }
                }
            }
        }
        Ok(ws.ns.len())
    }

    /// Empty encoder-projection cache for [`Self::cache_commit_projection`].
    pub(crate) fn commit_projection(&self) -> CommitProjection {
        CommitProjection::default()
    }

    /// Append the joiner-projected encoder rows of the single stream just decoded to `cache`.
    pub(crate) fn cache_commit_projection(&self, ws: &Workspace, cache: &mut CommitProjection) {
        debug_assert_eq!(ws.ns.len(), 1);
        let n = ws.ns[0];
        cache
            .frames
            .extend_from_slice(&ws.enc_out[..n * self.model.arch.joiner]);
        cache.steps.push(n);
    }

    /// Re-run beam search over a cached projection with this engine's beam settings, replacing
    /// the stream's hypotheses. The encoder does not run again.
    pub(crate) fn replay_commit_projection(
        &self,
        stream: &mut EngineStream,
        cache: &CommitProjection,
        ws: &mut Workspace,
    ) -> Result<(), EngineError> {
        let mut beam = crate::beam::BeamState::new(&self.model);
        let lm = self.lm.as_ref().map(|(lm, cfg)| (lm.as_ref(), *cfg));
        ws.dec.track_confidence = self.track_confidence;
        let mut offset = 0;
        for &n in &cache.steps {
            let end = offset + n * self.model.arch.joiner;
            crate::beam::beam_chunk_with_lm_and_bias(
                &self.model,
                self.isa,
                self.precision,
                self.beam,
                self.beam_max_symbols,
                self.beam_margin,
                lm,
                self.context_bias.as_deref(),
                &mut [&mut beam],
                &[n],
                &cache.frames[offset..end],
                &mut ws.dec,
            )?;
            offset = end;
        }
        debug_assert_eq!(offset, cache.frames.len());
        let best_hyp = beam.best_hyp();
        stream.dec.tokens.clone_from(&best_hyp.tokens);
        if self.track_confidence {
            stream.dec.token_p_q16.clone_from(&best_hyp.token_p_q16);
        }
        stream.dec.beam = Some(beam);
        Ok(())
    }

    /// Detokenised transcript so far.
    pub fn text(&self, s: &EngineStream) -> String {
        self.text_from(s, 0)
    }

    /// True acoustic ARPAbet phonemes emitted so far (empty when no `phone_head.safetensors` is loaded).
    pub fn phones(&self, s: &EngineStream) -> String {
        match &self.model.phone_head {
            Some(ph) => ph.format_emissions(&s.dec.phone_state.emissions),
            None => String::new(),
        }
    }

    /// Raw acoustic phoneme emissions with frame timestamps and softmax confidences.
    pub fn phone_emissions<'a>(
        &self,
        s: &'a EngineStream,
    ) -> &'a [crate::phone_head::PhoneEmission] {
        &s.dec.phone_state.emissions
    }

    /// Dynamic topology summary derived directly from `Model.arch`.
    pub fn arch_summary(&self) -> crate::telemetry::ArchSummary {
        crate::telemetry::ArchSummary::from_arch(
            &self.model.arch,
            self.isa.name(),
            self.precision.as_str(),
        )
    }

    /// Bounded read-only snapshot of active beam candidates and relative log-mass.
    pub fn beam_snapshot(
        &self,
        s: &EngineStream,
        max_hyps: usize,
    ) -> crate::telemetry::BeamSnapshot {
        crate::telemetry::BeamSnapshot::from_beam(
            s.dec.beam.as_ref(),
            &s.dec.tokens,
            self.beam,
            s.last_progress.non_blank_step,
            max_hyps,
            |ids| {
                let wide: Vec<i64> = ids.iter().map(|&t| i64::from(t)).collect();
                self.model.tokens.decode_ids(&wide)
            },
        )
    }

    /// In beam mode, only text shared by every continuation can be committed.
    pub fn shared_beam_text(&self, s: &EngineStream) -> Option<String> {
        s.dec.beam.as_ref().map(|beam| {
            let ids: Vec<i64> = beam
                .shared_prefix()
                .iter()
                .map(|&token| i64::from(token))
                .collect();
            self.model.tokens.decode_ids(&ids)
        })
    }

    /// Detokenise only tokens from `start..` (O(delta) for bounded-memory long sessions).
    pub fn text_from(&self, s: &EngineStream, start: usize) -> String {
        let slice = s.dec.tokens.get(start..).unwrap_or(&[]);
        let ids: Vec<i64> = slice.iter().map(|&t| i64::from(t)).collect();
        self.model.tokens.decode_ids(&ids)
    }

    /// Compute honest per-word acoustic + N-best beam posterior confidences for `s`.
    pub fn word_confidences(&self, s: &EngineStream) -> Vec<crate::confidence::WordConfidence> {
        self.word_confidences_for(s, None)
    }

    /// Compute per-word confidences for a specific ranked hypothesis index (or top hypothesis if `None`).
    pub fn word_confidences_for(
        &self,
        s: &EngineStream,
        selected_hyp: Option<usize>,
    ) -> Vec<crate::confidence::WordConfidence> {
        if let Some(beam) = &s.dec.beam {
            let mut ranked: Vec<&crate::beam::Hyp> = beam.hyps.iter().collect();
            ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
            let winner = match selected_hyp.and_then(|idx| ranked.get(idx).copied()) {
                Some(h) => h,
                None => match ranked.first().copied() {
                    Some(h) => h,
                    None => return Vec::new(),
                },
            };
            let hyps: Vec<(Vec<u32>, f32)> =
                ranked.iter().map(|h| (h.tokens.clone(), h.score)).collect();
            crate::confidence::compute_word_confidences(
                &self.model.tokens,
                &winner.tokens,
                &winner.token_p_q16,
                Some(&hyps),
            )
        } else {
            crate::confidence::compute_word_confidences(
                &self.model.tokens,
                &s.dec.tokens,
                &s.dec.token_p_q16,
                None,
            )
        }
    }

    /// Project encoder `final_norm` frames `[frames][d]` through optional `model.ctc_head` into
    /// `[frames][ctc_vocab]` log-probabilities (`f32`).
    pub fn ctc_log_probs(
        &self,
        enc_frames: &[f32],
        frames: usize,
    ) -> Result<Vec<f32>, EngineError> {
        crate::commit::ctc_head::compute_ctc_log_probs(&self.model, self.isa, enc_frames, frames)
    }
}
