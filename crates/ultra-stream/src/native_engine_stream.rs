//! Per-stream `AsrStream` implementation for `NativeEngineBackend`.

use std::collections::VecDeque;
use std::sync::Arc;

use ultra_core::events::{Emitter, ProcessingEvidence, TranscriptEvent};
use ultra_engine::{EngineStream, Workspace};

use super::NativeEngineBackend;
use crate::api::{
    AsrStream, OutputPolicy, PollResult, PushReport, PushStatus, StreamClock, StreamConfig,
    StreamError, StreamMetrics, TerminalOutcome,
};
use crate::ort_r1::R1_SAMPLES_PER_ENC_FRAME;

pub(super) struct NativeEngineAsrStream {
    pub(super) backend: Arc<NativeEngineBackend>,
    pub(super) raw: EngineStream,
    pub(super) ws: Workspace,
    pub(super) clock: StreamClock,
    pub(super) emitter: Emitter,
    pub(super) cfg: StreamConfig,
    pub(super) accepted_samples: u64,
    pub(super) processed_samples: u64,
    pub(super) wakeups: u64,
    pub(super) events_emitted: u64,
    pub(super) last_tokens: Vec<u32>,
    pub(super) last_hyp: String,
    pub(super) finished: bool,
    pub(super) cancelled: bool,
    pub(super) failed: Option<String>,
    pub(super) events: VecDeque<TranscriptEvent>,
}

impl NativeEngineAsrStream {
    /// Lower-bound per-stream retained state bytes: covers both 25 Hz and S_MR 12.5 Hz encoder
    /// caches (`EncState::retained_bytes`), decoder state, hypothesis string, and event queue.
    /// Excludes `EngineStream`'s private frontend/feature-ring buffers and shared `Workspace`;
    /// aggregate process-tree RSS/PSS from `ultra-measure` remains the authoritative memory gate.
    fn retained_stream_bytes(&self) -> u64 {
        let enc_bytes = self.raw.enc.retained_bytes();
        let dec_bytes = self.raw.dec.tokens.capacity() * std::mem::size_of::<u32>()
            + self.raw.dec.dec.capacity() * std::mem::size_of::<f32>();
        let stream_overhead = self.last_tokens.capacity() * std::mem::size_of::<u32>()
            + self.last_hyp.capacity()
            + self.events.capacity() * std::mem::size_of::<TranscriptEvent>()
            + std::mem::size_of::<Self>();
        (enc_bytes + dec_bytes + stream_overhead) as u64
    }

    fn decode_ready(&mut self) -> Result<(), StreamError> {
        let mut ran = false;
        while self.backend.engine.is_ready(&self.raw) {
            let n_adv = match self
                .backend
                .engine
                .decode(&mut [&mut self.raw], &mut self.ws)
            {
                Ok(k) => k,
                Err(e) => {
                    self.failed = Some(e.to_string());
                    return Err(e.into());
                }
            };
            if n_adv > 0 {
                self.wakeups += 1;
                ran = true;
            } else {
                break;
            }
        }
        if !ran {
            return Ok(());
        }
        self.processed_samples =
            ((self.raw.enc.t as u64) * R1_SAMPLES_PER_ENC_FRAME).min(self.accepted_samples);
        self.publish_decoded_step()
    }

    pub(super) fn publish_decoded_step(&mut self) -> Result<(), StreamError> {
        if self.raw.dec.beam.is_none() && self.raw.dec.tokens == self.last_tokens {
            return Ok(());
        }
        self.last_tokens.clone_from(&self.raw.dec.tokens);
        let hyp = self.backend.engine.text(&self.raw);
        let changed = hyp != self.last_hyp;
        let (suffix, commit) = match self.cfg.policy {
            OutputPolicy::EditableDictation => (hyp.as_str(), None),
            OutputPolicy::Commit => {
                let suffix = self.hypothesis_suffix(&hyp)?;
                let shared = self.backend.engine.shared_beam_text(&self.raw);
                let committable = shared.as_deref().unwrap_or(&hyp);
                let stable = self.hypothesis_suffix(committable)?;
                (suffix, stable.rfind(' ').filter(|&sp| sp > 0))
            }
        };
        if changed || commit.is_some() {
            let ts = self.clock.now_ns();
            let owned_to = self.processed_samples;
            let ev = match commit {
                Some(bytes) => self.emitter.commit(ts, suffix, bytes, owned_to)?,
                None => self.emitter.preview(ts, suffix, owned_to)?,
            };
            self.last_hyp = hyp;
            self.events_emitted += 1;
            self.events.push_back(ev);
        }
        Ok(())
    }

    pub(super) fn hypothesis_suffix<'a>(&mut self, hyp: &'a str) -> Result<&'a str, StreamError> {
        hyp.strip_prefix(self.emitter.immutable()).ok_or_else(|| {
            let message = "native hypothesis revised the committed prefix";
            self.failed = Some(message.into());
            StreamError::Runtime(message.into())
        })
    }
}

impl AsrStream for NativeEngineAsrStream {
    fn push_pcm(&mut self, start_sample: u64, pcm: &[i16]) -> Result<PushReport, StreamError> {
        if self.finished || self.cancelled || self.failed.is_some() {
            return Err(ultra_core::CoreError::Lifecycle(
                "push after finish_input or terminal state",
            )
            .into());
        }
        if let Err(e) = self.raw.accept_i16(pcm) {
            self.failed = Some(e.to_string());
            return Err(e.into());
        }
        self.accepted_samples += pcm.len() as u64;
        self.decode_ready()?;
        Ok(PushReport {
            start_sample,
            accepted_samples: pcm.len(),
            status: PushStatus::AcceptedAll,
        })
    }

    fn poll_event(&mut self) -> Result<PollResult, StreamError> {
        if let Some(ev) = self.events.pop_front() {
            return Ok(PollResult::Event(Box::new(ev)));
        }
        if let Some(msg) = &self.failed {
            return Ok(PollResult::Ended(TerminalOutcome::Failed(msg.clone())));
        }
        if self.cancelled {
            return Ok(PollResult::Ended(TerminalOutcome::Cancelled));
        }
        if self.finished {
            return Ok(PollResult::Ended(TerminalOutcome::Finished));
        }
        Ok(PollResult::Pending)
    }

    fn finish_input(&mut self) -> Result<(), StreamError> {
        if self.cancelled || self.failed.is_some() {
            return Err(ultra_core::CoreError::Lifecycle(
                "finish_input on a cancelled or failed stream",
            )
            .into());
        }
        if !self.finished {
            self.raw.input_finished();
            while self.backend.engine.is_ready(&self.raw) {
                if let Err(e) = self
                    .backend
                    .engine
                    .decode(&mut [&mut self.raw], &mut self.ws)
                {
                    self.failed = Some(e.to_string());
                    return Err(e.into());
                }
                self.wakeups += 1;
            }
            let hyp = self.backend.engine.text(&self.raw);
            let suffix = self.hypothesis_suffix(&hyp)?;
            let ts = self.clock.now_ns();
            let ev = self.emitter.finalize(
                ts,
                suffix,
                self.accepted_samples,
                ProcessingEvidence {
                    accepted_through_sample: self.accepted_samples,
                    required_processed_through_sample: self.accepted_samples,
                    flushed: true,
                },
            )?;
            self.finished = true;
            self.processed_samples = self.accepted_samples;
            self.events_emitted += 1;
            self.events.push_back(ev);
        }
        Ok(())
    }

    fn cancel(&mut self) -> Result<(), StreamError> {
        if !self.finished && self.failed.is_none() {
            self.cancelled = true;
            self.events.clear();
        }
        Ok(())
    }

    fn metrics(&self) -> StreamMetrics {
        StreamMetrics {
            accepted_samples: self.accepted_samples,
            processed_samples: self.processed_samples,
            wakeups: self.wakeups,
            events_emitted: self.events_emitted,
            cap_hits: self.raw.forced_advances(),
            refiner_attempts: 0,
            refiner_accepts: 0,
            refiner_rejects: 0,
            refiner_charged_cpu_s: 0.0,
            retained_bytes: self.retained_stream_bytes(),
        }
    }
}
