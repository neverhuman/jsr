//! [`SimSlotBank`], packet-streaming parity runner, and single/batched SP-A driver
//! (`run_sp_a_native_engine`) for [`NativeEngineBackend`].

use std::sync::Arc;

use ultra_engine::{EngineStream, Workspace};
use ultra_eval::procfs::TreeSampler;
use ultra_frontend::npz::AudioUtterance;

use crate::api::StreamError;
use crate::fixed_packet::{compute_stream_digests, StreamDigest};
use crate::grid_sim::{DecodeMode, SimSlotBank};
use crate::native_engine::NativeEngineBackend;

struct EngineActiveSlot {
    utt_pos: usize,
    cursor: usize,
    finished: bool,
    raw: EngineStream,
}

/// [`SimSlotBank`] driving [`NativeEngineBackend`] inside the shared SP-A grid simulator.
pub struct NativeEngineSlotBank<'a> {
    pub backend: Arc<NativeEngineBackend>,
    pub utts: &'a [AudioUtterance],
    utt_offset: usize,
    slots: Vec<Option<EngineActiveSlot>>,
    ready_indices: Vec<usize>,
    ws: Workspace,
    sampler: Option<&'a mut TreeSampler>,
    record_digests: bool,
    slot_packets: Vec<Vec<(u32, u32, u32)>>,
    slot_hyps: Vec<Vec<(usize, String)>>,
    pub forced_advances: u64,
    pub last_error: Option<StreamError>,
}

impl<'a> NativeEngineSlotBank<'a> {
    pub fn with_start_offset(
        backend: Arc<NativeEngineBackend>,
        utts: &'a [AudioUtterance],
        utt_offset: usize,
        streams: usize,
        sampler: Option<&'a mut TreeSampler>,
    ) -> Self {
        Self {
            backend,
            utts,
            utt_offset,
            slots: (0..streams).map(|_| None).collect(),
            ready_indices: Vec::with_capacity(streams),
            ws: Workspace::default(),
            sampler,
            record_digests: false,
            slot_packets: Vec::new(),
            slot_hyps: Vec::new(),
            forced_advances: 0,
            last_error: None,
        }
    }

    /// Construct a slot bank with per-slot packet & transcript recording (zero hashing in loop).
    pub fn with_digest_recording(
        backend: Arc<NativeEngineBackend>,
        utts: &'a [AudioUtterance],
        utt_offset: usize,
        streams: usize,
    ) -> Self {
        let mut s = Self::with_start_offset(backend, utts, utt_offset, streams, None);
        s.record_digests = true;
        s.slot_packets = (0..streams).map(|_| Vec::new()).collect();
        s.slot_hyps = (0..streams).map(|_| Vec::new()).collect();
        s
    }

    /// Post-loop cryptographic digest computation over exact accepted PCM packets & transcripts.
    pub fn finalize_stream_digests(&self) -> (Vec<StreamDigest>, String, String) {
        compute_stream_digests(
            self.utts,
            &self.slot_packets,
            &self.slot_hyps,
            self.slots.len(),
        )
    }
}

impl SimSlotBank for NativeEngineSlotBank<'_> {
    fn num_utterances(&self) -> usize {
        self.utts.len()
    }

    fn utt_samples(&self, utt_pos: usize) -> usize {
        self.utts[utt_pos % self.utts.len()].pcm.len()
    }

    fn open_slot(&mut self, slot: usize, utt_pos: usize) -> Result<(), StreamError> {
        let idx = (utt_pos + self.utt_offset) % self.utts.len();
        self.slots[slot] = Some(EngineActiveSlot {
            utt_pos: idx,
            cursor: 0,
            finished: false,
            raw: self.backend.create_raw_stream(),
        });
        Ok(())
    }

    fn has_slot(&self, slot: usize) -> bool {
        self.slots[slot].is_some()
    }

    fn slot_utt(&self, slot: usize) -> usize {
        self.slots[slot].as_ref().map_or(0, |s| s.utt_pos)
    }

    fn slot_cursor(&self, slot: usize) -> usize {
        self.slots[slot].as_ref().map_or(0, |s| s.cursor)
    }

    fn slot_finished_input(&self, slot: usize) -> bool {
        self.slots[slot].as_ref().is_some_and(|s| s.finished)
    }

    fn accept_packet(&mut self, slot: usize, max_samples: usize) -> usize {
        let Some(st) = self.slots[slot].as_mut() else {
            return 0;
        };
        let pcm = &self.utts[st.utt_pos].pcm;
        if st.cursor >= pcm.len() {
            if !st.finished {
                st.raw.input_finished();
                st.finished = true;
            }
            return 0;
        }
        let start = st.cursor;
        let end = (start + max_samples).min(pcm.len());
        let slice = &pcm[start..end];
        if let Err(e) = st.raw.accept_i16(slice) {
            self.last_error = Some(e.into());
            return 0;
        }
        st.cursor = end;
        if self.record_digests {
            self.slot_packets[slot].push((st.utt_pos as u32, start as u32, end as u32));
        }
        if st.cursor >= pcm.len() {
            st.raw.input_finished();
            st.finished = true;
        }
        slice.len()
    }

    fn finish_slot_input(&mut self, slot: usize) {
        if let Some(st) = self.slots[slot].as_mut() {
            if !st.finished {
                st.raw.input_finished();
                st.finished = true;
            }
        }
    }

    fn slot_is_ready(&self, slot: usize) -> bool {
        self.slots[slot]
            .as_ref()
            .is_some_and(|st| self.backend.engine.is_ready(&st.raw))
    }

    fn decode_ready_step(&mut self, decode: DecodeMode, max_batch: usize) -> (usize, u64) {
        self.ready_indices.clear();
        for (idx, s) in self.slots.iter().enumerate() {
            if let Some(st) = s.as_ref() {
                if self.backend.engine.is_ready(&st.raw) {
                    self.ready_indices.push(idx);
                }
            }
        }
        if self.ready_indices.is_empty() {
            return (0, 0);
        }
        let max_ready = self.ready_indices.len();
        let step_cap = match decode {
            DecodeMode::Single => 1,
            DecodeMode::Batch => max_batch.max(1),
        };
        let mut wakeups = 0u64;
        for chunk in self.ready_indices.chunks(step_cap) {
            let mut refs: Vec<&mut EngineStream> = Vec::with_capacity(chunk.len());
            let mut iter_idx = 0usize;
            for (slot_i, opt) in self.slots.iter_mut().enumerate() {
                if iter_idx < chunk.len() && chunk[iter_idx] == slot_i {
                    if let Some(st) = opt.as_mut() {
                        refs.push(&mut st.raw);
                    }
                    iter_idx += 1;
                }
            }
            match self.backend.engine.decode(&mut refs, &mut self.ws) {
                Ok(n_adv) => wakeups += u64::from(n_adv > 0),
                Err(e) => {
                    self.last_error = Some(e.into());
                    break;
                }
            }
        }
        (max_ready, wakeups)
    }

    fn take_completed_slot(&mut self, slot: usize) -> String {
        match self.slots[slot].take() {
            Some(st) => {
                self.forced_advances += st.raw.forced_advances();
                let text = self.backend.engine.text(&st.raw);
                if self.record_digests {
                    self.slot_hyps[slot].push((st.utt_pos, text.clone()));
                }
                text
            }
            None => String::new(),
        }
    }

    fn on_periodic_tick(&mut self) {
        if let Some(s) = self.sampler.as_mut() {
            s.sample();
        }
    }

    fn take_error(&mut self) -> Option<StreamError> {
        self.last_error.take()
    }
}

/// Output of [`run_engine_packet_streaming_with_tokens`].
#[derive(Debug, Clone)]
pub struct EnginePacketStreamingRun {
    pub hyps: Vec<String>,
    pub tokens: Vec<Vec<i64>>,
    pub forced_advances: u64,
    pub max_active_streams: usize,
    pub decode_batches: u64,
}

/// Packet-streaming runner (`packet_ms` packets across `streams` concurrent slots) over
/// [`NativeEngineBackend`].
pub fn run_engine_packet_streaming_with_tokens(
    backend: &Arc<NativeEngineBackend>,
    utts: &[AudioUtterance],
    streams: usize,
    packet_ms: u32,
) -> Result<EnginePacketStreamingRun, StreamError> {
    if streams == 0 || packet_ms == 0 {
        return Err(StreamError::Protocol(
            "streams and packet_ms must be > 0".into(),
        ));
    }
    let packet_samples = 16_000usize * (packet_ms as usize) / 1000;
    let mut next_utt = 0usize;
    let mut active: Vec<(usize, EngineActiveSlot)> = Vec::with_capacity(streams);
    let mut occupied = vec![false; streams];
    let mut hyps = vec![String::new(); utts.len()];
    let mut toks = vec![Vec::new(); utts.len()];
    let mut ws = Workspace::default();
    let mut forced_advances = 0u64;
    let mut max_active_streams = 0usize;
    let mut decode_batches = 0u64;

    while next_utt < utts.len() || !active.is_empty() {
        for (slot_id, occ) in occupied.iter_mut().enumerate() {
            if !*occ && next_utt < utts.len() {
                *occ = true;
                active.push((
                    slot_id,
                    EngineActiveSlot {
                        utt_pos: next_utt,
                        cursor: 0,
                        finished: false,
                        raw: backend.create_raw_stream(),
                    },
                ));
                next_utt += 1;
            }
        }
        max_active_streams = max_active_streams.max(active.len());
        for (_, st) in &mut active {
            let pcm = &utts[st.utt_pos].pcm;
            if st.cursor < pcm.len() {
                let end = (st.cursor + packet_samples).min(pcm.len());
                st.raw.accept_i16(&pcm[st.cursor..end])?;
                st.cursor = end;
                if st.cursor >= pcm.len() {
                    st.raw.input_finished();
                    st.finished = true;
                }
            }
        }
        loop {
            let mut ready: Vec<&mut EngineStream> = active
                .iter_mut()
                .filter_map(|(_, st)| backend.engine.is_ready(&st.raw).then_some(&mut st.raw))
                .collect();
            if ready.is_empty() {
                break;
            }
            let adv = backend.engine.decode(&mut ready, &mut ws)?;
            decode_batches += u64::from(adv > 0);
        }
        let mut remaining = Vec::with_capacity(active.len());
        for (slot_id, st) in active {
            if st.cursor >= utts[st.utt_pos].pcm.len() && !backend.engine.is_ready(&st.raw) {
                occupied[slot_id] = false;
                forced_advances += st.raw.forced_advances();
                hyps[st.utt_pos] = backend.engine.text(&st.raw);
                toks[st.utt_pos] = st.raw.tokens().iter().map(|&t| i64::from(t)).collect();
            } else {
                remaining.push((slot_id, st));
            }
        }
        active = remaining;
    }
    Ok(EnginePacketStreamingRun {
        hyps,
        tokens: toks,
        forced_advances,
        max_active_streams,
        decode_batches,
    })
}

#[path = "native_engine_spa.rs"]
mod spa;
pub(crate) use spa::engine_status_events;
pub use spa::{run_sp_a_native_engine, EngineSpAConfig};
