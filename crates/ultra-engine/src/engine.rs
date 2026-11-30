//! Streaming API: per-stream state, and one-chunk-per-ready-stream batched decoding.
//!
//! ```text
//! let engine = Engine::new(Arc::new(Model::load(dir, true)?), Isa::detect(), Precision::F32)?;
//! let mut s = engine.create_stream();
//! s.accept_i16(&pcm); s.input_finished();
//! let mut ws = Workspace::default();
//! while engine.decode(&mut [&mut s], &mut ws)? > 0 {}
//! let text = engine.text(&s);
//! ```

use std::sync::Arc;

use ultra_frontend::{TrainerLogMel, MEL_BINS};
use ultra_gp::{chunk_bounds, FeatureRing};

use crate::decoder::{greedy_chunk, DecState, DecWorkspace};
pub use crate::encoder::Precision;
use crate::encoder::{encode_chunk, ChunkJob, EncState, EncWorkspace, Tap};
use crate::kernels::Isa;
use crate::model::Model;
use crate::EngineError;

/// A loaded model plus the execution choices; cheap to clone and share across workers.
#[derive(Debug, Clone)]
pub struct Engine {
    pub model: Arc<Model>,
    pub isa: Isa,
    pub precision: Precision,
    /// Active encoder chunk length in 25 Hz frames (defaults to `model.arch.chunk`; override at
    /// start-up via [`Engine::with_chunk`] for multi-chunk exports such as 4/8/16 = 160/320/640 ms).
    pub chunk: usize,
    /// Most consecutive ready chunks of one stream run in one step (layer by layer, so one
    /// weight pass serves them all). Outputs are identical for every value.
    pub max_chunks: usize,
    /// Int8 only: 7-bit activation codes with the paired-accumulation kernel (experimental;
    /// re-gate accuracy before use).
    pub act7: bool,
    /// Optional single-stream latency mode: int8 GEMMs split across a thread pool.
    pub pool: Option<Arc<crate::pool::GemmPool>>,
    /// Beam width: 1 = greedy (default), k > 1 = bounded beam search (`crate::beam`).
    pub beam: usize,
    /// Maximum tokens emitted per frame during beam search (`1` default = B6 parity; `2..=8`
    /// recommended for BPE-500 and multirate/V2 models to prevent consecutive-token deletions).
    pub beam_max_symbols: usize,
    /// Entropy-gated Micro-Beam-4 threshold (`0.0` default = always-on exact beam; e.g. `3.5`
    /// collapses to width-1 joiner whenever the top hypothesis & blank logit dominate by `> margin`).
    pub beam_margin: f32,
    /// Opt-in deterministic int8 K/V cache compression (`false` default = fp32 K/V; `true` cuts
    /// per-stream K/V state memory by ~3.5x with per-head/per-slot symmetric int8 quantisation).
    pub kv_int8: bool,
    /// Optional pure-Rust token n-gram LM + LODR bigram for shallow fusion inside beam search
    /// (`None` default = 0-ULP bit-identical no-op).
    pub lm: Option<(Arc<crate::lm::NgramLm>, crate::lm::LmConfig)>,
    /// Optional always-on endpoint-and-reset timeout in milliseconds (`0` default = off,
    /// 0-ULP bit-identical). After `>= endpoint_reset_ms` of consecutive blank-only encoder frames,
    /// encoder caches and predictor context are reset so subsequent speech starts from a fresh state.
    pub endpoint_reset_ms: u32,
    /// Optional audio replay window in milliseconds when `endpoint_reset_ms > 0`:
    /// - `0` (default): reset ONCE per speech pause (re-arms only after the next emitted token).
    /// - `> 0`: re-arms periodically every `endpoint_reset_ms` of blanks, re-encoding the last
    ///   `endpoint_replay_ms` of features into the fresh encoder cache so speech onsets are never clipped.
    pub endpoint_replay_ms: u32,
    /// `true` when loaded in live-only mode (auxiliary CTC/unused FP32 tensors skipped).
    pub live_only: bool,
    /// Trailing zero-PCM silence samples appended on [`EngineStream::input_finished`] before EOF
    /// flush (`0` default = no extra silence, 0-ULP bit-identical).
    pub tail_pad_samples: usize,
}

/// Per-stream decode progression signal recorded on each [`Engine::decode`] step (`F07`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeProgress {
    /// Number of encoder frames advanced in this step.
    pub frames_advanced: usize,
    /// `true` iff `tokens.len() > prev_tokens.len()`.
    pub emitted_new_tokens: bool,
    /// `true` iff the top token sequence changed (growth, equal-length substitution, or contraction).
    pub hypothesis_changed: bool,
    /// `true` iff any active hypothesis emitted a non-blank symbol during this step.
    pub non_blank_step: bool,
}

impl DecodeProgress {
    /// Returns `true` when the step showed genuine hypothesis or non-blank emission activity.
    #[inline]
    pub fn has_activity(self) -> bool {
        self.emitted_new_tokens || self.hypothesis_changed || self.non_blank_step
    }

    /// Accumulate progression across multiple consecutive decode steps.
    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.frames_advanced += other.frames_advanced;
        self.emitted_new_tokens |= other.emitted_new_tokens;
        self.hypothesis_changed |= other.hypothesis_changed;
        self.non_blank_step |= other.non_blank_step;
    }
}

/// One utterance/stream: frontend, feature ring, encoder caches and decoder state.
#[derive(Debug, Clone)]
pub struct EngineStream {
    mel: TrainerLogMel,
    rows: Vec<[f32; MEL_BINS]>,
    ring: FeatureRing,
    replay_rows: Vec<[f32; MEL_BINS]>,
    replay_base: usize,
    replay_cap: usize,
    tail_pad_samples: usize,
    finished: bool,
    /// Set when a chunk step failed after this stream's features or state were consumed;
    /// the stream is terminal (a retry could silently skip audio).
    failed: bool,
    blank_frames: usize,
    reset_armed: bool,
    endpoint_resets: u64,
    last_progress: DecodeProgress,
    pub enc: EncState,
    pub dec: DecState,
}

impl EngineStream {
    fn open(&self) -> Result<(), EngineError> {
        if self.failed {
            return Err(EngineError::Lifecycle(
                "stream failed in an earlier chunk".into(),
            ));
        }
        if self.finished {
            return Err(EngineError::Lifecycle("audio after input_finished".into()));
        }
        Ok(())
    }

    fn push_replay(&mut self, rows: &[[f32; MEL_BINS]]) {
        if self.replay_cap == 0 || rows.is_empty() {
            return;
        }
        self.replay_rows.extend_from_slice(rows);
        if self.replay_rows.len() > self.replay_cap {
            let drop_n = self.replay_rows.len() - self.replay_cap;
            self.replay_rows.drain(..drop_n);
            self.replay_base += drop_n;
        }
    }

    fn extract_replay_chunk_into(&self, t0: usize, n: usize, dst: &mut [f32]) {
        dst.fill(0.0);
        let lo: isize = 4 * (t0 as isize) - 6;
        let hi: isize = 4 * ((t0 + n) as isize) - 4;
        let a = lo.max(self.replay_base as isize);
        if a <= hi {
            let dst_start = (a - lo) as usize;
            let src_start = (a as usize) - self.replay_base;
            let count =
                ((hi - a) as usize + 1).min(self.replay_rows.len().saturating_sub(src_start));
            for r in 0..count {
                let d_off = (dst_start + r) * MEL_BINS;
                dst[d_off..d_off + MEL_BINS].copy_from_slice(&self.replay_rows[src_start + r]);
            }
        }
    }

    pub fn accept_i16(&mut self, pcm: &[i16]) -> Result<(), EngineError> {
        self.open()?;
        self.rows.clear();
        self.mel.push_i16_into(pcm, &mut self.rows);
        self.ring.push_rows(&self.rows);
        if self.replay_cap > 0 && !self.rows.is_empty() {
            self.replay_rows.extend_from_slice(&self.rows);
            if self.replay_rows.len() > self.replay_cap {
                let drop_n = self.replay_rows.len() - self.replay_cap;
                self.replay_rows.drain(..drop_n);
                self.replay_base += drop_n;
            }
        }
        Ok(())
    }

    /// Read-only view of the most recently extracted 80-bin post-CMVN `TrainerLogMel` rows.
    pub fn last_mel_rows(&self) -> &[[f32; MEL_BINS]] {
        &self.rows
    }

    /// Read-only snapshot of encoder KV-cache occupancy across 25 Hz and optional 12.5 Hz groups.
    pub fn kv_occupancy(&self) -> crate::telemetry::KvOccupancy {
        let (mid_kv_len, mid_capacity) = self
            .enc
            .gmid
            .as_ref()
            .map_or((0, 0), |g| (g.kv_len, g.left));
        crate::telemetry::KvOccupancy {
            kv_len: self.enc.kv_len,
            capacity: self.enc.left(),
            kv_int8: self.enc.kv_int8,
            encoder_frame: self.enc.t,
            mid_kv_len,
            mid_capacity,
        }
    }

    pub fn accept_f32(&mut self, samples: &[f32]) -> Result<(), EngineError> {
        self.open()?;
        self.rows.clear();
        self.mel.push_f32_into(samples, &mut self.rows);
        self.ring.push_rows(&self.rows);
        if self.replay_cap > 0 && !self.rows.is_empty() {
            self.replay_rows.extend_from_slice(&self.rows);
            if self.replay_rows.len() > self.replay_cap {
                let drop_n = self.replay_rows.len() - self.replay_cap;
                self.replay_rows.drain(..drop_n);
                self.replay_base += drop_n;
            }
        }
        Ok(())
    }

    /// Feed already-normalised feature rows directly (parity tests bypass the frontend).
    pub fn accept_features(&mut self, rows: &[[f32; MEL_BINS]]) -> Result<(), EngineError> {
        self.open()?;
        self.ring.push_rows(rows);
        self.push_replay(rows);
        Ok(())
    }

    pub fn is_failed(&self) -> bool {
        self.failed
    }

    pub fn input_finished(&mut self) {
        if !self.finished && !self.failed && self.tail_pad_samples > 0 {
            let pad = vec![0i16; self.tail_pad_samples];
            self.rows.clear();
            self.mel.push_i16_into(&pad, &mut self.rows);
            self.ring.push_rows(&self.rows);
            if self.replay_cap > 0 && !self.rows.is_empty() {
                self.replay_rows.extend_from_slice(&self.rows);
                if self.replay_rows.len() > self.replay_cap {
                    let drop_n = self.replay_rows.len() - self.replay_cap;
                    self.replay_rows.drain(..drop_n);
                    self.replay_base += drop_n;
                }
            }
        }
        self.finished = true;
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    pub fn n_feat(&self) -> usize {
        self.ring.n_feat()
    }

    pub fn tokens(&self) -> &[u32] {
        &self.dec.tokens
    }

    pub fn forced_advances(&self) -> u64 {
        self.dec.forced
    }

    pub fn endpoint_resets(&self) -> u64 {
        self.endpoint_resets
    }

    pub fn last_progress(&self) -> DecodeProgress {
        self.last_progress
    }
}

/// Joiner-projected encoder rows of one commit segment, with the frame count of each decode step.
#[derive(Debug, Default)]
pub(crate) struct CommitProjection {
    frames: Vec<f32>,
    steps: Vec<usize>,
}

/// Per-worker scratch. Tensor buffers are reused (grown on demand, never shrunk); each
/// `decode` call still allocates a few small O(streams) index/reference vectors.
#[derive(Debug, Default)]
pub struct Workspace {
    enc: EncWorkspace,
    dec: DecWorkspace,
    feats: Vec<f32>,
    enc_out: Vec<f32>,
    ready: Vec<(usize, usize)>,
    ns: Vec<usize>,
    prev_tok_lens: Vec<usize>,
    hyp_changed: Vec<bool>,
}

impl Workspace {
    /// Turn per-phase accounting on or off (and reset it).
    pub fn set_profiling(&mut self, on: bool) {
        self.enc.q.prof = crate::prof::Prof {
            on,
            ..Default::default()
        };
        self.dec.q.prof = crate::prof::Prof {
            on,
            ..Default::default()
        };
    }

    /// Enable or disable zero-cost-when-None single-layer RoPE attention capture.
    pub fn set_attention_tap(&mut self, target_layer: Option<usize>) {
        self.enc.attn_tap = target_layer.map(crate::telemetry::AttentionTap::new);
    }

    /// Take the most recently captured single-layer attention snapshot, if any.
    pub fn take_attention_snapshot(&mut self) -> Option<crate::telemetry::AttentionSnapshot> {
        self.enc.attn_tap.as_mut().and_then(|t| t.captured.take())
    }

    /// `(encoder, decoder)` phase accounting since the last reset.
    pub fn profile(&self) -> (crate::prof::Prof, crate::prof::Prof) {
        (self.enc.q.prof.clone(), self.dec.q.prof.clone())
    }
}

impl Engine {
    pub fn new(model: Arc<Model>, isa: Isa, precision: Precision) -> Result<Self, EngineError> {
        if !isa.is_available() {
            return Err(EngineError::Unsupported(format!(
                "ISA {} not available on this CPU",
                isa.name()
            )));
        }
        if precision == Precision::F32 && model.blocks.iter().any(|b| !b.qkv.has_fp32()) {
            return Err(EngineError::Unsupported(
                "fp32 requested on a prepared-int8 directory (its quantised layers keep no fp32 \
                 weights); load the fp32 weight directory instead"
                    .into(),
            ));
        }
        if precision == Precision::Int8
            && model
                .blocks
                .iter()
                .all(|b| b.qkv.q.is_none() && b.ff1_w1.q.is_none())
        {
            return Err(EngineError::Unsupported(
                "int8 requested but the model was not quantised (Model::quantize_int8)".into(),
            ));
        }
        let chunk = model.arch.chunk;
        let live_only =
            model.ctc_head.is_none() && model.emb.is_empty() && model.pred_cache.is_some();
        Ok(Self {
            model,
            isa,
            precision,
            chunk,
            max_chunks: 1,
            act7: false,
            pool: None,
            beam: 1,
            beam_max_symbols: 1,
            beam_margin: 0.0,
            kv_int8: false,
            lm: None,
            endpoint_reset_ms: 0,
            endpoint_replay_ms: 0,
            live_only,
            tail_pad_samples: 0,
        })
    }

    /// Record whether this engine was loaded in live-only weight mode (skips auxiliary CTC weights).
    pub fn with_live_only(mut self, on: bool) -> Self {
        self.live_only = on;
        self
    }

    /// Append `samples` of trailing zero-PCM silence at [`EngineStream::input_finished`] (`0` = off).
    pub fn with_tail_pad_samples(mut self, samples: usize) -> Self {
        self.tail_pad_samples = samples;
        self
    }

    /// Append `ms` milliseconds (`16 * ms` samples at 16 kHz) of trailing zero-PCM silence at EOF.
    pub fn with_tail_pad_ms(mut self, ms: usize) -> Self {
        self.tail_pad_samples = ms.saturating_mul(16);
        self
    }

    /// Returns `true` when decoding runs through [`crate::beam::BeamState`]: either multi-beam
    /// (`beam > 1`) OR width-1 fused greedy LM/LODR (`beam == 1 && lm.is_some()`, `T9`).
    #[inline]
    pub fn uses_beam_state(&self) -> bool {
        self.beam > 1 || self.lm.is_some()
    }

    /// Resolve the shared, hashable runtime decode policy (`F01` / `F10`).
    pub fn effective_decode_config(&self) -> crate::EffectiveDecodeConfig {
        crate::EffectiveDecodeConfig::from_engine(self)
    }

    /// Override the streaming chunk length (in 25 Hz encoder frames, `1..=64`; must be even for
    /// multirate models) without re-exporting weights. Streams created afterwards run with the
    /// requested chunk mask (e.g. `4`, `8`, `16` = 160 / 320 / 640 ms). Passing `model.arch.chunk`
    /// is bit-identical to the default engine.
    pub fn with_chunk(mut self, chunk: usize) -> Result<Self, EngineError> {
        if chunk == 0 || chunk > 64 {
            return Err(EngineError::Shape(format!(
                "chunk must be in 1..=64 (got {chunk})"
            )));
        }
        if self.model.arch.mid > 0 && !chunk.is_multiple_of(2) {
            return Err(EngineError::Shape(format!(
                "multirate models require an even chunk length (got {chunk})"
            )));
        }
        self.chunk = chunk;
        Ok(self)
    }

    /// Split each small-batch int8 GEMM across `threads` threads (the caller plus
    /// `threads - 1` pool workers; 1 = off, the default and the density mode). Outputs are
    /// bit-identical to the single-thread engine.
    pub fn with_gemm_threads(mut self, threads: usize) -> Self {
        self.pool = (threads > 1).then(|| Arc::new(crate::pool::GemmPool::new(threads)));
        self
    }

    /// Decode with a bounded beam of width `k` (1..=64; 1 = greedy, the default). Streams
    /// created afterwards carry the beam state; a stream created before gets it at its first
    /// step.
    pub fn with_beam(mut self, k: usize) -> Self {
        self.beam = k.clamp(1, 64);
        self
    }

    /// Set the maximum tokens emitted per encoder frame during beam search (`1..=8`;
    /// `1` = default B6 parity; `2..=4` recommended for BPE-500 / 12.5 Hz / V2 models).
    pub fn with_beam_max_symbols(mut self, k: usize) -> Self {
        self.beam_max_symbols = k.clamp(1, 8);
        self
    }

    /// Enable Entropy-Gated Micro-Beam-4 (`0.0` = off / exact beam; e.g. `3.5` collapses
    /// confident blank frames to width-1 joiner evaluation).
    pub fn with_beam_margin(mut self, margin: f32) -> Self {
        self.beam_margin = if margin.is_finite() && margin > 0.0 {
            margin
        } else {
            0.0
        };
        self
    }

    /// Use 7-bit activation codes in int8 linear layers (see [`Engine::act7`]).
    pub fn with_act7(mut self, on: bool) -> Self {
        self.act7 = on;
        self
    }

    /// Allow up to `k` (1..=16) ready chunks per stream per step. Streams created afterwards
    /// get caches sized for it.
    pub fn with_max_chunks(mut self, k: usize) -> Self {
        self.max_chunks = k.clamp(1, 16);
        self
    }

    /// Enable deterministic int8 K/V cache compression (~3.5x smaller per-stream memory).
    pub fn with_kv_int8(mut self, on: bool) -> Self {
        self.kv_int8 = on;
        self
    }

    /// Attach a pure-Rust token n-gram LM (+ optional LODR bigram) for shallow fusion.
    /// Requires `lm.vocab == model.arch.vocab`. Works both with multi-beam (`beam > 1`) and
    /// width-1 fused greedy LM (`beam == 1`, append-only, zero retractions).
    pub fn with_lm(
        mut self,
        lm: Arc<crate::lm::NgramLm>,
        cfg: crate::lm::LmConfig,
    ) -> Result<Self, EngineError> {
        cfg.validate()?;
        if lm.vocab != self.model.arch.vocab {
            return Err(EngineError::Shape(format!(
                "LM vocab {} does not match model vocab {}",
                lm.vocab, self.model.arch.vocab
            )));
        }
        self.lm = Some((lm, cfg));
        Ok(self)
    }

    /// Enable optional always-on endpoint-and-reset after `ms` milliseconds of consecutive
    /// blank-only frames (`0` = off, default, 0-ULP bit-identical).
    pub fn with_endpoint_reset_ms(mut self, ms: u32) -> Self {
        self.endpoint_reset_ms = ms;
        self.endpoint_replay_ms = 0;
        self
    }

    /// Enable always-on endpoint-and-reset with optional replay (`replay_ms > 0` re-arms every
    /// `reset_ms` of blanks and re-encodes the last `replay_ms` of features into a fresh encoder
    /// cache so speech onsets are preserved while stale silence/noise context is bounded).
    pub fn with_endpoint_reset(mut self, reset_ms: u32, replay_ms: u32) -> Self {
        self.endpoint_reset_ms = reset_ms;
        self.endpoint_replay_ms = if reset_ms > 0 { replay_ms } else { 0 };
        self
    }

    pub fn create_stream(&self) -> EngineStream {
        let replay_cap = if self.endpoint_reset_ms > 0 && self.endpoint_replay_ms > 0 {
            let max_frames = (self.endpoint_replay_ms as usize / 40) + self.chunk * 2;
            4 * max_frames + 32
        } else {
            0
        };
        EngineStream {
            mel: TrainerLogMel::new(self.model.mel_cfg.clone()),
            rows: Vec::new(),
            ring: FeatureRing::new(),
            replay_rows: Vec::with_capacity(replay_cap),
            replay_base: 0,
            replay_cap,
            tail_pad_samples: self.tail_pad_samples,
            finished: false,
            failed: false,
            blank_frames: 0,
            reset_armed: false,
            endpoint_resets: 0,
            last_progress: DecodeProgress::default(),
            enc: EncState::new_with_kv_and_chunk(
                &self.model,
                self.max_chunks,
                self.kv_int8,
                self.chunk,
            ),
            dec: DecState::new(&self.model),
        }
    }

    /// The next step `(t0, t1)` of `s`: up to `max_chunks` consecutive chunks whose features
    /// are complete (limited by the stream's cache capacity).
    pub fn next_chunk(&self, s: &EngineStream) -> Option<(usize, usize)> {
        let c = self.chunk;
        let cap = self.max_chunks.min(s.enc.max_step_frames() / c).max(1);
        let (t0, mut t1) = chunk_bounds(s.enc.t, s.ring.n_feat(), c, s.finished)?;
        for _ in 1..cap {
            if t1 - t0 < c * ((t1 - t0).div_ceil(c)) {
                break; // a partial chunk ends the stream
            }
            match chunk_bounds(t1, s.ring.n_feat(), c, s.finished) {
                Some((_, t2)) => t1 = t2,
                None => break,
            }
        }
        Some((t0, t1))
    }

    pub fn is_ready(&self, s: &EngineStream) -> bool {
        self.next_chunk(s).is_some()
    }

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
            if self.uses_beam_state() {
                let mut bs: Vec<&mut crate::beam::BeamState> = decs
                    .iter_mut()
                    .map(|d| d.beam.get_or_insert_with(|| crate::beam::BeamState::new(m)))
                    .collect();
                let lm_ref = self.lm.as_ref().map(|(l, c)| (l.as_ref(), *c));
                crate::beam::beam_chunk_with_lm(
                    m,
                    self.isa,
                    self.precision,
                    self.beam,
                    self.beam_max_symbols,
                    self.beam_margin,
                    lm_ref,
                    &mut bs,
                    &ws.ns,
                    &ws.enc_out,
                    &mut ws.dec,
                )?;
                for (d, changed) in decs.iter_mut().zip(&mut ws.hyp_changed) {
                    if let Some(b) = &d.beam {
                        let best = &b.best_hyp().tokens;
                        if d.tokens != *best {
                            d.tokens.clone_from(best);
                            *changed = true;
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
        let mut offset = 0;
        for &n in &cache.steps {
            let end = offset + n * self.model.arch.joiner;
            crate::beam::beam_chunk_with_lm(
                &self.model,
                self.isa,
                self.precision,
                self.beam,
                self.beam_max_symbols,
                self.beam_margin,
                lm,
                &mut [&mut beam],
                &[n],
                &cache.frames[offset..end],
                &mut ws.dec,
            )?;
            offset = end;
        }
        debug_assert_eq!(offset, cache.frames.len());
        stream.dec.tokens.clone_from(&beam.best_hyp().tokens);
        stream.dec.beam = Some(beam);
        Ok(())
    }

    /// Detokenised transcript so far.
    pub fn text(&self, s: &EngineStream) -> String {
        self.text_from(s, 0)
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
