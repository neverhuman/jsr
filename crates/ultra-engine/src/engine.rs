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

use ultra_frontend::TrainerLogMel;
use ultra_gp::{chunk_bounds, FeatureRing};

use crate::decoder::DecState;
use crate::encoder::EncState;
pub use crate::encoder::Precision;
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
    /// Optional Aho-Corasick BPE context-biasing trie (`None` default = 0-ULP bit-identical no-op).
    pub context_bias: Option<Arc<crate::lm::ContextBiasTrie>>,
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
    /// Opt-in per-token acoustic confidence tracking (`false` default = zero hot-path overhead).
    pub track_confidence: bool,
    /// Opt-in real-time acoustic phoneme decoding (`false` default = zero hot-path overhead even
    /// when `phone_head.safetensors` is present on disk).
    pub phonemes_enabled: bool,
}

#[path = "engine_decode.rs"]
mod decode;
#[path = "engine_stream.rs"]
mod stream;
pub(crate) use stream::CommitProjection;
pub use stream::{DecodeProgress, EngineStream, Workspace};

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
            context_bias: None,
            endpoint_reset_ms: 0,
            endpoint_replay_ms: 0,
            live_only,
            tail_pad_samples: 0,
            track_confidence: false,
            phonemes_enabled: false,
        })
    }

    /// Enable or disable optional `phone_head.safetensors` acoustic CTC decoding (default `false`).
    pub fn with_phonemes(mut self, on: bool) -> Self {
        self.phonemes_enabled = on;
        self
    }

    /// Runtime toggle for optional acoustic phoneme decoding (`false` = zero hot-path compute).
    pub fn set_phonemes_enabled(&mut self, on: bool) {
        self.phonemes_enabled = on;
    }

    /// Record whether this engine was loaded in live-only weight mode (skips auxiliary CTC weights).
    pub fn with_live_only(mut self, on: bool) -> Self {
        self.live_only = on;
        self
    }

    /// Enable opt-in per-token acoustic emission confidence recording (`false` = zero hot-path cost).
    pub fn with_token_confidence(mut self, on: bool) -> Self {
        self.track_confidence = on;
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

    /// Attach or clear an opt-in Aho-Corasick context-biasing trie (`None` = off, 0-ULP no-op).
    pub fn with_context_bias(mut self, bias: Option<Arc<crate::lm::ContextBiasTrie>>) -> Self {
        self.context_bias = bias.filter(|b| !b.is_empty());
        self
    }

    /// Runtime toggle/update for the opt-in context-biasing trie (e.g. from session lexical memory).
    pub fn set_context_bias(&mut self, bias: Option<Arc<crate::lm::ContextBiasTrie>>) {
        self.context_bias = bias.filter(|b| !b.is_empty());
    }

    /// Returns `true` when decoding runs through [`crate::beam::BeamState`]: either multi-beam
    /// (`beam > 1`), width-1 fused greedy LM/LODR (`beam == 1 && lm.is_some()`, `T9`), or
    /// active context biasing (`context_bias.is_some()`).
    #[inline]
    pub fn uses_beam_state(&self) -> bool {
        self.beam > 1 || self.lm.is_some() || self.context_bias.is_some()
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
}
