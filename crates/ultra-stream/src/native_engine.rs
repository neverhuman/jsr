//! Pure-Rust ONNX-free [`Backend`] and causal [`AsrStream`] integration (`E4` / `R-ACCEL-3`)
//! over [`ultra_engine::Engine`] (`ultra.r1-weights/v1` SafeTensors).

use std::collections::VecDeque;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use ultra_core::events::Emitter;
use ultra_core::hash::sha256_reader;
use ultra_engine::{Engine, EngineStream, Isa, Model, Precision, Workspace};

use crate::api::{AsrStream, Backend, BackendCaps, StreamClock, StreamConfig, StreamError};
use crate::sherpa_ffi::verify_cpu_only_process;

/// Optional decode configuration for [`NativeEngineBackend::load_with_config`].
#[derive(Debug, Clone)]
pub struct NativeEngineLoadConfig {
    pub max_chunks: usize,
    pub chunk: Option<usize>,
    pub beam: usize,
    pub beam_max_symbols: usize,
    pub beam_margin: f32,
    pub lm: Option<(Arc<ultra_engine::NgramLm>, ultra_engine::LmConfig)>,
    pub kv_int8: bool,
    pub endpoint_reset_ms: u32,
    pub endpoint_replay_ms: u32,
    /// When `true`, load via [`Model::load_live`] to skip unused auxiliary FP32 weights
    /// (`ctc_head`, and `emb`/`pred_proj` when `pred_cache` is resident) for minimum live RSS.
    /// Defaults to `false` so callers needing commit-pass CTC rescoring preserve `ctc_head`.
    pub live_only: bool,
    /// Trailing zero-PCM silence samples appended on stream EOF flush (`0` default = off).
    pub tail_pad_samples: usize,
}

impl Default for NativeEngineLoadConfig {
    fn default() -> Self {
        Self {
            max_chunks: 1,
            chunk: None,
            beam: 1,
            beam_max_symbols: 1,
            beam_margin: 0.0,
            lm: None,
            kv_int8: false,
            endpoint_reset_ms: 0,
            endpoint_replay_ms: 0,
            live_only: false,
            tail_pad_samples: 0,
        }
    }
}

/// Immutable pure-Rust `ultra-engine` backend (`Send + Sync`, shared read-only across CCX workers).
pub struct NativeEngineBackend {
    pub engine: Engine,
    pub arch_sha256: String,
    pub int8_source: &'static str,
}

impl NativeEngineBackend {
    /// Load an `ultra.r1-weights/v1` directory (`arch.json` + `weights.safetensors`, plus required
    /// prepared `weights.int8.safetensors` when `precision == Precision::Int8`). Enforces
    /// `threads == 1` per worker and refuses runtime weight quantisation in timed service loads.
    pub fn load(
        weights_dir: &Path,
        precision: Precision,
        threads: i32,
        verify_hashes: bool,
    ) -> Result<Arc<Self>, StreamError> {
        Self::load_inner(weights_dir, precision, threads, verify_hashes, false, 1, 1)
    }

    /// Strict loader with configurable `max_chunks` per engine step (`FREEZE.md §3`: `2` on a
    /// 320 ms density grid). Refuses runtime weight quantisation in timed service loads.
    pub fn load_with_max_chunks(
        weights_dir: &Path,
        precision: Precision,
        threads: i32,
        verify_hashes: bool,
        max_chunks: usize,
    ) -> Result<Arc<Self>, StreamError> {
        Self::load_with_options(
            weights_dir,
            precision,
            threads,
            verify_hashes,
            max_chunks,
            1,
        )
    }

    /// Strict loader with configurable `max_chunks` and bounded RNN-T `beam` width (`1` = greedy,
    /// `2..=16` = beam search). Refuses runtime weight quantisation in timed service loads.
    pub fn load_with_options(
        weights_dir: &Path,
        precision: Precision,
        threads: i32,
        verify_hashes: bool,
        max_chunks: usize,
        beam: usize,
    ) -> Result<Arc<Self>, StreamError> {
        Self::load_inner(
            weights_dir,
            precision,
            threads,
            verify_hashes,
            false,
            max_chunks.clamp(1, 16),
            beam.clamp(1, 16),
        )
    }

    /// Strict loader with full streaming beam / chunk / LM shallow-fusion configuration.
    /// Refuses runtime weight quantisation in timed service loads.
    pub fn load_with_config(
        weights_dir: &Path,
        precision: Precision,
        threads: i32,
        verify_hashes: bool,
        cfg: &NativeEngineLoadConfig,
    ) -> Result<Arc<Self>, StreamError> {
        Self::load_inner_cfg(weights_dir, precision, threads, verify_hashes, false, cfg)
    }

    /// Diagnostic-only loader allowing load-time `Model::quantize_int8()` when no prepared
    /// `weights.int8.safetensors` artifact exists yet.
    pub fn load_diagnostic_allow_unprepared_int8(
        weights_dir: &Path,
        precision: Precision,
        threads: i32,
        verify_hashes: bool,
    ) -> Result<Arc<Self>, StreamError> {
        Self::load_inner(weights_dir, precision, threads, verify_hashes, true, 1, 1)
    }

    fn load_inner(
        weights_dir: &Path,
        precision: Precision,
        threads: i32,
        verify_hashes: bool,
        allow_unprepared_int8: bool,
        max_chunks: usize,
        beam: usize,
    ) -> Result<Arc<Self>, StreamError> {
        let cfg = NativeEngineLoadConfig {
            max_chunks,
            beam,
            ..NativeEngineLoadConfig::default()
        };
        Self::load_inner_cfg(
            weights_dir,
            precision,
            threads,
            verify_hashes,
            allow_unprepared_int8,
            &cfg,
        )
    }

    fn load_inner_cfg(
        weights_dir: &Path,
        precision: Precision,
        threads: i32,
        verify_hashes: bool,
        allow_unprepared_int8: bool,
        cfg: &NativeEngineLoadConfig,
    ) -> Result<Arc<Self>, StreamError> {
        if threads != 1 {
            return Err(StreamError::Protocol(format!(
                "ultra-engine worker requires threads == 1 (got {threads}); scale via CCX workers"
            )));
        }
        let mut arch_file = File::open(weights_dir.join("arch.json"))
            .map_err(|e| StreamError::BackendUnavailable(format!("arch.json: {e}")))?;
        let arch_sha256 = sha256_reader(&mut arch_file)
            .map_err(|e| StreamError::BackendUnavailable(format!("hash arch.json: {e}")))?;
        let mut model = if cfg.live_only {
            Model::load_live(weights_dir, verify_hashes)?
        } else {
            Model::load(weights_dir, verify_hashes)?
        };
        let int8_source = match precision {
            Precision::F32 => "n/a",
            Precision::Int8 if model.int8_prepared.is_some() => "prepared",
            Precision::Int8 if allow_unprepared_int8 => {
                model.quantize_int8();
                "diagnostic_quantized_at_load"
            }
            Precision::Int8 => {
                return Err(StreamError::Protocol(format!(
                    "INT8 NativeEngineBackend requires a prepared weights.int8.safetensors directory (got `{}`; run ultra-engine-prepare)",
                    weights_dir.display()
                )));
            }
        };
        let mut engine = Engine::new(Arc::new(model), Isa::detect(), precision)?
            .with_max_chunks(cfg.max_chunks)
            .with_beam(cfg.beam)
            .with_beam_max_symbols(cfg.beam_max_symbols)
            .with_beam_margin(cfg.beam_margin)
            .with_kv_int8(cfg.kv_int8)
            .with_endpoint_reset(cfg.endpoint_reset_ms, cfg.endpoint_replay_ms)
            .with_live_only(cfg.live_only)
            .with_tail_pad_samples(cfg.tail_pad_samples);
        if let Some(chunk) = cfg.chunk {
            engine = engine.with_chunk(chunk)?;
        }
        if let Some((lm, lm_cfg)) = &cfg.lm {
            engine = engine.with_lm(Arc::clone(lm), *lm_cfg)?;
        }
        Ok(Arc::new(Self {
            engine,
            arch_sha256,
            int8_source,
        }))
    }

    /// Construct a backend directly around an already-configured [`Engine`] (useful for
    /// programmatic callers and deterministic fixture tests).
    pub fn from_engine(
        engine: Engine,
        arch_sha256: String,
        int8_source: &'static str,
    ) -> Arc<Self> {
        Arc::new(Self {
            engine,
            arch_sha256,
            int8_source,
        })
    }

    /// Return the resolved shared [`ultra_engine::EffectiveDecodeConfig`] (`F01` / `F10`).
    pub fn effective_decode_config(&self) -> ultra_engine::EffectiveDecodeConfig {
        self.engine.effective_decode_config()
    }

    pub fn bundle_id(&self) -> String {
        let family = if self.engine.model.arch.mid > 0 {
            "multirate"
        } else {
            "dense"
        };
        let base = format!(
            "ultra-engine-{family}-{}-{}",
            self.engine.precision.as_str(),
            &self.arch_sha256[..12]
        );
        if self.engine.beam > 1 {
            format!("{base}-beam{}", self.engine.beam)
        } else {
            base
        }
    }

    pub fn create_raw_stream(&self) -> EngineStream {
        self.engine.create_stream()
    }

    pub fn create_stream_with_clock(
        self: &Arc<Self>,
        cfg: &StreamConfig,
        clock: StreamClock,
    ) -> Box<dyn AsrStream> {
        let model_id = self.bundle_id();
        let eff_model_id = if cfg.model_config_id == "default-model-v1" {
            model_id.as_str()
        } else {
            cfg.model_config_id.as_str()
        };
        let raw = self.engine.create_stream();
        Box::new(NativeEngineAsrStream {
            backend: Arc::clone(self),
            raw,
            ws: Workspace::default(),
            clock,
            emitter: Emitter::new(&cfg.stream_id, eff_model_id),
            cfg: cfg.clone(),
            accepted_samples: 0,
            processed_samples: 0,
            wakeups: 0,
            events_emitted: 0,
            last_tokens: Vec::new(),
            last_hyp: String::new(),
            finished: false,
            cancelled: false,
            failed: None,
            events: VecDeque::new(),
        })
    }

    /// Create an opt-in live-endpointer [`crate::native_commit::LiveCommitAsrStream`] (`--commit-pass`).
    pub fn create_live_commit_stream_with_clock(
        self: &Arc<Self>,
        cfg: &StreamConfig,
        live_cfg: &crate::native_commit::LiveCommitConfig,
        clock: StreamClock,
    ) -> Result<Box<dyn AsrStream>, StreamError> {
        Ok(Box::new(crate::native_commit::LiveCommitAsrStream::new(
            self, cfg, live_cfg, clock,
        )?))
    }
}

impl Backend for Arc<NativeEngineBackend> {
    fn capabilities(&self) -> BackendCaps {
        BackendCaps {
            name: self.bundle_id(),
            supports_batch_step: true,
            supports_partial_push: false,
            supports_commit_policy: true,
            chunk_samples: self.engine.model.arch.chunk * 640,
            right_context_samples: 0,
            cpu_only_verified: verify_cpu_only_process(),
        }
    }

    fn create_stream(&self, cfg: &StreamConfig) -> Result<Box<dyn AsrStream>, StreamError> {
        Ok(NativeEngineBackend::create_stream_with_clock(
            self,
            cfg,
            StreamClock::real(),
        ))
    }

    fn create_stream_with_clock(
        &self,
        cfg: &StreamConfig,
        clock: StreamClock,
    ) -> Result<Box<dyn AsrStream>, StreamError> {
        Ok(NativeEngineBackend::create_stream_with_clock(
            self, cfg, clock,
        ))
    }
}

#[path = "native_engine_stream.rs"]
mod stream;
use stream::NativeEngineAsrStream;

#[cfg(test)]
#[path = "native_engine_tests.rs"]
mod tests;
