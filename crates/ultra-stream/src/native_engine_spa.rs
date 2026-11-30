//! SP-A sustained native engine runner and status event helpers.

use std::path::PathBuf;
use std::sync::Arc;

use ultra_core::receipt::{HonestyLabel, Partition};
use ultra_engine::Precision;
use ultra_eval::procfs::TreeSampler;

use super::NativeEngineSlotBank;
use crate::api::StreamError;
use crate::contrast::{load_selected_audio, read_loadavg};
use crate::grid_sim::{simulate_grid, DecodeMode, SimParams};
use crate::native_engine::{NativeEngineBackend, NativeEngineLoadConfig};
use crate::scheduler::{finalize_sp_a_result, RealClock, SpAMeta, SpAResult};

#[derive(Debug, Clone)]
pub struct EngineSpAConfig {
    pub weights_dir: PathBuf,
    pub precision: Precision,
    pub threads: i32,
    pub npz_path: PathBuf,
    pub split_name: String,
    pub partition: Partition,
    pub honesty_label: HonestyLabel,
    pub offset: usize,
    pub limit: Option<usize>,
    pub selected_indices: Option<Vec<usize>>,
    pub duration_s: Option<f64>,
    pub streams: usize,
    pub decode: DecodeMode,
    pub max_batch: usize,
    pub max_chunks: usize,
    pub beam: usize,
    /// Full native decode policy (chunk override, beam_max_symbols, beam_margin, compact LM/LODR,
    /// kv_int8, endpoint_reset, live_only) propagated directly into `load_with_config` (`F10`).
    pub decode_config: NativeEngineLoadConfig,
    pub packet_ms: u32,
    pub grid_ms: u32,
    /// Deadline-aware coalescing window in milliseconds (`0` = off, byte-identical legacy mode).
    pub coalesce_ms: u32,
    pub lateness_bound_ms: f64,
    pub paced: bool,
    pub source_commit: String,
    pub hardware_id: String,
    pub completion_status: String,
}

impl EngineSpAConfig {
    /// Merge legacy `max_chunks`/`beam` fields with `decode_config` without dropping LM/chunk knobs.
    pub fn resolved_load_config(&self) -> NativeEngineLoadConfig {
        let mut c = self.decode_config.clone();
        if c.max_chunks <= 1 && self.max_chunks > 1 {
            c.max_chunks = self.max_chunks;
        }
        c.max_chunks = c.max_chunks.clamp(1, 16);
        if c.beam <= 1 && self.beam > 1 {
            c.beam = self.beam;
        }
        c.beam = c.beam.clamp(1, 64);
        c
    }
}

pub(crate) fn engine_status_events(b: &NativeEngineBackend) -> Vec<String> {
    let a = &b.engine.model.arch;
    let eff = b.effective_decode_config();
    let mut evs = vec![
        format!("isa:{}", b.engine.isa.name()),
        format!("int8_source:{}", b.int8_source),
        format!("weights_sha256:{}", a.weights_sha256),
        format!("checkpoint_sha256:{}", a.checkpoint_sha256),
        format!("max_chunks:{}", b.engine.max_chunks),
        format!("beam:{}", b.engine.beam),
        format!("beam_max_symbols:{}", eff.beam_max_symbols),
        format!("chunk:{}", b.engine.chunk),
        format!("numerical_policy:{}", eff.numerical_policy),
        format!("live_only:{}", eff.live_only),
        format!("lm_active:{}", b.engine.lm.is_some()),
        format!("decode_policy_sha256:{}", eff.policy_sha256()),
    ];
    if let Some(lm_sha) = &eff.lm_sha256 {
        evs.push(format!("lm_sha256:{lm_sha}"));
        evs.push(format!("lm_weight:{}", eff.lm_weight));
        evs.push(format!("lodr_weight:{}", eff.lodr_weight));
    }
    if let Some(prep) = &b.engine.model.int8_prepared {
        evs.push(format!("weights_int8_sha256:{}", prep.sha256));
    }
    evs
}

/// Run the fixed-deadline SP-A loop over [`NativeEngineBackend`] and emit a validated receipt.
pub fn run_sp_a_native_engine(cfg: &EngineSpAConfig) -> Result<SpAResult, StreamError> {
    let load_cfg = cfg.resolved_load_config();
    let backend = NativeEngineBackend::load_with_config(
        &cfg.weights_dir,
        cfg.precision,
        cfg.threads,
        true,
        &load_cfg,
    )?;
    let utts = load_selected_audio(
        &cfg.npz_path,
        cfg.offset,
        cfg.limit,
        cfg.selected_indices.as_deref(),
    )?;
    if utts.is_empty() {
        return Err(StreamError::Protocol("empty utterance slice".into()));
    }
    let mut sampler = TreeSampler::new(std::process::id() as i32);
    sampler.sample();
    let load_before = read_loadavg();
    let mut bank = NativeEngineSlotBank::with_start_offset(
        Arc::clone(&backend),
        &utts,
        0,
        cfg.streams,
        Some(&mut sampler),
    );
    let mut clock = RealClock::new()?;
    let sim = simulate_grid(
        &mut bank,
        &SimParams {
            streams: cfg.streams,
            decode: cfg.decode,
            max_batch: cfg.max_batch,
            packet_ms: cfg.packet_ms,
            grid_ms: cfg.grid_ms,
            coalesce_ms: cfg.coalesce_ms,
            paced: cfg.paced,
            duration_s: cfg.duration_s,
        },
        &mut clock,
    )?;
    let forced = bank.forced_advances;
    if let Some(err) = bank.last_error.take() {
        return Err(err);
    }
    drop(bank);
    sampler.sample();
    let res_sum = sampler.summary();
    let load_after = read_loadavg();
    let mut res = finalize_sp_a_result(
        SpAMeta {
            driver: "rust-ultra-engine-v1".into(),
            sherpa_ver: "n/a".into(),
            ort_ver: "none".into(),
            model_id: backend.bundle_id(),
            precision: cfg.precision.as_str().into(),
            threads: cfg.threads,
            tail_pad_s: 0.0,
            npz_path: cfg.npz_path.clone(),
            split_name: cfg.split_name.clone(),
            partition: cfg.partition,
            honesty_label: cfg.honesty_label,
            offset: cfg.offset,
            limit: cfg.limit,
            selected_indices: cfg.selected_indices.clone(),
            duration_s: cfg.duration_s,
            streams: cfg.streams,
            decode: cfg.decode,
            max_batch: cfg.max_batch,
            packet_ms: cfg.packet_ms,
            grid_ms: cfg.grid_ms,
            lateness_bound_ms: cfg.lateness_bound_ms,
            paced: cfg.paced,
            source_commit: cfg.source_commit.clone(),
            hardware_id: cfg.hardware_id.clone(),
            cap_hits: Some(forced),
            completion_status: cfg.completion_status.clone(),
            validate_evidence: true,
        },
        &utts,
        sim,
        res_sum.max_threads,
        res_sum.peak_rss_bytes,
        load_before,
        load_after,
    )?;
    res.receipt
        .status_events
        .extend(engine_status_events(&backend));
    if cfg.coalesce_ms > 0 {
        res.receipt
            .status_events
            .push(format!("coalesce_ms:{}", cfg.coalesce_ms));
    }
    Ok(res)
}
