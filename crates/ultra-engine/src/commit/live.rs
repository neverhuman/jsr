//! Helpers supporting non-blocking live-endpointer commit pass workers.

use std::time::Instant;

use super::{ctc_head, drain_stream, CommitConfig, CommitPassSession};
use crate::{Engine, EngineError, Workspace};

/// Snapshotted live-segment payload handed to an async endpoint commit worker.
#[derive(Debug)]
pub struct CommitSnapshot {
    pub provisional: String,
    pub pcm: Vec<i16>,
    pub pcm_truncated: bool,
    pub start_sample: u64,
    pub end_sample: u64,
    pub forced_advances: u64,
}

/// Honest separated wall-clock and thread-CPU timing for a single commit pass (`F09`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CommitTiming {
    pub wall_s: f64,
    pub cpu_s: f64,
}

impl CommitTiming {
    #[inline]
    pub fn wall_ms(self) -> f64 {
        self.wall_s * 1000.0
    }

    #[inline]
    pub fn cpu_ms(self) -> f64 {
        self.cpu_s * 1000.0
    }
}

/// Run a standalone endpoint commit pass over buffered PCM using a cloned [`Engine`]
/// (sharing `Arc<Model>` and `Arc<CommitLm>` with the live stream) and a worker-local [`Workspace`],
/// returning both wall-clock and actual calling-thread CPU time.
pub fn run_commit_pcm_timed(
    commit_engine: &Engine,
    cfg: CommitConfig,
    pcm: &[i16],
    ws: &mut Workspace,
) -> Result<(String, usize, CommitTiming), EngineError> {
    let cpu0 = crate::run_info::thread_cpu_s_or_zero();
    let t0 = Instant::now();
    let (raw, idx, _) =
        ctc_head::decode_commit_segment(commit_engine, pcm, cfg, ws, None, None, None, None)?;
    let wall_s = t0.elapsed().as_secs_f64();
    let cpu1 = crate::run_info::thread_cpu_s_or_zero();
    let cpu_s = (cpu1 - cpu0).max(0.0);
    Ok((raw, idx, CommitTiming { wall_s, cpu_s }))
}

/// Run a standalone endpoint commit pass over buffered PCM, returning `(text, hyp_idx, wall_ms)`.
pub fn run_commit_pcm(
    commit_engine: &Engine,
    cfg: CommitConfig,
    pcm: &[i16],
    ws: &mut Workspace,
) -> Result<(String, usize, f64), EngineError> {
    let (raw, idx, timing) = run_commit_pcm_timed(commit_engine, cfg, pcm, ws)?;
    Ok((raw, idx, timing.wall_ms()))
}

/// Run a standalone endpoint commit pass returning `(text, CommitTrace)` for TUI Commit Surgery.
pub fn run_commit_pcm_traced(
    commit_engine: &Engine,
    cfg: CommitConfig,
    provisional: &str,
    pcm: &[i16],
    ws: &mut Workspace,
) -> Result<(String, crate::telemetry::CommitTrace), EngineError> {
    let (committed, trace, _) =
        run_commit_pcm_traced_words(commit_engine, cfg, provisional, pcm, ws, false)?;
    Ok((committed, trace))
}

/// Run a standalone endpoint commit pass returning `(text, CommitTrace, Vec<WordConfidence>)`.
pub fn run_commit_pcm_traced_words(
    commit_engine: &Engine,
    cfg: CommitConfig,
    provisional: &str,
    pcm: &[i16],
    ws: &mut Workspace,
    want_words: bool,
) -> Result<
    (
        String,
        crate::telemetry::CommitTrace,
        Vec<crate::confidence::WordConfidence>,
    ),
    EngineError,
> {
    let cpu0 = crate::run_info::thread_cpu_s_or_zero();
    let t0 = Instant::now();
    let (raw, idx, width, words) = ctc_head::decode_commit_segment_with_words(
        commit_engine,
        pcm,
        cfg,
        ws,
        None,
        None,
        None,
        None,
        want_words,
    )?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    let cpu_ms = (crate::run_info::thread_cpu_s_or_zero() - cpu0).max(0.0) * 1_000.0;
    let committed = raw.trim().to_owned();
    let revised = committed != provisional.trim();
    let trace = crate::telemetry::CommitTrace {
        provisional: provisional.trim().to_owned(),
        committed: committed.clone(),
        revised,
        first_width: cfg.beam_size,
        final_width: width,
        selected_hyp: idx,
        wall_ms,
        cpu_ms,
    };
    Ok((committed, trace, words))
}

impl CommitPassSession {
    /// Enable or disable opt-in per-token acoustic confidence on both live & commit engines.
    pub fn set_token_confidence(&mut self, on: bool) {
        self.provisional_engine.track_confidence = on;
        self.commit_engine.track_confidence = on;
    }

    /// Honest per-word acoustic + beam posterior confidences for the active provisional stream.
    pub fn live_word_confidences(&self) -> Vec<crate::confidence::WordConfidence> {
        self.provisional_engine.word_confidences(&self.stream)
    }
    /// Real-time acoustic ARPAbet phonemes from the optional sidecar `phone_head.safetensors`.
    pub fn live_phones(&self) -> String {
        if !self.provisional_engine.phonemes_enabled {
            return String::new();
        }
        self.provisional_engine.phones(&self.stream)
    }
    /// Toggle optional acoustic phoneme decoding on the live provisional stream (zero cost when off).
    pub fn set_phonemes_enabled(&mut self, on: bool) {
        self.provisional_engine.set_phonemes_enabled(on);
    }
    /// Whether live acoustic phoneme decoding is currently enabled.
    pub fn phonemes_enabled(&self) -> bool {
        self.provisional_engine.phonemes_enabled
    }
    /// Flush provisional text, take bounded PCM for an async commit worker, and immediately reset
    /// the live provisional stream so subsequent audio ingestion never stalls.
    pub fn take_commit_snapshot(&mut self) -> Result<CommitSnapshot, EngineError> {
        let (start_sample, end_sample) = self.segment_sample_range();
        let (pcm_truncated, forced_advances) =
            (self.seg.pcm_truncated, self.stream.forced_advances());
        self.stream.input_finished();
        drain_stream(&self.provisional_engine, &mut self.stream, &mut self.ws)?;
        let provisional = self.provisional_engine.text(&self.stream);
        let pcm = std::mem::take(&mut self.seg.pcm_buf);
        self.reset_segment();
        Ok(CommitSnapshot {
            provisional,
            pcm,
            pcm_truncated,
            start_sample,
            end_sample,
            forced_advances,
        })
    }
}
