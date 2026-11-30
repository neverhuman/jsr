//! Decode mode, lateness quantiles, and real-time simulation clock for `grid_sim`.

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::api::StreamError;
use crate::contrast::self_cpu_seconds;

pub const DEFAULT_LATENESS_BOUND_MS: f64 = 800.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecodeMode {
    Single,
    Batch,
}

impl DecodeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Batch => "batch",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatenessQuantiles {
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
    pub last: f64,
    pub first_third_mean: f64,
    pub last_third_mean: f64,
}

/// SP-A Amendment A1 sustainability predicate: drained, finite non-negative quantiles,
/// `p99 <= bound_ms`, and no-growth (`last_third_mean - first_third_mean <= 0.25 * bound_ms`).
pub fn sustains_lateness(lat: &LatenessQuantiles, drained: bool, bound_ms: f64) -> bool {
    let vals = [
        lat.p50,
        lat.p95,
        lat.p99,
        lat.max,
        lat.last,
        lat.first_third_mean,
        lat.last_third_mean,
    ];
    if !drained || !bound_ms.is_finite() || bound_ms <= 0.0 {
        return false;
    }
    if vals.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return false;
    }
    lat.p99 <= bound_ms && (lat.last_third_mean - lat.first_third_mean) <= 0.25 * bound_ms
}

/// Injectable wall/CPU clock for deterministic grid-scheduler probes.
pub trait SimClock {
    fn now_s(&self) -> f64;
    fn sleep_s(&mut self, dt_s: f64);
    fn cpu_s(&self) -> Result<f64, StreamError>;
}

pub(crate) struct RealClock {
    t0: Instant,
    c0: f64,
}

impl RealClock {
    pub(crate) fn new() -> Result<Self, StreamError> {
        Ok(Self {
            t0: Instant::now(),
            c0: self_cpu_seconds()?,
        })
    }
}

impl SimClock for RealClock {
    fn now_s(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }
    fn sleep_s(&mut self, dt_s: f64) {
        if dt_s > 0.0 {
            std::thread::sleep(Duration::from_secs_f64(dt_s));
        }
    }
    fn cpu_s(&self) -> Result<f64, StreamError> {
        Ok((self_cpu_seconds()? - self.c0).max(0.0))
    }
}

/// Abstract stream-bank operations so `simulate_grid` runs identically over `SherpaZipformerBackend`
/// and deterministic fake recognisers in unit tests.
pub trait SimSlotBank {
    fn num_utterances(&self) -> usize;
    fn utt_samples(&self, utt_pos: usize) -> usize;
    fn open_slot(&mut self, slot: usize, utt_pos: usize) -> Result<(), StreamError>;
    fn has_slot(&self, slot: usize) -> bool;
    fn slot_utt(&self, slot: usize) -> usize;
    fn slot_cursor(&self, slot: usize) -> usize;
    fn slot_finished_input(&self, slot: usize) -> bool;
    fn accept_packet(&mut self, slot: usize, max_samples: usize) -> usize;
    fn finish_slot_input(&mut self, slot: usize);
    fn slot_is_ready(&self, slot: usize) -> bool;
    /// Count of currently ready slots (default scans `0..streams` via `slot_is_ready`).
    fn ready_slot_count(&self, streams: usize) -> usize {
        (0..streams).filter(|&s| self.slot_is_ready(s)).count()
    }
    fn decode_ready_step(&mut self, decode: DecodeMode, max_batch: usize) -> (usize, u64);
    fn take_completed_slot(&mut self, slot: usize) -> String;
    fn on_periodic_tick(&mut self) {}
    /// Return and clear any fatal stream error recorded by `accept_packet` or `decode_ready_step`
    /// so `simulate_grid` terminates immediately instead of spinning in a non-progress loop.
    fn take_error(&mut self) -> Option<StreamError> {
        None
    }
}
