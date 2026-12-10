//! Reset-only `Do-No-Harm` acoustic regime estimator (`ultra-frontend::regime`, v6).
//!
//! Contracts:
//! - `#![forbid(unsafe_code)]`, zero heap allocation, zero `libm` calls (uses portable `f64` math),
//!   cross-ISA deterministic, and compact state (`<= 1 KiB` stack footprint).
//! - Classifies incoming audio into [`RegimeRoute::Clean`], [`RegimeRoute::LowLevelZ4`], or
//!   [`RegimeRoute::RobustNoise`] over a bounded initial decision window (e.g., sleep pre-roll +
//!   first 480 ms after wake, or first 2 s of a file segment).
//! - **Hard reset-only switching contract:** once locked for the active utterance, the routing
//!   decision CANNOT change mid-utterance (preventing `Z2`-style duplicate insertions). A new
//!   decision can only begin after [`RegimeEstimator::reset_at_boundary`].
#![forbid(unsafe_code)]

use crate::portable_math::ln_portable_f32;

/// Number of coarse frequency subbands pooled from the 80 pre-log mel energies (10 bins/band).
pub const REGIME_BANDS: usize = 8;
/// Frames per 100 ms smoothing block (at 10 ms hop).
const BLOCK_FRAMES: usize = 10;
/// Number of 100 ms blocks in the 1.5 s minimum-statistics noise-floor ring.
const FLOOR_BLOCKS: usize = 15;
/// Compact quantized dB histogram covering `[-96, 0]` dBFS in 3 dB bins (33 bins).
const HIST_BINS: usize = 33;
const HIST_MIN_DB: f32 = -96.0;
const HIST_STEP_DB: f32 = 3.0;
const FLOOR_BIAS_DB: f32 = 3.0;
const LN10_INV_10: f32 = 4.342_944_8_f32; // 10 / ln(10)

/// Stream-state boundaries where a regime switch is legally permitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResetBoundary {
    ProcessStart,
    SleepGateWake,
    EndpointReset,
    FileSegmentStart,
}

/// Active acoustic route selected at a stream boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RegimeRoute {
    /// Nominal audio: bit-identical clean path.
    #[default]
    Clean,
    /// Very quiet audio: activate segment-locked Z4 level lock (clean expert).
    LowLevelZ4,
    /// Low-SNR noisy audio: route to the noise-trained W4 robust expert.
    RobustNoise,
}

/// Exact f32 bit-pattern thresholds for [`RegimeEstimator`] (fitted on TRAIN only).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegimeConfig {
    /// SNR threshold in dB below which audio routes to [`RegimeRoute::RobustNoise`].
    pub tau_snr_db_bits: u32,
    /// Broadband 95th-percentile level in dBFS below which audio routes to [`RegimeRoute::LowLevelZ4`].
    pub tau_level_db_bits: u32,
    /// Decision window length in 10 ms frames (`148` = 1.0 s pre-roll + 480 ms live; `200` = 2.0 s file).
    pub decision_frames: u16,
}

impl Default for RegimeConfig {
    fn default() -> Self {
        Self {
            // Conservative defaults (TRAIN-calibrated thresholds replace these via config/manifest).
            tau_snr_db_bits: 12.0_f32.to_bits(),
            tau_level_db_bits: (-38.0_f32).to_bits(),
            decision_frames: 148,
        }
    }
}

impl RegimeConfig {
    #[inline]
    pub fn tau_snr_db(&self) -> f32 {
        f32::from_bits(self.tau_snr_db_bits)
    }

    #[inline]
    pub fn tau_level_db(&self) -> f32 {
        f32::from_bits(self.tau_level_db_bits)
    }
}

/// Snapshot of the frozen or current acoustic regime estimate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegimeEstimate {
    pub route: RegimeRoute,
    pub snr_db: f32,
    pub level_db: f32,
    pub locked: bool,
    pub frames_seen: u16,
}

#[inline]
fn energy_to_db(e: f32) -> f32 {
    let clamped = if e > 1e-12 { e } else { 1e-12 };
    LN10_INV_10 * ln_portable_f32(clamped)
}

#[inline]
fn db_to_bin(db: f32) -> usize {
    if db <= HIST_MIN_DB {
        return 0;
    }
    let idx = ((db - HIST_MIN_DB) / HIST_STEP_DB) as usize;
    idx.min(HIST_BINS - 1)
}

#[inline]
fn hist_p95_db(hist: &[u16; HIST_BINS], total: u16) -> f32 {
    if total == 0 {
        return HIST_MIN_DB;
    }
    let target = (u32::from(total) * 95).div_ceil(100).max(1) as u16;
    let mut acc = 0u16;
    for (i, &c) in hist.iter().enumerate() {
        acc = acc.saturating_add(c);
        if acc >= target {
            return HIST_MIN_DB + (i as f32) * HIST_STEP_DB;
        }
    }
    0.0
}

/// Compact (`<= 1 KiB`), allocation-free, reset-only acoustic regime estimator.
#[derive(Debug, Clone)]
pub struct RegimeEstimator {
    cfg: RegimeConfig,
    /// Per-band 100 ms running sum (linear mel energy).
    block_sum: [f32; REGIME_BANDS],
    block_count: u8,
    /// Circular ring of the last `FLOOR_BLOCKS` (1.5 s) 100 ms band energies in dB (`Q0` i8-clamped).
    floor_ring_db: [[i8; REGIME_BANDS]; FLOOR_BLOCKS],
    floor_ring_pos: u8,
    floor_ring_len: u8,
    /// Per-band 95th-percentile running max-envelope & broadband dB histogram (`33 * 2 = 66 B`).
    band_peak_db: [f32; REGIME_BANDS],
    band_p95_ema_db: [f32; REGIME_BANDS],
    broadband_hist: [u16; HIST_BINS],
    frames_seen: u16,
    locked_estimate: Option<RegimeEstimate>,
    last_boundary: ResetBoundary,
}

impl RegimeEstimator {
    pub fn new(cfg: RegimeConfig) -> Self {
        Self {
            cfg,
            block_sum: [0.0; REGIME_BANDS],
            block_count: 0,
            floor_ring_db: [[0; REGIME_BANDS]; FLOOR_BLOCKS],
            floor_ring_pos: 0,
            floor_ring_len: 0,
            band_peak_db: [HIST_MIN_DB; REGIME_BANDS],
            band_p95_ema_db: [HIST_MIN_DB; REGIME_BANDS],
            broadband_hist: [0; HIST_BINS],
            frames_seen: 0,
            locked_estimate: None,
            last_boundary: ResetBoundary::ProcessStart,
        }
    }

    /// Reset estimator state strictly at a permitted stream-state boundary.
    pub fn reset_at_boundary(&mut self, boundary: ResetBoundary) {
        self.block_sum = [0.0; REGIME_BANDS];
        self.block_count = 0;
        self.floor_ring_db = [[0; REGIME_BANDS]; FLOOR_BLOCKS];
        self.floor_ring_pos = 0;
        self.floor_ring_len = 0;
        self.band_peak_db = [HIST_MIN_DB; REGIME_BANDS];
        self.band_p95_ema_db = [HIST_MIN_DB; REGIME_BANDS];
        self.broadband_hist = [0; HIST_BINS];
        self.frames_seen = 0;
        self.locked_estimate = None;
        self.last_boundary = boundary;
    }

    pub fn last_boundary(&self) -> ResetBoundary {
        self.last_boundary
    }

    /// Feed one 10 ms frame of 80 pre-log linear mel energies.
    ///
    /// Once `decision_frames` have elapsed, the returned [`RegimeEstimate`] stays frozen until
    /// [`Self::reset_at_boundary`] is called (zero mid-utterance switching).
    pub fn push_mel_energies(&mut self, mel80: &[f32; 80]) -> RegimeEstimate {
        if let Some(locked) = self.locked_estimate {
            return locked;
        }

        let mut broadband = 0.0f32;
        for b in 0..REGIME_BANDS {
            let mut s = 0.0f32;
            let base = b * 10;
            for j in 0..10 {
                s += mel80[base + j];
            }
            let mean_e = s * 0.1;
            broadband += mean_e;
            self.block_sum[b] += mean_e;

            let db = energy_to_db(mean_e);
            if db > self.band_peak_db[b] {
                self.band_peak_db[b] = db;
            }
            // Fast-attack / slow-release upper envelope approximating the 95th percentile in O(1) memory.
            if self.frames_seen == 0 {
                self.band_p95_ema_db[b] = db;
            } else if db > self.band_p95_ema_db[b] {
                self.band_p95_ema_db[b] =
                    self.band_p95_ema_db[b] + 0.35 * (db - self.band_p95_ema_db[b]);
            } else {
                self.band_p95_ema_db[b] =
                    self.band_p95_ema_db[b] + 0.02 * (db - self.band_p95_ema_db[b]);
            }
        }

        let bb_db = energy_to_db(broadband * (1.0 / REGIME_BANDS as f32));
        let bin = db_to_bin(bb_db);
        self.broadband_hist[bin] = self.broadband_hist[bin].saturating_add(1);

        self.block_count += 1;
        if usize::from(self.block_count) >= BLOCK_FRAMES {
            let pos = usize::from(self.floor_ring_pos);
            for b in 0..REGIME_BANDS {
                let blk_db = energy_to_db(self.block_sum[b] * (1.0 / BLOCK_FRAMES as f32));
                self.floor_ring_db[pos][b] = blk_db.round().clamp(-120.0, 20.0) as i8;
                self.block_sum[b] = 0.0;
            }
            self.block_count = 0;
            self.floor_ring_pos = ((pos + 1) % FLOOR_BLOCKS) as u8;
            if usize::from(self.floor_ring_len) < FLOOR_BLOCKS {
                self.floor_ring_len += 1;
            }
        }

        self.frames_seen = self.frames_seen.saturating_add(1);
        let est = self.compute_estimate(self.frames_seen >= self.cfg.decision_frames);
        if est.locked {
            self.locked_estimate = Some(est);
        }
        est
    }

    /// Force-lock the current estimate (e.g., for short segments < `decision_frames`).
    pub fn finalize_decision(&mut self) -> RegimeEstimate {
        if let Some(locked) = self.locked_estimate {
            return locked;
        }
        let est = self.compute_estimate(true);
        self.locked_estimate = Some(est);
        est
    }

    fn compute_estimate(&self, locked: bool) -> RegimeEstimate {
        let level_db = hist_p95_db(&self.broadband_hist, self.frames_seen);
        // Median of (speech_p95 - floor) across speech bands 2..7 (6 bands).
        let mut snrs = [0.0f32; 6];
        for (idx, b) in (2..REGIME_BANDS).enumerate() {
            let floor_db = if self.floor_ring_len > 0 {
                let mut mn = i8::MAX;
                for r in 0..usize::from(self.floor_ring_len) {
                    if self.floor_ring_db[r][b] < mn {
                        mn = self.floor_ring_db[r][b];
                    }
                }
                f32::from(mn) + FLOOR_BIAS_DB
            } else {
                let cur_mean = if self.block_count > 0 {
                    self.block_sum[b] / f32::from(self.block_count)
                } else {
                    1e-12
                };
                energy_to_db(cur_mean) + FLOOR_BIAS_DB
            };
            snrs[idx] = self.band_p95_ema_db[b] - floor_db;
        }
        // Deterministic insertion sort on 6 elements (no float total_cmp NaN surprises).
        for i in 1..snrs.len() {
            let key = snrs[i];
            let mut j = i;
            while j > 0 && snrs[j - 1] > key {
                snrs[j] = snrs[j - 1];
                j -= 1;
            }
            snrs[j] = key;
        }
        let snr_db = 0.5 * (snrs[2] + snrs[3]);

        let route = if snr_db < self.cfg.tau_snr_db() {
            RegimeRoute::RobustNoise
        } else if level_db < self.cfg.tau_level_db() {
            RegimeRoute::LowLevelZ4
        } else {
            RegimeRoute::Clean
        };

        RegimeEstimate {
            route,
            snr_db,
            level_db,
            locked,
            frames_seen: self.frames_seen,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_footprint_fits_under_1_kib() {
        assert!(
            std::mem::size_of::<RegimeEstimator>() <= 1024,
            "RegimeEstimator size {} > 1024 bytes",
            std::mem::size_of::<RegimeEstimator>()
        );
    }

    #[test]
    fn clean_noisy_and_quiet_routing_and_lock_contract() {
        let cfg = RegimeConfig {
            decision_frames: 40,
            ..RegimeConfig::default()
        };
        let mut est = RegimeEstimator::new(cfg);

        // Clean speech: 15 frames quiet floor (-60 dB) then 25 frames strong speech (-10 dB).
        let quiet = [1e-6_f32; 80];
        let speech = [0.1_f32; 80];
        for _ in 0..15 {
            est.push_mel_energies(&quiet);
        }
        let mut last = est.push_mel_energies(&speech);
        for _ in 0..24 {
            last = est.push_mel_energies(&speech);
        }
        assert!(last.locked);
        assert_eq!(last.route, RegimeRoute::Clean);
        assert!(last.snr_db > 20.0);

        // Mid-utterance heavy noise MUST NOT flip a locked decision!
        let loud_noise = [0.05_f32; 80];
        for _ in 0..50 {
            let after = est.push_mel_energies(&loud_noise);
            assert_eq!(after.route, RegimeRoute::Clean);
            assert!(after.locked);
        }

        // Only an explicit stream reset unlocks a new decision.
        est.reset_at_boundary(ResetBoundary::EndpointReset);
        assert_eq!(est.last_boundary(), ResetBoundary::EndpointReset);
        let mut noisy_est = est.push_mel_energies(&loud_noise);
        for _ in 0..39 {
            noisy_est = est.push_mel_energies(&loud_noise);
        }
        assert!(noisy_est.locked);
        assert_eq!(noisy_est.route, RegimeRoute::RobustNoise);

        // Very quiet speech (-50 dB) with low floor (-80 dB) -> LowLevelZ4.
        est.reset_at_boundary(ResetBoundary::SleepGateWake);
        let vquiet_floor = [1e-8_f32; 80];
        let vquiet_speech = [1e-5_f32; 80];
        for _ in 0..15 {
            est.push_mel_energies(&vquiet_floor);
        }
        let mut low_est = est.push_mel_energies(&vquiet_speech);
        for _ in 0..24 {
            low_est = est.push_mel_energies(&vquiet_speech);
        }
        assert!(low_est.locked);
        assert_eq!(low_est.route, RegimeRoute::LowLevelZ4);
    }
}
