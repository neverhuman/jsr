//! Acoustic microphone signature (Hann-windowed 8-band Goertzel spectral fingerprint & gate honesty).
#![forbid(unsafe_code)]

use super::ProfileMatchState;
use serde::{Deserialize, Serialize};

/// L2 lightweight 6-group acoustic channel fingerprint computed from 16 kHz mono PCM16.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcousticSignature {
    /// Group 1: 8-band log-energy spectral envelope on voiced frames (0..8 kHz).
    pub speech_band_db: [f32; 8],
    /// Group 2: Approximate -35 dB high-frequency bandwidth rolloff (Hz, catches 3.4k HFP drops).
    pub bw_rolloff_hz: f32,
    /// Group 3: Noise-floor & hardware/OS noise-canceller gate statistics.
    pub noise_floor_dbfs: f32,
    /// Fraction of 20 ms frames at or below -90 dBFS (digital silence from noise-cancelling gates).
    pub gate_frac: f32,
    /// Honest SNR estimate (`None` when `gate_frac > 0.35`, because noise-canceller gates make SNR meaningless).
    pub snr_db: Option<f32>,
    /// Group 4: Level & dynamics stats.
    pub speech_rms_dbfs: f32,
    pub peak_dbfs: f32,
    pub crest_db: f32,
    pub clip_frac: f32,
    /// Group 5: Electrical DC offset in normalized [-1, 1] units.
    pub dc_offset: f32,
    /// Number of utterances averaged into this signature centroid.
    pub sample_count: u64,
}

impl AcousticSignature {
    /// Measure an acoustic signature from a 16 kHz mono PCM16 utterance.
    pub fn measure_pcm16k(pcm: &[i16]) -> Self {
        const FRAME: usize = 320; // 20 ms
        if pcm.is_empty() {
            return Self {
                speech_band_db: [-60.0; 8],
                bw_rolloff_hz: 0.0,
                noise_floor_dbfs: -96.0,
                gate_frac: 1.0,
                snr_db: None,
                speech_rms_dbfs: -96.0,
                peak_dbfs: -96.0,
                crest_db: 0.0,
                clip_frac: 0.0,
                dc_offset: 0.0,
                sample_count: 1,
            };
        }

        let mut dc_sum = 0.0_f64;
        let mut peak = 0.0_f64;
        let mut clip_cnt = 0usize;
        for &s in pcm {
            let x = f64::from(s) / 32768.0;
            dc_sum += x;
            let a = x.abs();
            if a > peak {
                peak = a;
            }
            if s.unsigned_abs() >= 32_440 {
                clip_cnt += 1;
            }
        }
        let dc_offset = (dc_sum / pcm.len() as f64) as f32;
        let peak_dbfs = (20.0 * peak.max(1e-6).log10()) as f32;
        let clip_frac = clip_cnt as f32 / pcm.len() as f32;

        let mut frame_db = Vec::new();
        let mut gate_frames = 0usize;
        for ch in pcm.chunks_exact(FRAME) {
            let mut sq = 0.0_f64;
            for &s in ch {
                let x = f64::from(s) / 32768.0 - f64::from(dc_offset);
                sq += x * x;
            }
            let rms = (sq / FRAME as f64).sqrt().max(1e-6);
            let db = (20.0 * rms.log10()) as f32;
            if db <= -90.0 {
                gate_frames += 1;
            }
            frame_db.push(db);
        }

        let n_frames = frame_db.len().max(1);
        let gate_frac = gate_frames as f32 / n_frames as f32;
        let mut sorted = frame_db.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let noise_floor_dbfs = if sorted.is_empty() {
            -96.0
        } else {
            sorted[sorted.len() / 10]
        };
        let p90_db = if sorted.is_empty() {
            -60.0
        } else {
            sorted[(sorted.len() * 9) / 10]
        };
        let voiced_thresh = if p90_db - noise_floor_dbfs >= 10.0 {
            (noise_floor_dbfs + 8.0).max(p90_db - 22.0).max(-52.0)
        } else {
            // Continuous speech without silence padding (common during rapid-read bursts!).
            (p90_db - 12.0).max(-52.0)
        };

        let mut voiced_sq = 0.0_f64;
        let mut voiced_samples = 0usize;
        let mut band_power = [0.0_f64; 8];
        let mut voiced_frame_cnt = 0usize;

        // 8 broad bands spanning 200..7600 Hz (3 Goertzel taps per band so narrow tones/formants never fall between bins).
        const BAND_TAPS_HZ: [[f64; 3]; 8] = [
            [250.0, 350.0, 450.0],
            [550.0, 700.0, 850.0],
            [1_000.0, 1_200.0, 1_400.0],
            [1_650.0, 1_900.0, 2_150.0],
            [2_500.0, 2_850.0, 3_200.0],
            [3_600.0, 4_000.0, 4_400.0],
            [5_000.0, 5_500.0, 6_000.0],
            [6_500.0, 7_000.0, 7_500.0],
        ];
        const BAND_CENTER_HZ: [f32; 8] = [
            350.0, 700.0, 1_200.0, 1_900.0, 2_850.0, 4_000.0, 5_500.0, 7_000.0,
        ];
        for (idx, ch) in pcm.chunks_exact(FRAME).enumerate() {
            if frame_db.get(idx).copied().unwrap_or(-96.0) < voiced_thresh {
                continue;
            }
            voiced_frame_cnt += 1;
            for &s in ch {
                let x = f64::from(s) / 32768.0 - f64::from(dc_offset);
                voiced_sq += x * x;
                voiced_samples += 1;
            }
            for (b, taps) in BAND_TAPS_HZ.iter().enumerate() {
                let mut sum_p = 0.0_f64;
                for &freq in taps {
                    sum_p += goertzel_power(ch, freq, 16_000.0);
                }
                band_power[b] += sum_p / taps.len() as f64;
            }
        }

        let speech_rms_dbfs = if voiced_samples > 0 {
            let rms = (voiced_sq / voiced_samples as f64).sqrt().max(1e-6);
            (20.0 * rms.log10()) as f32
        } else {
            noise_floor_dbfs
        };
        let crest_db = (peak_dbfs - speech_rms_dbfs).max(0.0);
        let snr_db = if gate_frac > 0.35 || voiced_frame_cnt == 0 {
            None
        } else {
            Some((speech_rms_dbfs - noise_floor_dbfs).max(0.0))
        };

        let mut speech_band_db = [-80.0_f32; 8];
        if voiced_frame_cnt > 0 {
            for b in 0..8 {
                let avg_p = (band_power[b] / voiced_frame_cnt as f64).max(1e-12);
                speech_band_db[b] = (10.0 * avg_p.log10()) as f32;
            }
        }

        let mut bw_rolloff_hz = 0.0_f32;
        if voiced_frame_cnt > 0 {
            let max_band = speech_band_db
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            bw_rolloff_hz = BAND_CENTER_HZ[0];
            for (b, &db) in speech_band_db.iter().enumerate() {
                if db >= max_band - 35.0 {
                    bw_rolloff_hz = BAND_CENTER_HZ[b];
                }
            }
        }

        Self {
            speech_band_db,
            bw_rolloff_hz,
            noise_floor_dbfs,
            gate_frac,
            snr_db,
            speech_rms_dbfs,
            peak_dbfs,
            crest_db,
            clip_frac,
            dc_offset,
            sample_count: 1,
        }
    }

    /// Running mean update during initial profile calibration.
    pub fn merge_calibration(&mut self, other: &Self) {
        let n = self.sample_count as f32;
        let total = (self.sample_count + other.sample_count).max(1) as f32;
        let w_self = n / total;
        let w_other = other.sample_count as f32 / total;
        for b in 0..8 {
            self.speech_band_db[b] =
                self.speech_band_db[b] * w_self + other.speech_band_db[b] * w_other;
        }
        self.bw_rolloff_hz = self.bw_rolloff_hz * w_self + other.bw_rolloff_hz * w_other;
        self.noise_floor_dbfs = self.noise_floor_dbfs * w_self + other.noise_floor_dbfs * w_other;
        self.gate_frac = self.gate_frac * w_self + other.gate_frac * w_other;
        self.speech_rms_dbfs = self.speech_rms_dbfs * w_self + other.speech_rms_dbfs * w_other;
        self.peak_dbfs = self.peak_dbfs * w_self + other.peak_dbfs * w_other;
        self.crest_db = self.crest_db * w_self + other.crest_db * w_other;
        self.clip_frac = self.clip_frac * w_self + other.clip_frac * w_other;
        self.dc_offset = self.dc_offset * w_self + other.dc_offset * w_other;
        self.snr_db = match (self.snr_db, other.snr_db) {
            (Some(a), Some(b)) => Some(a * w_self + b * w_other),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        self.sample_count += other.sample_count;
    }

    /// Compare a live take's acoustic signature against this calibrated profile reference.
    pub fn compare(&self, live: &Self) -> ProfileMatchState {
        // Categorical bandwidth collapse check (e.g. Bluetooth HFP call-codec 3.4 kHz drop).
        if self.bw_rolloff_hz > 3_500.0 && live.bw_rolloff_hz < self.bw_rolloff_hz * 0.65 {
            return ProfileMatchState::Mismatch {
                reason: format!(
                    "bandwidth dropped {:.1} kHz -> {:.1} kHz",
                    self.bw_rolloff_hz / 1000.0,
                    live.bw_rolloff_hz / 1000.0
                ),
            };
        }

        // Mean-centered spectral coloration RMS difference (invariant to overall gain).
        let mean_a: f32 = self.speech_band_db.iter().sum::<f32>() / 8.0;
        let mean_b: f32 = live.speech_band_db.iter().sum::<f32>() / 8.0;
        let mut sq = 0.0_f32;
        for b in 0..8 {
            let da = self.speech_band_db[b] - mean_a;
            let db = live.speech_band_db[b] - mean_b;
            let diff = da - db;
            sq += diff * diff;
        }
        let spec_rms_db = (sq / 8.0).sqrt();
        let gain_delta_db = (live.speech_rms_dbfs - self.speech_rms_dbfs).abs();
        let gate_delta = (live.gate_frac - self.gate_frac).abs();

        // Composite normalized similarity score in [0, 1].
        let z = ((spec_rms_db / 6.0).powi(2) * 0.5
            + (gain_delta_db / 9.0).powi(2) * 0.3
            + (gate_delta / 0.35).powi(2) * 0.2)
            .sqrt();
        let score = (-0.5 * z * z).exp().clamp(0.0, 1.0);

        if score >= 0.72 && gain_delta_db <= 10.0 && spec_rms_db <= 9.0 {
            ProfileMatchState::Locked { score }
        } else if score >= 0.40 {
            let reason = if gain_delta_db > 8.0 {
                format!("level shift {gain_delta_db:+.1} dB")
            } else if gate_delta > 0.30 {
                "noise-gate mode changed".to_owned()
            } else {
                format!("spectral tilt shift ({spec_rms_db:.1} dB)")
            };
            ProfileMatchState::SoftDrift { score, reason }
        } else {
            ProfileMatchState::Mismatch {
                reason: format!(
                    "acoustic mismatch (spec {spec_rms_db:.1} dB, level {gain_delta_db:.1} dB)"
                ),
            }
        }
    }
}

fn goertzel_power(samples: &[i16], freq_hz: f64, sr_hz: f64) -> f64 {
    let n_usize = samples.len();
    if n_usize == 0 {
        return 0.0;
    }
    let n = n_usize as f64;
    let k = (0.5 + (n * freq_hz) / sr_hz).floor();
    let omega = (2.0 * std::f64::consts::PI * k) / n;
    let coeff = 2.0 * omega.cos();
    let mut s_prev = 0.0_f64;
    let mut s_prev2 = 0.0_f64;
    let denom = (n_usize.saturating_sub(1)).max(1) as f64;
    for (idx, &sample) in samples.iter().enumerate() {
        // Hann window suppresses sidelobes below -45 dB so bandwidth rolloff is sharp.
        let win = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * idx as f64 / denom).cos());
        let x = (f64::from(sample) / 32768.0) * win;
        let s = x + coeff * s_prev - s_prev2;
        s_prev2 = s_prev;
        s_prev = s;
    }
    let power = s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2;
    (power / (n * n)).max(0.0)
}
