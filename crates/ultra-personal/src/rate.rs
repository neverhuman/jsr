//! Speaking-rate telemetry (WPM, syllables/sec, BPE tokens/sec), multi-rate model buckets
//! (`normal`, `fast`, `turbo`, `all`), and rate-adaptive endpointing & quality ceilings.
#![forbid(unsafe_code)]

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::text::{estimate_bpe500_tokens, estimate_syllables, normalise_words};

/// Sample rate expected by Isosyll's acoustic frontend (16 kHz mono PCM16).
pub const SAMPLE_RATE_HZ: u32 = 16_000;
/// Encoder output rate after 4x Conv2d stem subsampling (25 Hz = 40 ms/frame).
pub const ENCODER_FRAME_HZ: f32 = 25.0;

/// Target or measured speaking-rate bucket for stratified capture and multi-rate models.
#[derive(
    Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum RateBucket {
    /// Conversational / natural reading (`< 195 WPM`).
    #[default]
    Normal,
    /// Brisk rapid reading (`195..265 WPM`).
    Fast,
    /// Speed-pushed / very-fast reading (`>= 265 WPM`, up to ~510 WPM).
    Turbo,
    /// Unified model trained across all rate buckets (model selection target only).
    All,
}

impl RateBucket {
    /// Buckets selectable as active training targets in the TUI (`f` key cycles these).
    pub const CAPTURE_TARGETS: [Self; 3] = [Self::Normal, Self::Fast, Self::Turbo];
    /// All model-registry buckets including the unified control arm.
    pub const MODEL_BUCKETS: [Self; 4] = [Self::Normal, Self::Fast, Self::Turbo, Self::All];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Fast => "fast",
            Self::Turbo => "turbo",
            Self::All => "all",
        }
    }

    pub fn display_badge(self) -> &'static str {
        match self {
            Self::Normal => "NORMAL <195 WPM",
            Self::Fast => "FAST 195-265 WPM",
            Self::Turbo => "TURBO >265 WPM",
            Self::All => "ALL-RATE",
        }
    }

    pub fn cycle_target(self) -> Self {
        match self {
            Self::Normal => Self::Fast,
            Self::Fast => Self::Turbo,
            Self::Turbo | Self::All => Self::Normal,
        }
    }

    /// Classify an objective measured WPM into a capture rate bucket.
    pub fn from_wpm(wpm: f32) -> Self {
        if wpm >= 265.0 {
            Self::Turbo
        } else if wpm >= 195.0 {
            Self::Fast
        } else {
            Self::Normal
        }
    }

    /// Default adaptive endpointing & acceptance parameters tuned for this speaking rate.
    pub fn policy(self) -> RatePolicy {
        match self {
            Self::Normal | Self::All => RatePolicy {
                completion_hangover_ms: 400,
                mid_prompt_hangover_ms: 1_100,
                min_voiced_sec: 0.35,
                max_plausible_wpm: 280.0,
                zone_b_char_sim_min: 0.55,
                max_sym_per_frame: 3,
            },
            Self::Fast => RatePolicy {
                completion_hangover_ms: 280,
                mid_prompt_hangover_ms: 900,
                min_voiced_sec: 0.30,
                max_plausible_wpm: 380.0,
                zone_b_char_sim_min: 0.50,
                max_sym_per_frame: 4,
            },
            Self::Turbo => RatePolicy {
                completion_hangover_ms: 200,
                mid_prompt_hangover_ms: 750,
                min_voiced_sec: 0.25,
                max_plausible_wpm: 510.0,
                zone_b_char_sim_min: 0.45,
                max_sym_per_frame: 5,
            },
        }
    }
}

impl fmt::Display for RateBucket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for RateBucket {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "normal" | "norm" | "standard" => Ok(Self::Normal),
            "fast" | "quick" => Ok(Self::Fast),
            "turbo" | "very-fast" | "very_fast" | "veryfast" | "max" => Ok(Self::Turbo),
            "all" | "unified" | "multi" => Ok(Self::All),
            _ => Err(format!(
                "invalid rate bucket '{s}'; expected normal|fast|turbo|all"
            )),
        }
    }
}

/// Rate-aware endpointing, quality, and decode policy settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RatePolicy {
    /// Trailing silence (ms) after prompt end-of-sentence reached.
    pub completion_hangover_ms: u32,
    /// Trailing silence (ms) tolerated mid-sentence before endpointing.
    pub mid_prompt_hangover_ms: u32,
    /// Minimum voiced speech duration (seconds) to avoid cough/click false saves.
    pub min_voiced_sec: f32,
    /// Upper WPM plausibility bound (relaxed up to 510 WPM in `Turbo` mode).
    pub max_plausible_wpm: f32,
    /// Minimum character similarity for Zone B close-match default-save.
    pub zone_b_char_sim_min: f64,
    /// Recommended RNN-T max symbols per 40 ms encoder frame for `POLICY.json`.
    pub max_sym_per_frame: u32,
}

/// Measured speaking-rate and 25 Hz encoder-density metrics for a single take.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RateMetrics {
    pub words: usize,
    pub syllables: usize,
    pub est_bpe_tokens: usize,
    pub voiced_sec: f32,
    pub total_sec: f32,
    pub wpm: f32,
    pub syllables_per_sec: f32,
    pub bpe_tokens_per_sec: f32,
    pub measured_bucket: RateBucket,
    /// True if estimated BPE tokens fit comfortably inside 25 Hz encoder frames for aux CTC loss.
    /// When false (ultra-fast bursts), the trainer masks aux CTC and preserves full RNN-T loss.
    pub ctc_feasible_25hz: bool,
}

/// Estimate active voiced duration (seconds) by trimming leading/trailing quiet frames
/// from 16 kHz mono PCM16 using a 20 ms frame RMS energy envelope.
pub fn estimate_voiced_duration_sec(pcm_16k: &[i16]) -> f32 {
    const FRAME_LEN: usize = 320; // 20 ms @ 16 kHz
    if pcm_16k.len() < FRAME_LEN {
        return pcm_16k.len() as f32 / SAMPLE_RATE_HZ as f32;
    }

    let mut frame_rms_db = Vec::with_capacity(pcm_16k.len() / FRAME_LEN);
    for frame in pcm_16k.chunks_exact(FRAME_LEN) {
        let mut sq = 0.0_f64;
        for &s in frame {
            let x = f64::from(s) / 32768.0;
            sq += x * x;
        }
        let rms = (sq / FRAME_LEN as f64).sqrt().max(1e-6);
        frame_rms_db.push((20.0 * rms.log10()) as f32);
    }

    let mut sorted = frame_rms_db.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let floor_db = sorted[sorted.len() / 10]; // 10th percentile noise floor
    let peak_db = *sorted.last().unwrap_or(&-60.0);
    // Active speech threshold: max(floor + 8 dB, peak - 26 dB), floored at -52 dBFS.
    let thresh_db = (floor_db + 8.0).max(peak_db - 26.0).max(-52.0);

    let first = frame_rms_db.iter().position(|&db| db >= thresh_db);
    let last = frame_rms_db.iter().rposition(|&db| db >= thresh_db);
    match (first, last) {
        (Some(f), Some(l)) if l >= f => ((l - f + 1) * FRAME_LEN) as f32 / SAMPLE_RATE_HZ as f32,
        _ => 0.0,
    }
}

/// Compute objective speaking-rate metrics from a prompt's spoken text and captured 16 kHz PCM16.
pub fn measure_rate(spoken_text: &str, pcm_16k: &[i16]) -> RateMetrics {
    let words = normalise_words(spoken_text).len();
    let syllables = estimate_syllables(spoken_text);
    let est_bpe_tokens = estimate_bpe500_tokens(spoken_text);
    let total_sec = pcm_16k.len() as f32 / SAMPLE_RATE_HZ as f32;
    let voiced_raw = estimate_voiced_duration_sec(pcm_16k);
    let voiced_sec = if voiced_raw > 0.05 {
        voiced_raw
    } else {
        total_sec
    };
    let denom = voiced_sec.max(0.10);
    let wpm = (words as f32 / denom) * 60.0;
    let syllables_per_sec = syllables as f32 / denom;
    let bpe_tokens_per_sec = est_bpe_tokens as f32 / denom;
    let enc_frames = (total_sec * ENCODER_FRAME_HZ).floor() as usize;
    // Conservative CTC feasibility margin (accounts for repeated adjacent BPE blanks).
    let ctc_feasible_25hz = enc_frames >= est_bpe_tokens.saturating_add(est_bpe_tokens / 4).max(1);

    RateMetrics {
        words,
        syllables,
        est_bpe_tokens,
        voiced_sec,
        total_sec,
        wpm,
        syllables_per_sec,
        bpe_tokens_per_sec,
        measured_bucket: RateBucket::from_wpm(wpm),
        ctc_feasible_25hz,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_tone_with_silence(pre_ms: usize, speech_ms: usize, post_ms: usize) -> Vec<i16> {
        let mut out = vec![0i16; pre_ms * 16];
        for i in 0..(speech_ms * 16) {
            let phase = (i as f32) * 2.0 * std::f32::consts::PI * 220.0 / 16_000.0;
            out.push((phase.sin() * 8_000.0) as i16);
        }
        out.extend(std::iter::repeat_n(0i16, post_ms * 16));
        out
    }

    #[test]
    fn rate_measurement_trims_padding_and_buckets_accurately() {
        // 8 words in 3.0 s voiced (+ 500 ms pre/post silence) -> 160 WPM (Normal)
        let normal_pcm = synth_tone_with_silence(500, 3_000, 500);
        let m_norm = measure_rate("the birch canoe slid on the smooth planks", &normal_pcm);
        assert!((m_norm.voiced_sec - 3.0).abs() < 0.08);
        assert!((m_norm.wpm - 160.0).abs() < 8.0);
        assert_eq!(m_norm.measured_bucket, RateBucket::Normal);
        assert!(m_norm.ctc_feasible_25hz);

        // 10 words in 1.8 s voiced -> 333 WPM (Turbo!)
        let turbo_pcm = synth_tone_with_silence(300, 1_800, 300);
        let m_turbo = measure_rate(
            "deploy the canary build to staging before friday afternoon please",
            &turbo_pcm,
        );
        assert!(m_turbo.wpm > 300.0);
        assert_eq!(m_turbo.measured_bucket, RateBucket::Turbo);
    }

    #[test]
    fn rate_bucket_roundtrips_and_cycles() {
        assert_eq!(
            "very-fast".parse::<RateBucket>().unwrap(),
            RateBucket::Turbo
        );
        assert_eq!("normal".parse::<RateBucket>().unwrap(), RateBucket::Normal);
        assert_eq!("all".parse::<RateBucket>().unwrap(), RateBucket::All);
        assert_eq!(RateBucket::Normal.cycle_target(), RateBucket::Fast);
        assert_eq!(RateBucket::Fast.cycle_target(), RateBucket::Turbo);
        assert_eq!(RateBucket::Turbo.cycle_target(), RateBucket::Normal);
    }
}
