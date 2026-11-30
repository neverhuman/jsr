//! Microphone-specific profile registry, L1 hardware identity hashing, and L2 6-group
//! lightweight acoustic signature verification (noise-canceller & bandwidth-drop aware).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::rate::RateBucket;
use crate::text::sha256_hex;

/// Errors returned by personal profile storage and acoustic locking.
#[derive(Debug, Error)]
pub enum ProfileError {
    #[error("profile I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("profile JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("profile '{0}' not found")]
    NotFound(String),
    #[error("invalid profile identifier '{0}'")]
    InvalidId(String),
}

/// L1 hardware & capture-chain identity for a specific microphone setup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceIdentity {
    pub os: String,
    pub backend: String,
    /// Stable OS endpoint identifier (e.g. CoreAudio UID, ALSA `hw:CARD,DEV`, Pulse source).
    pub device_id: Option<String>,
    pub device_name: String,
    pub sample_rate_hz: u32,
    pub channels: u16,
    pub sample_format: String,
    pub channel_policy: String,
}

impl DeviceIdentity {
    /// Deterministic 16-hex-char SHA-256 over canonical hardware + format parameters.
    pub fn chain_revision_id(&self) -> String {
        let canonical = serde_json::json!({
            "os": self.os,
            "backend": self.backend,
            "device_id": self.device_id,
            "device_name": self.device_name,
            "sample_rate_hz": self.sample_rate_hz,
            "channels": self.channels,
            "sample_format": self.sample_format,
            "channel_policy": self.channel_policy,
        });
        let bytes = serde_json::to_vec(&canonical).unwrap_or_default();
        sha256_hex(&bytes)[..16].to_owned()
    }

    /// URL/filesystem-safe slug derived from speaker + mic name + chain revision prefix.
    pub fn default_profile_id(&self, speaker_slug: &str) -> String {
        let spk = sanitize_slug(speaker_slug);
        let mic = sanitize_slug(&self.device_name);
        let rev = &self.chain_revision_id()[..8];
        let mic_short: String = mic.chars().take(20).collect();
        format!("{spk}--{mic_short}-{rev}")
    }
}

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

/// Live microphone & acoustic lock state displayed in the TUI Self-Train header.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ProfileMatchState {
    Uncalibrated,
    Locked { score: f32 },
    SoftDrift { score: f32, reason: String },
    Mismatch { reason: String },
}

impl ProfileMatchState {
    pub fn is_mismatch(&self) -> bool {
        matches!(self, Self::Mismatch { .. })
    }

    pub fn is_drift(&self) -> bool {
        matches!(self, Self::SoftDrift { .. })
    }

    pub fn badge(&self) -> String {
        match self {
            Self::Uncalibrated => "CALIBRATING".to_owned(),
            Self::Locked { score } => format!("LOCKED {:.0}%", score * 100.0),
            Self::SoftDrift { reason, .. } => format!("DRIFT: {reason}"),
            Self::Mismatch { reason } => format!("MISMATCH: {reason}"),
        }
    }
}

/// Active adapted model generation metadata for a specific `(mic_profile, rate_bucket)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActiveModelSlot {
    pub generation: String,
    pub model_dir: PathBuf,
    pub dev_wer: Option<f64>,
    pub updated_at_ms: u64,
}

/// Persisted microphone-locked personal profile (`profile.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileRecord {
    pub schema_version: u32,
    pub profile_id: String,
    pub speaker_id: String,
    pub display_name: String,
    pub chain_revision_id: String,
    pub device: DeviceIdentity,
    pub acoustic: Option<AcousticSignature>,
    pub created_at_ms: u64,
    /// Active adapted model bundles keyed by rate bucket (`normal`, `fast`, `turbo`, `all`).
    #[serde(default)]
    pub active_models: BTreeMap<RateBucket, ActiveModelSlot>,
}

impl ProfileRecord {
    pub fn new(speaker_id: impl Into<String>, device: DeviceIdentity, created_at_ms: u64) -> Self {
        let speaker_id = speaker_id.into();
        let chain_revision_id = device.chain_revision_id();
        let profile_id = device.default_profile_id(&speaker_id);
        let display_name = format!("{} ({})", speaker_id, device.device_name);
        Self {
            schema_version: 1,
            profile_id,
            speaker_id,
            display_name,
            chain_revision_id,
            device,
            acoustic: None,
            created_at_ms,
            active_models: BTreeMap::new(),
        }
    }

    /// Check L1 hardware identity first, then L2 acoustic signature if calibrated.
    pub fn verify_device_and_audio(
        &self,
        live_device: &DeviceIdentity,
        live_sig: Option<&AcousticSignature>,
    ) -> ProfileMatchState {
        if live_device.chain_revision_id() != self.chain_revision_id {
            return ProfileMatchState::Mismatch {
                reason: format!(
                    "device changed: '{}' ({}Hz) != '{}'",
                    live_device.device_name, live_device.sample_rate_hz, self.device.device_name
                ),
            };
        }
        match (&self.acoustic, live_sig) {
            (Some(ref_sig), Some(live)) => ref_sig.compare(live),
            (Some(_), None) => ProfileMatchState::Locked { score: 1.0 },
            (None, _) => ProfileMatchState::Uncalibrated,
        }
    }
}

/// Filesystem registry managing strictly isolated per-microphone profiles.
#[derive(Debug, Clone)]
pub struct ProfileStore {
    root: PathBuf,
}

impl ProfileStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Resolve default personal data root: `$ISOSYLL_PERSONAL_DIR` -> OS standard user data dir.
    pub fn default_root() -> PathBuf {
        if let Ok(p) = std::env::var("ISOSYLL_PERSONAL_DIR") {
            if !p.trim().is_empty() {
                return PathBuf::from(p);
            }
        }
        #[cfg(target_os = "macos")]
        {
            if let Ok(home) = std::env::var("HOME") {
                return PathBuf::from(home)
                    .join("Library")
                    .join("Application Support")
                    .join("isosyll")
                    .join("personal");
            }
        }
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("isosyll").join("personal");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("isosyll")
                .join("personal");
        }
        PathBuf::from(".isosyll-personal")
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn profiles_dir(&self) -> PathBuf {
        self.root.join("profiles")
    }

    pub fn profile_dir(&self, profile_id: &str) -> Result<PathBuf, ProfileError> {
        validate_profile_id(profile_id)?;
        Ok(self.profiles_dir().join(profile_id))
    }

    /// Save `profile.json` atomically (`tmp` + `rename`) and ensure profile subdirectories exist.
    pub fn save_profile(&self, record: &ProfileRecord) -> Result<PathBuf, ProfileError> {
        let dir = self.profile_dir(&record.profile_id)?;
        fs::create_dir_all(dir.join("audio").join("pcm16k"))?;
        fs::create_dir_all(dir.join("snapshots"))?;
        fs::create_dir_all(dir.join("gens"))?;
        let path = dir.join("profile.json");
        let tmp = dir.join("profile.json.tmp");
        let bytes = serde_json::to_vec_pretty(record)?;
        fs::write(&tmp, bytes)?;
        fs::rename(&tmp, &path)?;
        Ok(dir)
    }

    pub fn load_profile(&self, profile_id: &str) -> Result<ProfileRecord, ProfileError> {
        let dir = self.profile_dir(profile_id)?;
        let path = dir.join("profile.json");
        if !path.exists() {
            return Err(ProfileError::NotFound(profile_id.to_owned()));
        }
        let bytes = fs::read(path)?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    pub fn list_profiles(&self) -> Result<Vec<ProfileRecord>, ProfileError> {
        let dir = self.profiles_dir();
        if !dir.exists() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path().join("profile.json");
            if path.is_file() {
                if let Ok(bytes) = fs::read(&path) {
                    if let Ok(rec) = serde_json::from_slice::<ProfileRecord>(&bytes) {
                        out.push(rec);
                    }
                }
            }
        }
        out.sort_by(|a, b| a.profile_id.cmp(&b.profile_id));
        Ok(out)
    }

    /// Find an existing profile matching exact L1 `chain_revision_id`, or create a new isolated one.
    pub fn open_or_create_for_device(
        &self,
        speaker_id: &str,
        device: DeviceIdentity,
        now_ms: u64,
    ) -> Result<ProfileRecord, ProfileError> {
        let target_rev = device.chain_revision_id();
        for prof in self.list_profiles()? {
            if prof.chain_revision_id == target_rev && prof.speaker_id == speaker_id {
                return Ok(prof);
            }
        }
        let rec = ProfileRecord::new(speaker_id, device, now_ms);
        self.save_profile(&rec)?;
        Ok(rec)
    }
}

fn validate_profile_id(id: &str) -> Result<(), ProfileError> {
    if id.is_empty()
        || id.len() > 96
        || id.contains("..")
        || !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err(ProfileError::InvalidId(id.to_owned()));
    }
    Ok(())
}

fn sanitize_slug(raw: &str) -> String {
    let mut s = String::new();
    let mut prev_dash = false;
    for c in raw.chars() {
        if c.is_ascii_alphanumeric() {
            s.push(c.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !s.is_empty() {
            s.push('-');
            prev_dash = true;
        }
    }
    let trimmed = s.trim_matches('-').to_owned();
    if trimmed.is_empty() {
        "default".to_owned()
    } else {
        trimmed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_device(name: &str, rate: u32) -> DeviceIdentity {
        DeviceIdentity {
            os: "linux".into(),
            backend: "pipe".into(),
            device_id: Some("hw:2,0".into()),
            device_name: name.into(),
            sample_rate_hz: rate,
            channels: 1,
            sample_format: "i16".into(),
            channel_policy: "mono".into(),
        }
    }

    fn synth_multitone(freqs: &[f32], amp: f32, gate_silence: bool) -> Vec<i16> {
        let mut out = Vec::with_capacity(16_000);
        for i in 0..16_000 {
            if gate_silence && i < 8_000 {
                out.push(0);
                continue;
            }
            let t = i as f32 / 16_000.0;
            let mut sum = 0.0_f32;
            for &f in freqs {
                sum += (2.0 * std::f32::consts::PI * f * t).sin();
            }
            out.push(((sum / freqs.len() as f32) * amp * 32767.0) as i16);
        }
        out
    }

    #[test]
    fn device_identity_is_deterministic_and_isolates_mics() {
        let a = test_device("Shure MV7", 48_000);
        let b = test_device("Shure MV7", 48_000);
        let c = test_device("AirPods Pro", 16_000);
        assert_eq!(a.chain_revision_id(), b.chain_revision_id());
        assert_ne!(a.chain_revision_id(), c.chain_revision_id());

        let tmp = tempfile::tempdir().unwrap();
        let store = ProfileStore::new(tmp.path());
        let p1 = store
            .open_or_create_for_device("ben", a.clone(), 1000)
            .unwrap();
        let p2 = store.open_or_create_for_device("ben", b, 2000).unwrap();
        let p3 = store.open_or_create_for_device("ben", c, 3000).unwrap();
        assert_eq!(p1.profile_id, p2.profile_id);
        assert_ne!(p1.profile_id, p3.profile_id);
        assert_eq!(store.list_profiles().unwrap().len(), 2);
    }

    #[test]
    fn acoustic_signature_detects_hfp_bandwidth_drop_and_nc_gating() {
        let wideband = synth_multitone(&[400.0, 1200.0, 3900.0, 7000.0], 0.3, false);
        let hfp_narrow = synth_multitone(&[400.0, 1200.0], 0.3, false);
        let gated_nc = synth_multitone(&[400.0, 1200.0, 3900.0, 7000.0], 0.3, true);

        let sig_wide = AcousticSignature::measure_pcm16k(&wideband);
        let sig_hfp = AcousticSignature::measure_pcm16k(&hfp_narrow);
        let sig_nc = AcousticSignature::measure_pcm16k(&gated_nc);

        assert!(sig_wide.bw_rolloff_hz >= 5_400.0);
        assert!(sig_wide.compare(&sig_wide).badge().starts_with("LOCKED"));
        assert!(
            sig_wide.compare(&sig_hfp).is_mismatch(),
            "expected mismatch: wide={sig_wide:?} hfp={sig_hfp:?} cmp={:?}",
            sig_wide.compare(&sig_hfp)
        );
        assert!(sig_nc.gate_frac >= 0.45);
        assert!(sig_nc.snr_db.is_none()); // Honest noise-canceller handling!
    }
}
