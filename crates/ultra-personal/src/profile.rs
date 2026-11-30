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

#[path = "profile_sig.rs"]
mod sig;
pub use sig::AcousticSignature;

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
#[path = "profile_tests.rs"]
mod tests;
