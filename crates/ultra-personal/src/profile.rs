//! Microphone-specific profile registry, L1 hardware identity hashing, and L2 6-group
//! lightweight acoustic signature verification (noise-canceller & bandwidth-drop aware).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::rate::RateBucket;
use crate::storage;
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
        // A JSON Value always has a compact representation. Never replace an
        // identity with the empty-byte hash if a fallible serializer is added.
        let bytes = canonical.to_string();
        sha256_hex(bytes.as_bytes())[..16].to_owned()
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

pub use lock_state::ProfileMatchState;
mod lock_state;
mod model_binding;
pub use model_binding::{
    ModelBinding, ModelEvaluationProof, ModelRateEvidence, ModelUpdateOutcome,
};

/// Active adapted model generation metadata for a specific `(mic_profile, rate_bucket)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActiveModelSlot {
    pub generation: String,
    pub model_dir: PathBuf,
    pub dev_wer: Option<f64>,
    pub updated_at_ms: u64,
    /// Legacy slots without verified provenance remain visible but are never auto-selected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binding: Option<ModelBinding>,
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

pub use registry::ProfileStore;
mod registry;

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
