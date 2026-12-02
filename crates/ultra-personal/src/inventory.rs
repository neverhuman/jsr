//! Verified, read-only counts of retained recordings in one microphone profile.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::Serialize;

use crate::bank::DataSplit;
use crate::ledger::{
    read_verified_entries, strict_wav_pcm, LedgerEntry, LedgerError, LedgerPayload,
};
use crate::profile::ProfileRecord;
use crate::rate::RateBucket;
use crate::storage;
use crate::text::sha256_hex;

#[derive(Debug, Clone, Serialize)]
pub struct ProfileInventory {
    pub profile_id: String,
    /// All unique durable capture IDs, including withdrawn recordings.
    pub recorded_clips: usize,
    pub active_captures: usize,
    pub withdrawn_captures: usize,
    /// Regular WAV files in audio/pcm16k, including unreferenced WAVs.
    pub wav_files: usize,
    /// Actual lengths of those WAV files; not physical disk allocation.
    pub recording_file_bytes: u64,
    /// Verified PCM samples of all durable captures, including withdrawn clips.
    pub pcm_samples: u64,
    pub audio_seconds: f64,
    /// Stored voiced-duration estimates of active captures, not exact PCM time.
    pub total_voiced_sec: f64,
    /// Active captures, including acoustic_drift; these are not export eligibility totals.
    pub counts_by_rate: BTreeMap<RateBucket, usize>,
    /// Active captures, including acoustic_drift and held-out partitions.
    pub counts_by_split: BTreeMap<DataSplit, usize>,
    pub ledger_sha256: String,
    pub ledger_head: String,
    pub unreferenced_wavs: usize,
}

/// Inspect without acquiring a writer lease, creating directories, reconciling
/// journals or changing permissions. Missing or uncertain data is an error.
pub fn inspect_profile(profile_dir: &Path) -> Result<ProfileInventory, LedgerError> {
    inspect_after_read(profile_dir, || {})
}

// The callback provides a deterministic test barrier for a concurrent durable
// append. Production uses a no-op and performs only filesystem reads.
fn inspect_after_read(
    profile_dir: &Path,
    after_read: impl FnOnce(),
) -> Result<ProfileInventory, LedgerError> {
    require_certain(profile_dir)?;
    let profile_path = storage::confined_path(profile_dir, Path::new("profile.json"))?;
    let ledger_path = storage::confined_path(profile_dir, Path::new("ledger.jsonl"))?;
    let profile_bytes = read_regular(&profile_path)?;
    let ledger_bytes = read_regular(&ledger_path)?;
    let result = (|| {
        let profile: ProfileRecord = serde_json::from_slice(&profile_bytes)?;
        if !storage::safe_name(&profile.profile_id)
            || profile.chain_revision_id != profile.device.chain_revision_id()
        {
            return Err(LedgerError::Integrity(
                "invalid inventory profile identity".into(),
            ));
        }
        let entries = read_verified_entries(&ledger_path, Some(profile_dir))?;
        collect_inventory(profile_dir, profile.profile_id, &entries, &ledger_bytes)
    })();
    after_read();
    require_certain(profile_dir)?;
    // Compare bytes even when verification failed: a concurrent append must be
    // reported as an uncertain observation rather than a corrupt frozen catalog.
    if read_regular(&ledger_path).ok().as_deref() != Some(ledger_bytes.as_slice())
        || read_regular(&profile_path).ok().as_deref() != Some(profile_bytes.as_slice())
    {
        return Err(LedgerError::Uncertain(
            "profile changed during inventory; retry read".into(),
        ));
    }
    result
}

fn require_certain(profile_dir: &Path) -> Result<(), LedgerError> {
    let marker = storage::confined_path(profile_dir, Path::new("UNCERTAIN.json"))?;
    match fs::symlink_metadata(marker) {
        Ok(_) => Err(LedgerError::Uncertain(
            "profile has an unresolved commit marker".into(),
        )),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn read_regular(path: &Path) -> Result<Vec<u8>, LedgerError> {
    if !fs::symlink_metadata(path)?.is_file() {
        return Err(LedgerError::Integrity(
            "inventory requires regular files".into(),
        ));
    }
    Ok(fs::read(path)?)
}

fn collect_inventory(
    profile_dir: &Path,
    profile_id: String,
    entries: &[LedgerEntry],
    ledger_bytes: &[u8],
) -> Result<ProfileInventory, LedgerError> {
    let withdrawn: BTreeSet<_> = entries
        .iter()
        .filter_map(|entry| match &entry.payload {
            LedgerPayload::Undo { target_utt_id, .. } => Some(target_utt_id.as_str()),
            _ => None,
        })
        .collect();
    let mut inventory = ProfileInventory {
        profile_id,
        recorded_clips: 0,
        active_captures: 0,
        withdrawn_captures: 0,
        wav_files: 0,
        recording_file_bytes: 0,
        pcm_samples: 0,
        audio_seconds: 0.0,
        total_voiced_sec: 0.0,
        counts_by_rate: BTreeMap::new(),
        counts_by_split: BTreeMap::new(),
        ledger_sha256: sha256_hex(ledger_bytes),
        ledger_head: entries
            .last()
            .map_or_else(|| "0".repeat(64), |entry| entry.entry_sha256.clone()),
        unreferenced_wavs: 0,
    };
    let mut referenced = BTreeSet::new();
    for entry in entries {
        let LedgerPayload::CaptureCommit(capture) = &entry.payload else {
            continue;
        };
        let path = storage::confined_path(profile_dir, Path::new(&capture.audio_relpath))?;
        let pcm = strict_wav_pcm(&read_regular(&path)?)?;
        if sha256_hex(&pcm) != capture.audio_sha256 {
            return Err(LedgerError::Integrity("inventory PCM hash mismatch".into()));
        }
        let samples = u64::try_from(pcm.len() / 2)
            .map_err(|_| LedgerError::Integrity("inventory sample count overflow".into()))?;
        inventory.pcm_samples = inventory
            .pcm_samples
            .checked_add(samples)
            .ok_or_else(|| LedgerError::Integrity("inventory sample count overflow".into()))?;
        if !referenced.insert(capture.audio_relpath.clone()) {
            return Err(LedgerError::Integrity(
                "duplicate inventory capture audio".into(),
            ));
        }
        inventory.recorded_clips += 1;
        if withdrawn.contains(capture.utt_id.as_str()) {
            inventory.withdrawn_captures += 1;
        } else {
            let voiced = f64::from(capture.rate.voiced_sec);
            if !voiced.is_finite() || voiced < 0.0 {
                return Err(LedgerError::Integrity(
                    "invalid stored voiced duration".into(),
                ));
            }
            inventory.active_captures += 1;
            inventory.total_voiced_sec += voiced;
            *inventory
                .counts_by_rate
                .entry(capture.rate.measured_bucket)
                .or_default() += 1;
            *inventory.counts_by_split.entry(capture.split).or_default() += 1;
        }
    }
    inventory.audio_seconds = inventory.pcm_samples as f64 / 16_000.0;
    let audio_dir = storage::confined_path(profile_dir, Path::new("audio/pcm16k"))?;
    for entry in fs::read_dir(audio_dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            return Err(LedgerError::Integrity(
                "recording directory contains a non-regular file".into(),
            ));
        }
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            return Err(LedgerError::Integrity(
                "recording filename is not UTF-8".into(),
            ));
        };
        if !name.ends_with(".wav") {
            continue; // Temporary files are not WAV storage or durable captures.
        }
        let relative = format!("audio/pcm16k/{name}");
        let path = storage::confined_path(profile_dir, Path::new(&relative))?;
        let bytes = fs::symlink_metadata(path)?.len();
        inventory.wav_files += 1;
        inventory.recording_file_bytes = inventory
            .recording_file_bytes
            .checked_add(bytes)
            .ok_or_else(|| LedgerError::Integrity("recording byte count overflow".into()))?;
        if !referenced.contains(&relative) {
            inventory.unreferenced_wavs += 1;
        }
    }
    Ok(inventory)
}

#[cfg(test)]
#[path = "inventory_tests.rs"]
mod tests;
