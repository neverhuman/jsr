//! Immutable, verified profile metadata and owned playback PCM; no writer opens.
#![forbid(unsafe_code)]
use crate::bank::DataSplit;
use crate::inventory::inspect_profile;
use crate::ledger::{
    read_verified_entries, strict_wav_pcm, CaptureRecord, LedgerError, LedgerPayload,
};
use crate::{storage, text::sha256_hex};
use serde::Serialize;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct CatalogClip {
    pub capture: CaptureRecord,
    pub capture_entry_sha256: String,
    pub withdrawn: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProfileCatalog {
    pub profile_dir: PathBuf,
    pub profile_id: String,
    pub ledger_head: String,
    pub ledger_sha256: String,
    pub clips: Vec<CatalogClip>,
}

/// Read all durable captures, including held-out and withdrawn recordings. Their
/// presence in this catalog does not make them playable or eligible for training.
pub fn read_profile_catalog(profile_dir: &Path) -> Result<ProfileCatalog, LedgerError> {
    let inventory = inspect_profile(profile_dir)?;
    let path = storage::confined_path(profile_dir, Path::new("ledger.jsonl"))?;
    let entries = read_verified_entries(&path, Some(profile_dir))?;
    let withdrawn: BTreeSet<_> = entries
        .iter()
        .filter_map(|entry| match &entry.payload {
            LedgerPayload::Undo { target_utt_id, .. } => Some(target_utt_id.clone()),
            _ => None,
        })
        .collect();
    let mut clips = Vec::new();
    let head = entries
        .last()
        .map_or_else(|| "0".repeat(64), |entry| entry.entry_sha256.clone());
    for entry in entries {
        if let LedgerPayload::CaptureCommit(capture) = entry.payload {
            clips.push(CatalogClip {
                withdrawn: withdrawn.contains(&capture.utt_id),
                capture: *capture,
                capture_entry_sha256: entry.entry_sha256,
            });
        }
    }
    ensure_head(profile_dir, &inventory.ledger_sha256)?;
    if head != inventory.ledger_head {
        return Err(LedgerError::Uncertain(
            "ledger changed while reading catalog".into(),
        ));
    }
    Ok(ProfileCatalog {
        profile_dir: profile_dir.to_path_buf(),
        profile_id: inventory.profile_id,
        ledger_head: head,
        ledger_sha256: inventory.ledger_sha256,
        clips,
    })
}

/// Load original-gain, original-speed PCM owned by the caller. Revalidate immutable
/// capture provenance and the current active training partition before reading.
pub fn load_verified_pcm(profile_dir: &Path, clip: &CatalogClip) -> Result<Vec<i16>, LedgerError> {
    if clip.withdrawn || clip.capture.split != DataSplit::Train {
        return Err(LedgerError::Integrity(
            "only active training recordings are playable".into(),
        ));
    }
    let catalog = read_profile_catalog(profile_dir)?;
    if !catalog.clips.iter().any(|known| {
        !known.withdrawn
            && known.capture_entry_sha256 == clip.capture_entry_sha256
            && known.capture == clip.capture
    }) {
        return Err(LedgerError::Integrity(
            "playback capture identity is stale or mismatched".into(),
        ));
    }
    let path = storage::confined_path(profile_dir, Path::new(&clip.capture.audio_relpath))?;
    let bytes = fs::read(path)?;
    let pcm = strict_wav_pcm(&bytes)?;
    if sha256_hex(&pcm) != clip.capture.audio_sha256 {
        return Err(LedgerError::Integrity("playback PCM hash mismatch".into()));
    }
    ensure_head(profile_dir, &catalog.ledger_sha256)?;
    Ok(pcm
        .chunks_exact(2)
        .map(|sample| i16::from_le_bytes([sample[0], sample[1]]))
        .collect())
}

fn ensure_head(profile_dir: &Path, expected: &str) -> Result<(), LedgerError> {
    let marker = storage::confined_path(profile_dir, Path::new("UNCERTAIN.json"))?;
    if marker.try_exists()? {
        return Err(LedgerError::Uncertain(
            "profile commit is unresolved".into(),
        ));
    }
    let path = storage::confined_path(profile_dir, Path::new("ledger.jsonl"))?;
    if sha256_hex(&fs::read(path)?) != expected {
        return Err(LedgerError::Uncertain(
            "ledger changed during catalog access".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "catalog_tests.rs"]
mod tests;
