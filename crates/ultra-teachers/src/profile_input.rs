//! Read-only native-profile admission. Portable snapshots are immutable inputs, never workspaces.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::Deserialize;
use ultra_personal::{CaptureRecord, LedgerEntry, LedgerPayload};

use crate::TeacherError;

fn refuse(message: impl Into<String>) -> TeacherError {
    TeacherError::Config(message.into())
}

pub fn checked_path(root: &Path, relative: &Path) -> Result<PathBuf, TeacherError> {
    if relative.as_os_str().is_empty()
        || relative
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
        || root
            .components()
            .any(|part| matches!(part, Component::ParentDir))
    {
        return Err(refuse("unsafe native-profile path"));
    }
    let path = root.join(relative);
    let mut prefix = PathBuf::new();
    for part in path.components() {
        prefix.push(part.as_os_str());
        match fs::symlink_metadata(&prefix) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(refuse("native-profile paths must not contain symlinks"))
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(path)
}

fn layout(root: &Path) -> Result<PathBuf, TeacherError> {
    if !root.is_dir() {
        return Err(refuse("native profile directory does not exist"));
    }
    for marker in ["MANIFEST.json", "meta.jsonl", "UNCERTAIN.json"] {
        let path = checked_path(root, Path::new(marker))?;
        if fs::symlink_metadata(path).is_ok() {
            return Err(refuse("portable snapshots and uncertain profiles cannot be teacher workspaces; use a separately verified native profile"));
        }
    }
    for name in [
        "teacher_checks.jsonl",
        "teacher_worker.status.json",
        ".teacher_worker.status.json.tmp",
        "teacher_worker.lock",
    ] {
        let path = checked_path(root, Path::new(name))?;
        if let Ok(meta) = fs::symlink_metadata(path) {
            if !meta.is_file() {
                return Err(refuse("teacher sidecar must be a regular file"));
            }
        }
    }
    let path = checked_path(root, Path::new("ledger.jsonl"))?;
    if !fs::symlink_metadata(&path)?.is_file() {
        return Err(refuse(
            "native profile requires an existing regular ledger.jsonl",
        ));
    }
    Ok(path)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Stored<'a> {
    seq: u64,
    prev_sha256: String,
    entry_sha256: String,
    #[serde(borrow)]
    payload: &'a serde_json::value::RawValue,
}

fn verified_entries(root: &Path) -> Result<Vec<LedgerEntry>, TeacherError> {
    let path = layout(root)?;
    let data = fs::read_to_string(&path)?;
    if !data.is_empty() && !data.ends_with('\n') {
        return Err(refuse(
            "incomplete ledger tail; retry after the capture writer is quiescent",
        ));
    }
    if fs::metadata(path)?.len() != data.len() as u64 {
        return Err(refuse(
            "ledger changed during read; retry after capture is quiescent",
        ));
    }
    let mut entries = Vec::new();
    let mut captures = BTreeMap::<String, CaptureRecord>::new();
    let mut attempts = BTreeSet::new();
    let mut profile_chain: Option<(String, String)> = None;
    let mut family_splits = BTreeMap::new();
    let mut previous = "0".repeat(64);
    for line in data.lines().filter(|line| !line.trim().is_empty()) {
        let raw: Stored<'_> = serde_json::from_str(line)?;
        let entry: LedgerEntry = serde_json::from_str(line)?;
        let mut bytes = format!("{}:{}:", raw.seq, raw.prev_sha256).into_bytes();
        bytes.extend_from_slice(raw.payload.get().as_bytes());
        if raw.seq != entries.len() as u64 + 1
            || raw.prev_sha256 != previous
            || ultra_personal::sha256_hex(&bytes) != raw.entry_sha256
        {
            return Err(refuse(
                "native ledger sequence, link or exact payload hash mismatch",
            ));
        }
        match &entry.payload {
            LedgerPayload::CaptureCommit(cap) => {
                if !safe_name(&cap.utt_id)
                    || !safe_name(&cap.session_id)
                    || !safe_name(&cap.profile_id)
                    || cap.audio_relpath != format!("audio/pcm16k/{}.wav", cap.utt_id)
                    || !is_hash(&cap.audio_sha256)
                    || captures.contains_key(&cap.utt_id)
                    || !attempts.insert((cap.session_id.clone(), cap.attempt_id))
                {
                    return Err(refuse(
                        "invalid capture identity, family split or audio path",
                    ));
                }
                if family_splits
                    .insert(cap.family_id.clone(), cap.split)
                    .is_some_and(|old| old != cap.split)
                {
                    return Err(refuse("prompt family changes its stored partition"));
                }
                let identity = (cap.profile_id.clone(), cap.chain_revision_id.clone());
                if profile_chain.as_ref().is_some_and(|old| old != &identity) {
                    return Err(refuse("mixed profile or microphone-chain captures"));
                }
                profile_chain = Some(identity);
                captures.insert(cap.utt_id.clone(), *cap.clone());
            }
            LedgerPayload::Undo {
                target_utt_id,
                target_prompt_id,
                ..
            } if captures
                .get(target_utt_id)
                .is_none_or(|cap| cap.prompt_id != *target_prompt_id) =>
            {
                return Err(refuse("capture Undo refers to an unknown capture"));
            }
            _ => {}
        }
        previous = raw.entry_sha256;
        entries.push(entry);
    }
    let profile = checked_path(root, Path::new("profile.json"))?;
    if profile.exists() {
        if !fs::symlink_metadata(&profile)?.is_file() {
            return Err(refuse("profile metadata must be a regular file"));
        }
        let record: ultra_personal::ProfileRecord = serde_json::from_slice(&fs::read(profile)?)?;
        if record.chain_revision_id != record.device.chain_revision_id()
            || profile_chain
                .is_some_and(|identity| identity != (record.profile_id, record.chain_revision_id))
        {
            return Err(refuse(
                "profile metadata differs from captured microphone identity",
            ));
        }
    }
    Ok(entries)
}

fn safe_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name != "."
        && !name.contains("..")
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

fn is_hash(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// Refuse malformed or portable inputs before locks, directories, status or cache writes.
pub fn validate_native_profile(root: &Path) -> Result<(), TeacherError> {
    verified_entries(root).map(|_| ())
}

/// Verified active capture projection without opening a writer, migration or reconciliation.
pub fn active_captures(root: &Path) -> Result<Vec<CaptureRecord>, TeacherError> {
    let entries = verified_entries(root)?;
    let undone: BTreeSet<_> = entries
        .iter()
        .filter_map(|entry| match &entry.payload {
            LedgerPayload::Undo { target_utt_id, .. } => Some(target_utt_id.clone()),
            _ => None,
        })
        .collect();
    Ok(entries
        .into_iter()
        .filter_map(|entry| match entry.payload {
            LedgerPayload::CaptureCommit(cap) if !undone.contains(&cap.utt_id) => Some(*cap),
            _ => None,
        })
        .collect())
}

/// The teacher consumes only these verified, owned samples, never an unchecked reopened path.
pub fn verified_pcm(root: &Path, cap: &CaptureRecord) -> Result<Vec<i16>, TeacherError> {
    if cap.audio_relpath != format!("audio/pcm16k/{}.wav", cap.utt_id) || !safe_name(&cap.utt_id) {
        return Err(refuse("unsafe capture audio identity"));
    }
    let path = checked_path(root, Path::new(&cap.audio_relpath))?;
    if !fs::symlink_metadata(&path)?.is_file() {
        return Err(refuse("capture WAV must be a regular file"));
    }
    let bytes = fs::read(path)?;
    validate_wav(&bytes)?;
    let wav = ultra_frontend::read_wav_pcm(&bytes)
        .map_err(|error| TeacherError::Format(error.to_string()))?;
    if wav.channels != 1
        || wav.sample_rate_hz != 16_000
        || wav.samples.is_empty()
        || bytes.len() < 44
        || u32::from_le_bytes(bytes[4..8].try_into().expect("WAV header")) as usize + 8
            != bytes.len()
    {
        return Err(refuse("expected a complete 16kHz mono PCM16 capture WAV"));
    }
    let pcm: Vec<_> = wav
        .samples
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect();
    if ultra_personal::sha256_hex(&pcm) != cap.audio_sha256 {
        return Err(refuse("capture PCM hash differs from immutable capture"));
    }
    Ok(wav.samples)
}

fn validate_wav(bytes: &[u8]) -> Result<(), TeacherError> {
    let invalid = || refuse("expected complete 16kHz mono PCM16 RIFF chunks");
    if bytes.len() < 44
        || &bytes[..4] != b"RIFF"
        || &bytes[8..12] != b"WAVE"
        || u32::from_le_bytes(bytes[4..8].try_into().expect("header")) as usize + 8 != bytes.len()
    {
        return Err(invalid());
    }
    let (mut position, mut format, mut data) = (12usize, false, false);
    while position < bytes.len() {
        if position + 8 > bytes.len() {
            return Err(invalid());
        }
        let len = u32::from_le_bytes(bytes[position + 4..position + 8].try_into().expect("chunk"))
            as usize;
        let end = position
            .checked_add(8)
            .and_then(|start| start.checked_add(len))
            .ok_or_else(invalid)?;
        if end > bytes.len() {
            return Err(invalid());
        }
        let id = &bytes[position..position + 4];
        if id == b"fmt " {
            if format || data || len != 16 {
                return Err(invalid());
            }
            let body = &bytes[position + 8..end];
            if u16::from_le_bytes(body[0..2].try_into().expect("format")) != 1
                || u16::from_le_bytes(body[2..4].try_into().expect("channels")) != 1
                || u32::from_le_bytes(body[4..8].try_into().expect("rate")) != 16000
                || u32::from_le_bytes(body[8..12].try_into().expect("byte rate")) != 32000
                || u16::from_le_bytes(body[12..14].try_into().expect("alignment")) != 2
                || u16::from_le_bytes(body[14..16].try_into().expect("bits")) != 16
            {
                return Err(invalid());
            }
            format = true;
        }
        if id == b"data" {
            if !format || data || len == 0 || !len.is_multiple_of(2) {
                return Err(invalid());
            }
            data = true;
        }
        position = end.checked_add(len & 1).ok_or_else(invalid)?;
    }
    if !format || !data || position != bytes.len() {
        return Err(invalid());
    }
    Ok(())
}

#[cfg(test)]
#[path = "profile_input_tests.rs"]
mod tests;
