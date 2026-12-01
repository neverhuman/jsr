//! Read-only ledger, identity and decoded audio verification.
use super::*;

/// Keep the exact payload token that the writer hashed, including its decimal float spelling.
/// The typed envelope is still deserialized separately for every schema and provenance check.
#[derive(Deserialize)]
struct StoredPayload<'a> {
    #[serde(borrow)]
    payload: &'a serde_json::value::RawValue,
}

pub(super) fn expected_profile(dir: &Path) -> Result<Option<String>, LedgerError> {
    let path = storage::confined_path(dir, Path::new("profile.json"))?;
    if !path.exists() {
        return Ok(None);
    }
    let record: crate::profile::ProfileRecord = serde_json::from_slice(&fs::read(path)?)?;
    if record.chain_revision_id != record.device.chain_revision_id() {
        return Err(LedgerError::Integrity(
            "profile microphone-chain identity mismatch".into(),
        ));
    }
    Ok(Some(record.profile_id))
}

pub(super) fn validate_payload(
    payload: &LedgerPayload,
    prior: &[LedgerEntry],
    profile: Option<&str>,
) -> Result<(), LedgerError> {
    if let LedgerPayload::CaptureCommit(rec) = payload {
        if !storage::safe_name(&rec.utt_id)
            || !storage::safe_name(&rec.session_id)
            || !storage::safe_name(&rec.profile_id)
            || profile.is_some_and(|id| id != rec.profile_id)
            || rec.audio_relpath != format!("audio/pcm16k/{}.wav", rec.utt_id)
            || !crate::bank::valid_prompt_split(rec.tier, &rec.family_id, rec.split)
        {
            return Err(LedgerError::Integrity(
                "invalid capture identity, split, or audio path".into(),
            ));
        }
        for old in prior {
            if let LedgerPayload::CaptureCommit(old) = &old.payload {
                if old.family_id == rec.family_id && old.split != rec.split {
                    return Err(LedgerError::Integrity(
                        "prompt family changes its stored partition".into(),
                    ));
                }
                if old.utt_id == rec.utt_id
                    || (old.session_id == rec.session_id && old.attempt_id == rec.attempt_id)
                    || old.profile_id != rec.profile_id
                    || old.chain_revision_id != rec.chain_revision_id
                {
                    return Err(LedgerError::Integrity(
                        "duplicate or mismatched capture identity".into(),
                    ));
                }
            }
        }
    }
    if let LedgerPayload::Undo {
        target_utt_id,
        target_prompt_id,
        ..
    } = payload
    {
        if !prior.iter().any(|e| matches!(&e.payload, LedgerPayload::CaptureCommit(r) if r.utt_id == *target_utt_id && r.prompt_id == *target_prompt_id)) {
            return Err(LedgerError::Integrity("undo refers to unknown capture".into()));
        }
    }
    Ok(())
}

pub(crate) fn read_verified_entries(
    path: &Path,
    audio_root: Option<&Path>,
) -> Result<Vec<LedgerEntry>, LedgerError> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let content = fs::read_to_string(path)?;
    if !content.is_empty() && !content.ends_with('\n') {
        return Err(LedgerError::Uncertain("partial ledger tail".into()));
    }
    let profile = match audio_root {
        Some(root) => expected_profile(root)?,
        None => None,
    };
    let expected_chain = if let Some(root) = audio_root {
        if root.join("profile.json").exists() {
            let profile: crate::profile::ProfileRecord =
                serde_json::from_slice(&fs::read(root.join("profile.json"))?)?;
            Some(profile.chain_revision_id)
        } else {
            None
        }
    } else {
        None
    };
    let mut entries = Vec::new();
    let mut previous = "0".repeat(64);
    for (i, line) in content.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let entry: LedgerEntry = serde_json::from_str(line)?;
        if entry.seq != entries.len() as u64 + 1 || entry.prev_sha256 != previous {
            return Err(LedgerError::HashChain {
                line: i + 1,
                expected: previous,
                found: entry.prev_sha256,
            });
        }
        let stored: StoredPayload<'_> = serde_json::from_str(line)?;
        let mut input = format!("{}:{}:", entry.seq, entry.prev_sha256).into_bytes();
        input.extend_from_slice(stored.payload.get().as_bytes());
        if sha256_hex(&input) != entry.entry_sha256 {
            return Err(LedgerError::Integrity(format!(
                "payload hash mismatch at line {}",
                i + 1
            )));
        }
        validate_payload(&entry.payload, &entries, profile.as_deref())?;
        if let (Some(root), LedgerPayload::CaptureCommit(rec)) = (audio_root, &entry.payload) {
            if expected_chain
                .as_ref()
                .is_some_and(|chain| chain != &rec.chain_revision_id)
            {
                return Err(LedgerError::Integrity(
                    "capture microphone-chain differs from profile".into(),
                ));
            }
            let audio = storage::confined_path(root, Path::new(&rec.audio_relpath))?;
            let bytes = fs::read(audio)?;
            let pcm = strict_wav_pcm(&bytes)?;
            if sha256_hex(&pcm) != rec.audio_sha256 {
                return Err(LedgerError::Integrity("decoded PCM hash mismatch".into()));
            }
        }
        previous = entry.entry_sha256.clone();
        entries.push(entry);
    }
    Ok(entries)
}

pub(crate) fn strict_wav_pcm(bytes: &[u8]) -> Result<Vec<u8>, LedgerError> {
    let wav = ultra_frontend::read_wav_pcm(bytes)?;
    if wav.channels != 1
        || wav.sample_rate_hz != 16000
        || bytes.len() < 44
        || u32::from_le_bytes(bytes[4..8].try_into().expect("header")) as usize + 8 != bytes.len()
    {
        return Err(LedgerError::Integrity(
            "expected complete 16kHz mono PCM16 WAV".into(),
        ));
    }
    // Validate RIFF chunk boundaries rather than accepting the frontend's tolerant truncated-tail decoding.
    let mut pos = 12usize;
    let mut saw_data = false;
    let mut saw_format = false;
    while pos < bytes.len() {
        if pos + 8 > bytes.len() {
            return Err(LedgerError::Integrity("truncated WAV chunk".into()));
        }
        let len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().expect("chunk")) as usize;
        let end = pos
            .checked_add(8)
            .and_then(|n| n.checked_add(len))
            .ok_or_else(|| LedgerError::Integrity("WAV chunk overflow".into()))?;
        if end > bytes.len() {
            return Err(LedgerError::Integrity("truncated WAV data".into()));
        }
        if &bytes[pos..pos + 4] == b"fmt " {
            if saw_format || saw_data || len != 16 {
                return Err(LedgerError::Integrity("invalid PCM format chunk".into()));
            }
            let body = &bytes[pos + 8..end];
            if u16::from_le_bytes(body[0..2].try_into().expect("PCM format")) != 1
                || u16::from_le_bytes(body[2..4].try_into().expect("channels")) != 1
                || u32::from_le_bytes(body[4..8].try_into().expect("sample rate")) != 16000
                || u32::from_le_bytes(body[8..12].try_into().expect("byte rate")) != 32000
                || u16::from_le_bytes(body[12..14].try_into().expect("block alignment")) != 2
                || u16::from_le_bytes(body[14..16].try_into().expect("sample width")) != 16
            {
                return Err(LedgerError::Integrity(
                    "inconsistent PCM16 WAV format".into(),
                ));
            }
            saw_format = true;
        }
        if &bytes[pos..pos + 4] == b"data" {
            if !saw_format || len == 0 {
                return Err(LedgerError::Integrity(
                    "WAV data precedes format or is empty".into(),
                ));
            }
            if saw_data || !len.is_multiple_of(2) {
                return Err(LedgerError::Integrity("invalid PCM data".into()));
            }
            saw_data = true;
        }
        pos = end + (len & 1);
    }
    if !saw_data || !saw_format || pos != bytes.len() {
        return Err(LedgerError::Integrity("invalid RIFF length".into()));
    }
    Ok(wav.samples.iter().flat_map(|s| s.to_le_bytes()).collect())
}

#[cfg(test)]
#[path = "family_tests.rs"]
mod family_tests;
