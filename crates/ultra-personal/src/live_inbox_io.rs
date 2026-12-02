//! Strict, private (`0600`), symlink-safe, `fsync`'d append-only JSONL and atomic WAV I/O
//! for the per-profile `F1 Cockpit` Live Learn inbox.
#![forbid(unsafe_code)]

use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Write};
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;
use serde::Serialize;
use ultra_frontend::write_wav_pcm16;

use crate::matcher::clipping_fraction;
use crate::rate::{measure_rate, SAMPLE_RATE_HZ};
use crate::text::{normalise_words, sha256_hex};

use super::{
    LiveClipCapture, LiveInboxEvent, LiveInboxRow, LiveTeacherScore, LIVE_INBOX_FILE,
    LIVE_INBOX_SCHEMA,
};

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

pub(super) fn reject_symlinks(path: &Path) -> io::Result<()> {
    let mut cur = PathBuf::new();
    for comp in path.components() {
        cur.push(comp.as_os_str());
        match fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(invalid("symlinks are forbidden in live inbox paths"));
            }
            Ok(_) => {}
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

fn ensure_private_dir(dir: &Path) -> io::Result<()> {
    reject_symlinks(dir)?;
    if !dir.exists() {
        let mut builder = DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        builder.mode(0o700);
        builder.create(dir)?;
    }
    Ok(())
}

/// Read all lines of an append-only JSONL file. Missing file returns empty `Vec`.
/// Refuses symlinks, non-regular files, and truncated/malformed JSON rows.
pub(super) fn read_jsonl<T: DeserializeOwned>(path: &Path) -> io::Result<Vec<T>> {
    reject_symlinks(path)?;
    match fs::symlink_metadata(path) {
        Ok(meta) if !meta.is_file() => {
            return Err(invalid("live inbox log must be a regular file"))
        }
        Ok(_) => {}
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(err),
    }
    let raw = fs::read_to_string(path)?;
    if !raw.is_empty() && !raw.ends_with('\n') {
        return Err(invalid(format!(
            "live inbox file '{}' has a truncated final row",
            path.display()
        )));
    }
    let mut out = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let item: T = serde_json::from_str(line).map_err(|err| {
            invalid(format!(
                "invalid live inbox JSON row {} in '{}': {err}",
                idx + 1,
                path.display()
            ))
        })?;
        out.push(item);
    }
    Ok(out)
}

/// Serialize, round-trip validate, and `fsync`-append a single JSONL row with `0600` perms.
pub(super) fn append_jsonl<T: Serialize + DeserializeOwned>(
    path: &Path,
    value: &T,
) -> io::Result<()> {
    let mut line = serde_json::to_string(value).map_err(|err| invalid(err.to_string()))?;
    let _: T = serde_json::from_str(&line).map_err(|err| invalid(err.to_string()))?;
    line.push('\n');

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    ensure_private_dir(parent)?;
    reject_symlinks(path)?;

    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    opts.mode(0o600);
    let mut file = opts.open(path)?;
    #[cfg(unix)]
    file.set_permissions(fs::Permissions::from_mode(0o600))?;
    file.write_all(line.as_bytes())?;
    file.sync_all()?;
    File::open(parent)?.sync_all()?;
    Ok(())
}

/// Atomically write a private JSON status file (`tmp -> fsync -> rename`).
pub(super) fn write_atomic_json<T: Serialize>(path: &Path, value: &T) -> io::Result<()> {
    let bytes = serde_json::to_vec_pretty(value).map_err(|err| invalid(err.to_string()))?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    ensure_private_dir(parent)?;
    reject_symlinks(path)?;
    let tmp = parent.join(format!(
        ".{}.tmp.{}",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("state"),
        std::process::id()
    ));
    let mut opts = OpenOptions::new();
    opts.create(true).write(true).truncate(true);
    #[cfg(unix)]
    opts.mode(0o600);
    let mut file = opts.open(&tmp)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    drop(file);
    fs::rename(&tmp, path)?;
    crate::storage::sync_dir(parent)?;
    Ok(())
}

/// Compute canonical SHA-256 hex digest over little-endian PCM16 samples (matches `ProfileLedger`).
pub(super) fn pcm16_sha256(pcm_16k: &[i16]) -> String {
    let bytes: Vec<u8> = pcm_16k.iter().flat_map(|s| s.to_le_bytes()).collect();
    sha256_hex(&bytes)
}

/// Atomically persist a 16 kHz mono PCM16 WAV clip under `<profile_dir>/live_audio/<clip_id>.wav`.
pub(super) fn write_private_live_wav(
    profile_dir: &Path,
    clip_id: &str,
    pcm_16k: &[i16],
) -> io::Result<(String, String)> {
    let audio_dir = profile_dir.join("live_audio");
    ensure_private_dir(&audio_dir)?;
    let rel = format!("live_audio/{clip_id}.wav");
    let dst = profile_dir.join(&rel);
    if !crate::storage::safe_name(clip_id) {
        return Err(invalid("invalid live clip identifier"));
    }
    let tmp = audio_dir.join(crate::storage::random_id(".tmp_live_")?);
    reject_symlinks(&dst)?;
    reject_symlinks(&tmp)?;
    write_wav_pcm16(&tmp, SAMPLE_RATE_HZ, pcm_16k)
        .map_err(|err| io::Error::other(err.to_string()))?;
    #[cfg(unix)]
    fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600))?;
    File::open(&tmp)?.sync_all()?;
    fs::hard_link(&tmp, &dst)?; // Never replace an earlier durable capture.
    fs::remove_file(&tmp)?; // Only this writer's unpublished temporary alias.
    crate::storage::sync_dir(&audio_dir)?;
    Ok((rel, pcm16_sha256(pcm_16k)))
}

pub(super) fn append_inbox_event(inbox_path: &Path, event: LiveInboxEvent) -> io::Result<()> {
    let row = LiveInboxRow {
        schema: LIVE_INBOX_SCHEMA.to_owned(),
        event,
    };
    append_jsonl(inbox_path, &row)
}

pub(super) fn set_asr_awake_flag(profile_dir: &Path, awake: bool) {
    let path = profile_dir.join(super::LIVE_ASR_AWAKE_FILE);
    if awake {
        let _ = fs::write(&path, b"1\n");
    } else {
        let _ = fs::remove_file(&path);
    }
}

pub(super) fn is_asr_awake(profile_dir: &Path) -> bool {
    profile_dir.join(super::LIVE_ASR_AWAKE_FILE).is_file()
}

/// Resolve the readable WAV path for a live clip: checks temporary `live_audio/<clip_id>.wav`
/// first, then falls back to the immutable ledger WAV (`audio/pcm16k/<utt_id>.wav`) when admitted.
pub(super) fn resolve_clip_wav(
    profile_dir: &Path,
    audio_relpath: &str,
    admitted_utt_id: Option<&str>,
) -> Option<PathBuf> {
    let live = profile_dir.join(audio_relpath);
    if reject_symlinks(&live).is_ok() && live.is_file() {
        return Some(live);
    }
    if let Some(utt_id) = admitted_utt_id {
        let ledger_wav = profile_dir
            .join("audio")
            .join("pcm16k")
            .join(format!("{utt_id}.wav"));
        if reject_symlinks(&ledger_wav).is_ok() && ledger_wav.is_file() {
            return Some(ledger_wav);
        }
    }
    None
}

/// Persist one finalized `F1 Cockpit` utterance to `live_audio/*.wav` + `live_inbox.jsonl`.
/// Designed to run off the UI thread on a bounded background writer thread.
#[allow(clippy::too_many_arguments)]
pub fn persist_clip_to_disk(
    profile_dir: &Path,
    session_id: &str,
    segment_id: u64,
    start_sample: u64,
    end_sample: u64,
    fast_text: &str,
    fast_mean_conf: f32,
    fast_min_conf: f32,
    low_conf_words: Vec<String>,
    pcm_16k: &[i16],
    now_ms: u64,
) -> io::Result<Option<LiveClipCapture>> {
    let words = normalise_words(fast_text);
    if words.is_empty() || pcm_16k.len() < 4_800 {
        return Ok(None);
    }
    let rate = measure_rate(fast_text, pcm_16k);
    let clip_frac = clipping_fraction(pcm_16k);
    let clip_id = crate::storage::random_id("live_")?;
    let (audio_relpath, audio_sha256) = write_private_live_wav(profile_dir, &clip_id, pcm_16k)?;
    let cap = LiveClipCapture {
        clip_id,
        session_id: session_id.to_owned(),
        segment_id,
        start_sample,
        end_sample,
        audio_relpath,
        audio_sha256,
        fast_text: fast_text.trim().to_owned(),
        fast_mean_conf,
        fast_min_conf,
        low_conf_words,
        word_count: words.len(),
        duration_sec: rate.total_sec,
        voiced_sec: rate.voiced_sec,
        clipping_frac: clip_frac,
        wpm: rate.wpm,
        captured_at_ms: now_ms,
    };
    let row = LiveInboxRow {
        schema: LIVE_INBOX_SCHEMA.to_owned(),
        event: LiveInboxEvent::Captured(Box::new(cap.clone())),
    };
    append_jsonl(&profile_dir.join(LIVE_INBOX_FILE), &row)?;
    Ok(Some(cap))
}

#[path = "live_inbox_admission.rs"]
mod admission;
pub(super) use admission::{
    collect_held_out_six_grams, commit_clip_to_ledger, stored_prompt_id, verified_clip_pcm,
};
#[path = "live_inbox_validation.rs"]
mod validation;
pub(super) use validation::{read_validated_inbox, read_validated_scores};
