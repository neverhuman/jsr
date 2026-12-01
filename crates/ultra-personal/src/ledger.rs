//! Event-sourced, append-only `fsync`'d JSONL ledger with SHA-256 chain validation,
//! atomic 16 kHz mono WAV persistence, tombstone-aware Undo, and multi-rate snapshot export.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::storage::{self, WriterLease};
use serde::{Deserialize, Serialize};
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use thiserror::Error;

use crate::bank::{DataSplit, PromptTier, SamplingKind};
use crate::matcher::PendingSave;
use crate::rate::{RateBucket, RateMetrics};
use crate::text::sha256_hex;

mod export;
mod verify;
use verify::{expected_profile, validate_payload};
pub(crate) use verify::{read_verified_entries, strict_wav_pcm};

/// Errors returned by ledger persistence or snapshot export.
#[derive(Debug, Error)]
pub enum LedgerError {
    #[error("ledger I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("ledger JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("frontend WAV write error: {0}")]
    Frontend(#[from] ultra_frontend::FrontendError),
    #[error("personal data integrity failure: {0}")]
    Integrity(String),
    #[error("uncertain durable commit; reconcile before retry or export: {0}")]
    Uncertain(String),
    #[error("ledger hash chain broken at line {line}: expected {expected}, found {found}")]
    HashChain {
        line: usize,
        expected: String,
        found: String,
    },
}

/// Durable accepted utterance record written to `ledger.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaptureRecord {
    pub utt_id: String,
    pub attempt_id: u64,
    pub session_id: String,
    pub profile_id: String,
    pub chain_revision_id: String,
    pub prompt_id: String,
    pub family_id: String,
    pub tier: PromptTier,
    pub split: DataSplit,
    pub sampling: Option<SamplingKind>,
    pub display_text: String,
    pub spoken_text: String,
    pub live_hyp: String,
    pub final_hyp: Option<String>,
    pub word_sim: f64,
    pub char_sim: f64,
    pub high_value_error: bool,
    pub acoustic_drift: bool,
    pub target_rate: RateBucket,
    pub rate: RateMetrics,
    /// Relative path inside the profile dir (`audio/pcm16k/<utt_id>.wav`).
    pub audio_relpath: String,
    pub audio_sha256: String,
    pub committed_at_ms: u64,
}

/// Append-only ledger event payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum LedgerPayload {
    CaptureCommit(Box<CaptureRecord>),
    Undo {
        target_utt_id: String,
        target_prompt_id: String,
        reason: String,
        at_ms: u64,
    },
    Skip {
        prompt_id: String,
        at_ms: u64,
    },
    EvalReceipt {
        generation: String,
        rate_bucket: RateBucket,
        dev_wer: f64,
        dev_words: u64,
        promoted: bool,
        at_ms: u64,
    },
}

/// Hash-chained JSONL envelope persisted one line per event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LedgerEntry {
    pub seq: u64,
    pub prev_sha256: String,
    pub entry_sha256: String,
    pub payload: LedgerPayload,
}

/// Active materialized dataset summary for a profile (excluding undone tombstones).
#[derive(Debug, Clone, Default)]
pub struct MaterializedDataset {
    pub captures: Vec<CaptureRecord>,
    pub skipped_prompt_ids: BTreeSet<String>,
    pub undone_utt_ids: BTreeSet<String>,
    pub counts_by_rate: BTreeMap<RateBucket, usize>,
    pub total_voiced_sec: f64,
}

/// Event-sourced dataset ledger anchored to one microphone profile directory.
#[derive(Debug)]
pub struct ProfileLedger {
    profile_dir: PathBuf,
    ledger_path: PathBuf,
    last_seq: u64,
    last_sha256: String,
    _lease: WriterLease,
    uncertain: bool,
}

impl ProfileLedger {
    pub fn open(profile_dir: impl Into<PathBuf>) -> Result<Self, LedgerError> {
        let profile_dir = profile_dir.into();
        let lease = WriterLease::acquire(&profile_dir)?;
        storage::private_dir(&profile_dir.join("audio").join("pcm16k"))?;
        storage::private_dir(&profile_dir.join("snapshots"))?;
        let ledger_path = storage::confined_path(&profile_dir, Path::new("ledger.jsonl"))?;
        let entries = read_verified_entries(&ledger_path, Some(&profile_dir))?;
        let last_seq = entries.last().map_or(0, |e| e.seq);
        let last_sha256 = entries
            .last()
            .map_or_else(|| "0".repeat(64), |e| e.entry_sha256.clone());
        let marker = profile_dir.join("UNCERTAIN.json");
        if marker.exists() {
            let pending: serde_json::Value = serde_json::from_slice(&fs::read(&marker)?)?;
            let take_id = pending.as_str();
            let recovered_take = take_id.filter(|id| *id != "append").filter(|id| {
                entries.iter().any(
                    |e| matches!(&e.payload, LedgerPayload::CaptureCommit(r) if r.utt_id == *id),
                )
            });
            let absent_take = take_id.is_some_and(|id| {
                id != "append"
                    && storage::safe_name(id)
                    && !profile_dir.join(format!("audio/pcm16k/{id}.wav")).exists()
            });
            let recovered_append = pending["seq"].as_u64().is_some_and(|seq| {
                (last_seq == seq && pending["hash"].as_str() == Some(last_sha256.as_str()))
                    || last_seq.checked_add(1) == Some(seq)
            });
            if recovered_take.is_some() || absent_take || recovered_append {
                if ledger_path.exists() {
                    File::open(&ledger_path)?.sync_all()?;
                }
                if let Some(id) = recovered_take {
                    File::open(profile_dir.join(format!("audio/pcm16k/{id}.wav")))?.sync_all()?;
                }
                storage::sync_dir(&profile_dir.join("audio/pcm16k"))?;
                storage::sync_dir(&profile_dir)?;
                fs::remove_file(&marker)?;
                storage::sync_dir(&profile_dir)?;
            } else {
                return Err(LedgerError::Uncertain(pending.to_string()));
            }
        }

        Ok(Self {
            profile_dir,
            ledger_path,
            last_seq,
            last_sha256,
            _lease: lease,
            uncertain: false,
        })
    }

    pub fn profile_dir(&self) -> &Path {
        &self.profile_dir
    }

    pub fn ledger_path(&self) -> &Path {
        &self.ledger_path
    }

    /// Persist audio atomically (`write_wav_pcm16` to `.tmp` -> `fsync` -> `rename`), then
    /// append a hash-chained `CaptureCommit` row with `fsync`.
    pub fn commit_pending(
        &mut self,
        pending: &PendingSave,
        session_id: &str,
        profile_id: &str,
        chain_revision_id: &str,
        committed_at_ms: u64,
    ) -> Result<CaptureRecord, LedgerError> {
        self.ensure_certain()?;
        let entries = read_verified_entries(&self.ledger_path, Some(&self.profile_dir))?;
        if entries.iter().any(|e| matches!(&e.payload, LedgerPayload::CaptureCommit(r) if r.session_id == session_id && r.attempt_id == pending.attempt_id)) {
            return Err(LedgerError::Integrity("duplicate session/attempt identity".into()));
        }
        let pcm_bytes: Vec<u8> = pending
            .pcm_16k
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let audio_sha256 = sha256_hex(&pcm_bytes);
        let utt_id = loop {
            let candidate = storage::random_id("u_")?;
            if !self
                .profile_dir
                .join(format!("audio/pcm16k/{candidate}.wav"))
                .exists()
            {
                break candidate;
            }
        };
        let audio_relpath = format!("audio/pcm16k/{utt_id}.wav");
        let audio_abs = storage::confined_path(&self.profile_dir, Path::new(&audio_relpath))?;
        let tmp_abs = self
            .profile_dir
            .join("audio/pcm16k")
            .join(storage::random_id(".tmp_")?);
        let mut wav = Vec::with_capacity(44 + pcm_bytes.len());
        let data_len = u32::try_from(pcm_bytes.len())
            .map_err(|_| LedgerError::Integrity("audio too long".into()))?;
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&16000u32.to_le_bytes());
        wav.extend_from_slice(&32000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        wav.extend_from_slice(&pcm_bytes);
        storage::check_failure("wav_write")?;
        storage::private_write_new(&tmp_abs, &wav)?;
        if let Err(error) = storage::check_failure("wav_sync") {
            fs::remove_file(&tmp_abs)?;
            return Err(error.into());
        }
        storage::atomic_replace(
            &self.profile_dir.join("UNCERTAIN.json"),
            &serde_json::to_vec(&utt_id)?,
        )?;
        self.uncertain = true;
        fs::hard_link(&tmp_abs, &audio_abs)?;
        fs::remove_file(&tmp_abs)?;
        storage::sync_dir(audio_abs.parent().expect("audio parent"))?;

        let rec = CaptureRecord {
            utt_id,
            attempt_id: pending.attempt_id,
            session_id: session_id.to_owned(),
            profile_id: profile_id.to_owned(),
            chain_revision_id: chain_revision_id.to_owned(),
            prompt_id: pending.prompt.id.clone(),
            family_id: pending.prompt.family_id.clone(),
            tier: pending.prompt.tier,
            split: pending.prompt.split,
            sampling: pending.prompt.sampling,
            display_text: pending.prompt.display_text.clone(),
            spoken_text: pending.prompt.spoken_text.clone(),
            live_hyp: pending.live_hyp.clone(),
            final_hyp: pending.final_hyp.clone(),
            word_sim: pending.word_sim,
            char_sim: pending.char_sim,
            high_value_error: pending.high_value_error,
            acoustic_drift: pending.acoustic_drift,
            target_rate: pending.target_rate,
            rate: pending.rate,
            audio_relpath,
            audio_sha256,
            committed_at_ms,
        };
        self.append_inner(LedgerPayload::CaptureCommit(Box::new(rec.clone())))?;
        fs::remove_file(self.profile_dir.join("UNCERTAIN.json"))?;
        storage::sync_dir(&self.profile_dir)?;
        self.uncertain = false;
        Ok(rec)
    }

    /// Append an `Undo` tombstone withdrawing a previously committed utterance (never mutates history).
    pub fn append_undo(
        &mut self,
        target_utt_id: &str,
        target_prompt_id: &str,
        reason: &str,
        at_ms: u64,
    ) -> Result<(), LedgerError> {
        self.append(LedgerPayload::Undo {
            target_utt_id: target_utt_id.to_owned(),
            target_prompt_id: target_prompt_id.to_owned(),
            reason: reason.to_owned(),
            at_ms,
        })
    }

    pub fn append_skip(&mut self, prompt_id: &str, at_ms: u64) -> Result<(), LedgerError> {
        self.append(LedgerPayload::Skip {
            prompt_id: prompt_id.to_owned(),
            at_ms,
        })
    }

    pub fn ensure_certain(&self) -> Result<(), LedgerError> {
        if self.uncertain || self.profile_dir.join("UNCERTAIN.json").exists() {
            return Err(LedgerError::Uncertain("writer is blocked".into()));
        }
        Ok(())
    }

    pub fn append(&mut self, payload: LedgerPayload) -> Result<(), LedgerError> {
        self.ensure_certain()?;
        self.append_inner(payload)
    }

    fn append_inner(&mut self, payload: LedgerPayload) -> Result<(), LedgerError> {
        let entries = read_verified_entries(&self.ledger_path, Some(&self.profile_dir))?;
        validate_payload(
            &payload,
            &entries,
            expected_profile(&self.profile_dir)?.as_deref(),
        )?;
        if let LedgerPayload::CaptureCommit(rec) = &payload {
            let wav = fs::read(storage::confined_path(
                &self.profile_dir,
                Path::new(&rec.audio_relpath),
            )?)?;
            if sha256_hex(&strict_wav_pcm(&wav)?) != rec.audio_sha256 {
                return Err(LedgerError::Integrity(
                    "new capture PCM differs from ledger payload".into(),
                ));
            }
        }
        let seq = self.last_seq + 1;
        let prev_sha256 = self.last_sha256.clone();
        let payload_json =
            serde_json::value::RawValue::from_string(serde_json::to_string(&payload)?)?;
        let payload_bytes = payload_json.get().as_bytes();
        let mut hash_input = Vec::with_capacity(prev_sha256.len() + payload_bytes.len() + 16);
        hash_input.extend_from_slice(seq.to_string().as_bytes());
        hash_input.push(b':');
        hash_input.extend_from_slice(prev_sha256.as_bytes());
        hash_input.push(b':');
        hash_input.extend_from_slice(payload_bytes);
        let entry_sha256 = sha256_hex(&hash_input);

        // Serialize the payload once, then publish exactly the bytes used for its hash.
        // Re-parsing or re-serializing floating point values is not a ledger hash contract.
        #[derive(Serialize)]
        struct StoredEntry<'a> {
            seq: u64,
            prev_sha256: &'a str,
            entry_sha256: &'a str,
            payload: &'a serde_json::value::RawValue,
        }
        let entry = StoredEntry {
            seq,
            prev_sha256: &prev_sha256,
            entry_sha256: &entry_sha256,
            payload: &payload_json,
        };
        let mut line = serde_json::to_string(&entry)?;
        line.push('\n');

        let marker_path = self.profile_dir.join("UNCERTAIN.json");
        let owns_marker = !marker_path.exists();
        if owns_marker {
            storage::atomic_replace(
                &marker_path,
                &serde_json::to_vec(&serde_json::json!({"seq":seq,"hash":entry_sha256}))?,
            )?;
            self.uncertain = true;
        }
        let result = (|| -> std::io::Result<()> {
            let mut options = OpenOptions::new();
            options.create(true).append(true);
            #[cfg(unix)]
            options.mode(0o600);
            let mut file = options.open(&self.ledger_path)?;
            storage::check_failure("ledger_append")?;
            file.write_all(line.as_bytes())?;
            storage::check_failure("ledger_sync")?;
            file.sync_all()?;
            storage::sync_dir(&self.profile_dir)
        })();
        if let Err(e) = result {
            self.uncertain = true;
            return Err(LedgerError::Uncertain(e.to_string()));
        }
        if owns_marker {
            fs::remove_file(&marker_path)?;
            storage::sync_dir(&self.profile_dir)?;
            self.uncertain = false;
        }

        self.last_seq = seq;
        self.last_sha256 = entry_sha256;
        Ok(())
    }

    /// Materialize all active (non-undone) captures and rate-bucket counts from `ledger.jsonl`.
    /// Verified historical labels, including withdrawn captures, for split-safe
    /// prompt admission. This never rewrites or restores a recording.
    pub fn capture_history(&self) -> Result<Vec<CaptureRecord>, LedgerError> {
        self.ensure_certain()?;
        Ok(
            read_verified_entries(&self.ledger_path, Some(&self.profile_dir))?
                .into_iter()
                .filter_map(|entry| match entry.payload {
                    LedgerPayload::CaptureCommit(record) => Some(*record),
                    _ => None,
                })
                .collect(),
        )
    }

    pub fn materialize(&self) -> Result<MaterializedDataset, LedgerError> {
        let mut raw_captures: Vec<CaptureRecord> = Vec::new();
        let mut undone = BTreeSet::new();
        let mut skipped = BTreeSet::new();

        self.ensure_certain()?;
        for entry in read_verified_entries(&self.ledger_path, Some(&self.profile_dir))? {
            match entry.payload {
                LedgerPayload::CaptureCommit(rec) => raw_captures.push(*rec),
                LedgerPayload::Undo { target_utt_id, .. } => {
                    undone.insert(target_utt_id);
                }
                LedgerPayload::Skip { prompt_id, .. } => {
                    skipped.insert(prompt_id);
                }
                LedgerPayload::EvalReceipt { .. } => {}
            }
        }

        let mut mat = MaterializedDataset {
            skipped_prompt_ids: skipped,
            undone_utt_ids: undone.clone(),
            ..MaterializedDataset::default()
        };
        for rec in raw_captures {
            if undone.contains(&rec.utt_id) {
                continue;
            }
            *mat.counts_by_rate
                .entry(rec.rate.measured_bucket)
                .or_insert(0) += 1;
            mat.total_voiced_sec += f64::from(rec.rate.voiced_sec);
            mat.captures.push(rec);
        }
        Ok(mat)
    }
}

/// Verify a profile's existing ledger, identities and every historical WAV without opening a
/// writer, creating directories, changing permissions, reconciling journals or rewriting data.
/// Returns the number of referenced capture WAVs, including retained withdrawn takes.
pub fn verify_profile_data(profile_dir: &Path) -> Result<usize, LedgerError> {
    let path = storage::confined_path(profile_dir, Path::new("ledger.jsonl"))?;
    let entries = read_verified_entries(&path, Some(profile_dir))?;
    Ok(entries
        .iter()
        .filter(|entry| matches!(entry.payload, LedgerPayload::CaptureCommit(_)))
        .count())
}

/// Summary of an exported training snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotSummary {
    pub snapshot_id: String,
    pub snapshot_dir: PathBuf,
    pub total_captures: usize,
    pub total_voiced_sec: f64,
    pub counts_by_split: BTreeMap<DataSplit, usize>,
    pub counts_by_rate: BTreeMap<RateBucket, usize>,
}

#[cfg(test)]
#[path = "ledger_tests.rs"]
mod tests;
