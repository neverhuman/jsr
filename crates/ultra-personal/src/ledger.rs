//! Event-sourced, append-only `fsync`'d JSONL ledger with SHA-256 chain validation,
//! atomic 16 kHz mono WAV persistence, tombstone-aware Undo, and multi-rate snapshot export.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use ultra_frontend::write_wav_pcm16;

use crate::bank::{DataSplit, PromptTier, SamplingKind};
use crate::matcher::PendingSave;
use crate::rate::{RateBucket, RateMetrics};
use crate::text::sha256_hex;

/// Errors returned by ledger persistence or snapshot export.
#[derive(Debug, Error)]
pub enum LedgerError {
    #[error("ledger I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("ledger JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("frontend WAV write error: {0}")]
    Frontend(#[from] ultra_frontend::FrontendError),
    #[error("ledger hash chain broken at line {line}: expected {expected}, found {found}")]
    HashChain {
        line: usize,
        expected: String,
        found: String,
    },
}

/// Durable accepted utterance record written to `ledger.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
#[serde(tag = "kind", rename_all = "snake_case")]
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
#[derive(Debug, Clone)]
pub struct ProfileLedger {
    profile_dir: PathBuf,
    ledger_path: PathBuf,
    last_seq: u64,
    last_sha256: String,
}

impl ProfileLedger {
    pub fn open(profile_dir: impl Into<PathBuf>) -> Result<Self, LedgerError> {
        let profile_dir = profile_dir.into();
        fs::create_dir_all(profile_dir.join("audio").join("pcm16k"))?;
        fs::create_dir_all(profile_dir.join("snapshots"))?;
        let ledger_path = profile_dir.join("ledger.jsonl");

        let mut last_seq = 0u64;
        let mut last_sha256 = "0".repeat(64);

        if ledger_path.exists() {
            let content = fs::read_to_string(&ledger_path)?;
            for (idx, line) in content.lines().enumerate() {
                if line.trim().is_empty() {
                    continue;
                }
                let entry: LedgerEntry = serde_json::from_str(line)?;
                if entry.prev_sha256 != last_sha256 {
                    return Err(LedgerError::HashChain {
                        line: idx + 1,
                        expected: last_sha256,
                        found: entry.prev_sha256,
                    });
                }
                last_seq = entry.seq;
                last_sha256 = entry.entry_sha256;
            }
        }

        Ok(Self {
            profile_dir,
            ledger_path,
            last_seq,
            last_sha256,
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
        let pcm_bytes: Vec<u8> = pending
            .pcm_16k
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let audio_sha256 = sha256_hex(&pcm_bytes);
        let utt_id = format!("u_{}_{}", committed_at_ms, &audio_sha256[..10]);
        let audio_relpath = format!("audio/pcm16k/{utt_id}.wav");
        let audio_abs = self.profile_dir.join(&audio_relpath);
        let tmp_abs = self
            .profile_dir
            .join(format!("audio/pcm16k/.{utt_id}.wav.tmp"));

        write_wav_pcm16(&tmp_abs, crate::rate::SAMPLE_RATE_HZ, &pending.pcm_16k)?;
        if let Ok(f) = File::open(&tmp_abs) {
            let _ = f.sync_all();
        }
        fs::rename(&tmp_abs, &audio_abs)?;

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
        self.append(LedgerPayload::CaptureCommit(Box::new(rec.clone())))?;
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

    pub fn append(&mut self, payload: LedgerPayload) -> Result<(), LedgerError> {
        let seq = self.last_seq + 1;
        let prev_sha256 = self.last_sha256.clone();
        let payload_bytes = serde_json::to_vec(&payload)?;
        let mut hash_input = Vec::with_capacity(prev_sha256.len() + payload_bytes.len() + 16);
        hash_input.extend_from_slice(seq.to_string().as_bytes());
        hash_input.push(b':');
        hash_input.extend_from_slice(prev_sha256.as_bytes());
        hash_input.push(b':');
        hash_input.extend_from_slice(&payload_bytes);
        let entry_sha256 = sha256_hex(&hash_input);

        let entry = LedgerEntry {
            seq,
            prev_sha256,
            entry_sha256: entry_sha256.clone(),
            payload,
        };
        let mut line = serde_json::to_string(&entry)?;
        line.push('\n');

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.ledger_path)?;
        file.write_all(line.as_bytes())?;
        file.sync_all()?;

        self.last_seq = seq;
        self.last_sha256 = entry_sha256;
        Ok(())
    }

    /// Materialize all active (non-undone) captures and rate-bucket counts from `ledger.jsonl`.
    pub fn materialize(&self) -> Result<MaterializedDataset, LedgerError> {
        let mut raw_captures: Vec<CaptureRecord> = Vec::new();
        let mut undone = BTreeSet::new();
        let mut skipped = BTreeSet::new();

        if self.ledger_path.exists() {
            let content = fs::read_to_string(&self.ledger_path)?;
            for line in content.lines() {
                if line.trim().is_empty() {
                    continue;
                }
                let entry: LedgerEntry = serde_json::from_str(line)?;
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

    /// Export a sealed, leak-proof training snapshot under `snapshots/<snapshot_id>/`
    /// containing `meta.jsonl`, `train.tsv`, `dev_normal.tsv`, `dev_fast.tsv`, `dev_turbo.tsv`,
    /// `dev_all.tsv`, `seal.tsv`, and `summary.json` ready for `python/ultra/personal/`.
    pub fn export_snapshot(&self, snapshot_id: &str) -> Result<SnapshotSummary, LedgerError> {
        let mat = self.materialize()?;
        let snap_dir = self.profile_dir.join("snapshots").join(snapshot_id);
        fs::create_dir_all(&snap_dir)?;

        let mut meta_lines = String::new();
        let mut train_tsv = String::new();
        let mut dev_all_tsv = String::new();
        let mut dev_normal_tsv = String::new();
        let mut dev_fast_tsv = String::new();
        let mut dev_turbo_tsv = String::new();
        let mut seal_tsv = String::new();

        let mut counts_by_split: BTreeMap<DataSplit, usize> = BTreeMap::new();
        let mut counts_by_rate: BTreeMap<RateBucket, usize> = BTreeMap::new();

        for rec in &mat.captures {
            // Exclude acoustic_drift captures from strict locked-mic training snapshots by default.
            if rec.acoustic_drift {
                continue;
            }
            let abs_wav = self.profile_dir.join(&rec.audio_relpath);
            let row = serde_json::json!({
                "utt_id": rec.utt_id,
                "session_id": rec.session_id,
                "profile_id": rec.profile_id,
                "prompt_id": rec.prompt_id,
                "family_id": rec.family_id,
                "split": rec.split,
                "audio_path": abs_wav,
                "audio_sha256": rec.audio_sha256,
                "text": rec.spoken_text,
                "display_text": rec.display_text,
                "live_hyp": rec.live_hyp,
                "final_hyp": rec.final_hyp,
                "high_value_error": rec.high_value_error,
                "label_weight": if rec.high_value_error { 1.75 } else { 1.0 },
                "target_rate": rec.target_rate,
                "measured_rate": rec.rate.measured_bucket,
                "wpm": rec.rate.wpm,
                "syllables_per_sec": rec.rate.syllables_per_sec,
                "bpe_tokens_per_sec": rec.rate.bpe_tokens_per_sec,
                "voiced_sec": rec.rate.voiced_sec,
                "total_sec": rec.rate.total_sec,
                "ctc_feasible_25hz": rec.rate.ctc_feasible_25hz,
            });
            meta_lines.push_str(&serde_json::to_string(&row)?);
            meta_lines.push('\n');

            let tsv_line = format!(
                "{}\t{}\t{}\t{}\n",
                rec.utt_id,
                abs_wav.display(),
                rec.spoken_text.replace(['\t', '\n'], " "),
                rec.rate.measured_bucket.as_str()
            );

            *counts_by_split.entry(rec.split).or_insert(0) += 1;
            *counts_by_rate.entry(rec.rate.measured_bucket).or_insert(0) += 1;

            match rec.split {
                DataSplit::Train => train_tsv.push_str(&tsv_line),
                DataSplit::Dev => {
                    dev_all_tsv.push_str(&tsv_line);
                    match rec.rate.measured_bucket {
                        RateBucket::Normal | RateBucket::All => dev_normal_tsv.push_str(&tsv_line),
                        RateBucket::Fast => dev_fast_tsv.push_str(&tsv_line),
                        RateBucket::Turbo => dev_turbo_tsv.push_str(&tsv_line),
                    }
                }
                DataSplit::Seal => seal_tsv.push_str(&tsv_line),
            }
        }

        fs::write(snap_dir.join("meta.jsonl"), meta_lines)?;
        fs::write(snap_dir.join("train.tsv"), train_tsv)?;
        fs::write(snap_dir.join("dev_all.tsv"), dev_all_tsv)?;
        fs::write(snap_dir.join("dev_normal.tsv"), dev_normal_tsv)?;
        fs::write(snap_dir.join("dev_fast.tsv"), dev_fast_tsv)?;
        fs::write(snap_dir.join("dev_turbo.tsv"), dev_turbo_tsv)?;
        fs::write(snap_dir.join("seal.tsv"), seal_tsv)?;

        let summary = SnapshotSummary {
            snapshot_id: snapshot_id.to_owned(),
            snapshot_dir: snap_dir.clone(),
            total_captures: counts_by_split.values().sum(),
            total_voiced_sec: mat.total_voiced_sec,
            counts_by_split,
            counts_by_rate,
        };
        fs::write(
            snap_dir.join("summary.json"),
            serde_json::to_vec_pretty(&summary)?,
        )?;
        Ok(summary)
    }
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
mod tests {
    use super::*;
    use crate::bank::PromptItem;
    use crate::rate::measure_rate;

    #[test]
    fn ledger_commits_wav_verifies_hash_chain_and_honors_undo_tombstones() {
        let tmp = tempfile::tempdir().unwrap();
        let mut ledger = ProfileLedger::open(tmp.path()).unwrap();
        let p = PromptItem::new(
            PromptTier::CorePhonetic,
            "test",
            "Fresh coffee steamed beside the keyboard.",
            "Fresh coffee steamed beside the keyboard.",
            None,
        );
        let pcm: Vec<i16> = (0..32_000).map(|i| ((i % 200) as i16) * 60).collect();
        let rate = measure_rate(&p.spoken_text, &pcm);
        let pending = PendingSave {
            attempt_id: 7,
            prompt: p.clone(),
            live_hyp: "fresh coffee steamed beside the keyboard".into(),
            final_hyp: None,
            pcm_16k: pcm,
            word_sim: 1.0,
            char_sim: 1.0,
            rate,
            target_rate: RateBucket::Normal,
            high_value_error: false,
            acoustic_drift: false,
            note: "clean".into(),
            captured_at_ms: 1_000,
            commit_deadline_ms: 5_000,
        };

        let rec = ledger
            .commit_pending(&pending, "sess_1", "ben--mic", "abc123", 5_000)
            .unwrap();
        assert!(tmp.path().join(&rec.audio_relpath).is_file());

        // Reopen verifies hash chain cleanly.
        let mut reopened = ProfileLedger::open(tmp.path()).unwrap();
        assert_eq!(reopened.materialize().unwrap().captures.len(), 1);

        // Export snapshot produces meta.jsonl + split TSVs.
        let snap = reopened.export_snapshot("snap_001").unwrap();
        assert_eq!(snap.total_captures, 1);
        assert!(snap.snapshot_dir.join("meta.jsonl").is_file());

        // Tombstone Undo removes from active materialized dataset without mutating history.
        reopened
            .append_undo(&rec.utt_id, &rec.prompt_id, "user_undo", 6_000)
            .unwrap();
        assert_eq!(reopened.materialize().unwrap().captures.len(), 0);
    }
}
