//! Durable, content-addressed, one-time teacher sanity-check cache (`teacher_checks.jsonl`),
//! single-input/single-output queue state, multi-teacher consensus aggregation, and
//! issue-ranked Recordings Review rows for `F7 SELF-TRAIN` (`[s]`).
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::ledger::CaptureRecord;
use crate::rate::RateBucket;
use crate::text::{align_words, char_similarity, normalise_words};

pub const TEACHER_CHECK_SCHEMA: &str = "ultra.teacher-check/v1";

/// Exact content-addressed cache key ensuring every clip is checked ONCE per teacher revision.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TeacherCheckKey {
    pub utt_id: String,
    pub audio_sha256: String,
    pub model_id: String,
    pub model_rev: String,
}

/// Per-word calibrated probability emitted by an open-weight teacher model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TeacherWordScore {
    pub word: String,
    pub prob: f32,
    pub logprob: f32,
}

/// Automated sanity verdict for a recording (ranked worst-first for spot-check playback).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SanityVerdict {
    /// Two or more independent teachers agree with each other AND disagree with the prompt.
    ConsensusMisread,
    /// Severe prompt mismatch or very high no-speech probability — likely misread or corrupt.
    LikelyMisreadOrCorrupt,
    /// Moderate mismatch or low per-word confidence — worth a quick spot-check listen.
    NeedsListen,
    /// Newly recorded or re-recorded clip waiting in the single-input teacher queue.
    Unscored,
    /// Minor discrepancy or slightly soft confidence.
    VerifyMinor,
    /// Teacher confirms the prompt cleanly with high confidence, while base Isosyll missed it.
    GoldHighValue,
    /// Teacher confirms the prompt cleanly with high confidence.
    Pass,
}

impl SanityVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ConsensusMisread => "consensus_misread",
            Self::LikelyMisreadOrCorrupt => "likely_misread_or_corrupt",
            Self::NeedsListen => "needs_listen",
            Self::Unscored => "unscored",
            Self::VerifyMinor => "verify_minor",
            Self::GoldHighValue => "gold_high_value",
            Self::Pass => "pass",
        }
    }

    pub fn short_badge(self) -> &'static str {
        match self {
            Self::ConsensusMisread => "!! CONSENSUS",
            Self::LikelyMisreadOrCorrupt => "✗ MISREAD/CORR",
            Self::NeedsListen => "! NEEDS LISTEN",
            Self::Unscored => "◌ UNSCORED (Q)",
            Self::VerifyMinor => "~ VERIFY MINOR",
            Self::GoldHighValue => "★ GOLD HIGH-V",
            Self::Pass => "✓ PASS",
        }
    }

    pub fn needs_spot_check(self) -> bool {
        matches!(
            self,
            Self::ConsensusMisread | Self::LikelyMisreadOrCorrupt | Self::NeedsListen
        )
    }

    /// Lower rank means higher urgency in the default `Issues First` list.
    pub fn urgency_rank(self) -> u8 {
        self as u8
    }
}

/// Live status file (`<profile_dir>/teacher_worker.status.json`) written by the single-input
/// teacher queue worker so `F7 Train` displays live scoring progress.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeacherWorkerStatus {
    pub state: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_utt_id: Option<String>,
    pub queued_count: usize,
    pub completed_count: usize,
    #[serde(default)]
    pub models: Vec<String>,
    pub updated_at_ms: u64,
}

impl TeacherWorkerStatus {
    pub fn load(profile_dir: &Path) -> Option<Self> {
        let raw = fs::read_to_string(profile_dir.join("teacher_worker.status.json")).ok()?;
        serde_json::from_str(&raw).ok()
    }

    pub fn save(&self, profile_dir: &Path) -> Result<(), std::io::Error> {
        let dst = profile_dir.join("teacher_worker.status.json");
        let tmp = profile_dir.join(".teacher_worker.status.json.tmp");
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        fs::write(&tmp, bytes)?;
        fs::rename(&tmp, &dst)?;
        Ok(())
    }
}

/// Durable one-time sanity-check record persisted as one JSONL line in `teacher_checks.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TeacherCheckRecord {
    pub schema: String,
    pub utt_id: String,
    pub audio_sha256: String,
    pub model_id: String,
    pub model_rev: String,
    pub precision: String,
    pub teacher_hyp: String,
    pub prompt_text: String,
    pub wer_vs_prompt: f64,
    pub word_sim: f64,
    pub char_sim: f64,
    pub substitutions: usize,
    pub deletions: usize,
    pub insertions: usize,
    pub mean_token_prob: f32,
    pub min_token_prob: f32,
    pub avg_logprob: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_speech_prob: Option<f32>,
    pub compression_ratio: f32,
    #[serde(default)]
    pub word_scores: Vec<TeacherWordScore>,
    pub verdict: SanityVerdict,
    pub infer_ms: u64,
    pub checked_at_ms: u64,
}

impl TeacherCheckRecord {
    pub fn key(&self) -> TeacherCheckKey {
        TeacherCheckKey {
            utt_id: self.utt_id.clone(),
            audio_sha256: self.audio_sha256.clone(),
            model_id: self.model_id.clone(),
            model_rev: self.model_rev.clone(),
        }
    }

    /// Build a complete scored record from a reference-blind teacher output + known prompt text.
    #[allow(clippy::too_many_arguments)]
    pub fn from_inference(
        utt_id: impl Into<String>,
        audio_sha256: impl Into<String>,
        model_id: impl Into<String>,
        model_rev: impl Into<String>,
        precision: impl Into<String>,
        prompt_text: impl Into<String>,
        teacher_hyp: impl Into<String>,
        isosyll_high_value_error: bool,
        mean_token_prob: f32,
        min_token_prob: f32,
        avg_logprob: f32,
        no_speech_prob: Option<f32>,
        compression_ratio: f32,
        word_scores: Vec<TeacherWordScore>,
        infer_ms: u64,
        checked_at_ms: u64,
    ) -> Self {
        let prompt_text = prompt_text.into();
        let teacher_hyp = teacher_hyp.into();
        let ref_words = normalise_words(&prompt_text);
        let hyp_words = normalise_words(&teacher_hyp);
        let align = align_words(&ref_words, &hyp_words);
        let wer = align.edits.wer();
        let word_sim = align.edits.similarity();
        let char_sim = char_similarity(&prompt_text, &teacher_hyp);
        let verdict = classify_single(
            wer,
            min_token_prob,
            no_speech_prob,
            compression_ratio,
            isosyll_high_value_error,
        );
        Self {
            schema: TEACHER_CHECK_SCHEMA.to_owned(),
            utt_id: utt_id.into(),
            audio_sha256: audio_sha256.into(),
            model_id: model_id.into(),
            model_rev: model_rev.into(),
            precision: precision.into(),
            teacher_hyp,
            prompt_text,
            wer_vs_prompt: wer,
            word_sim,
            char_sim,
            substitutions: align.edits.substitutions,
            deletions: align.edits.deletions,
            insertions: align.edits.insertions,
            mean_token_prob,
            min_token_prob,
            avg_logprob,
            no_speech_prob,
            compression_ratio,
            word_scores,
            verdict,
            infer_ms,
            checked_at_ms,
        }
    }
}

pub fn classify_single(
    wer_vs_prompt: f64,
    min_token_prob: f32,
    no_speech_prob: Option<f32>,
    compression_ratio: f32,
    isosyll_high_value_error: bool,
) -> SanityVerdict {
    let nsp = no_speech_prob.unwrap_or(0.0);
    if wer_vs_prompt >= 0.40 || nsp >= 0.70 || compression_ratio >= 2.6 {
        SanityVerdict::LikelyMisreadOrCorrupt
    } else if wer_vs_prompt >= 0.15 || min_token_prob < 0.45 || nsp >= 0.40 {
        SanityVerdict::NeedsListen
    } else if wer_vs_prompt > 0.0 || min_token_prob < 0.70 {
        SanityVerdict::VerifyMinor
    } else if isosyll_high_value_error {
        SanityVerdict::GoldHighValue
    } else {
        SanityVerdict::Pass
    }
}

/// One joined active recording row displayed in `F7 Train` `[s]` Issue-Ranked Review.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordingReviewRow {
    pub utt_id: String,
    pub prompt_id: String,
    pub audio_relpath: String,
    pub audio_sha256: String,
    pub display_text: String,
    pub spoken_text: String,
    pub isosyll_hyp: String,
    pub rate_bucket: RateBucket,
    pub wpm: f32,
    pub total_sec: f32,
    pub committed_at_ms: u64,
    pub is_scored: bool,
    pub verdict: SanityVerdict,
    pub max_wer_vs_prompt: Option<f64>,
    pub worst_min_prob: Option<f32>,
    pub mean_prob: Option<f32>,
    pub inter_teacher_wer: Option<f64>,
    pub checks: Vec<TeacherCheckRecord>,
}

/// Durable append-only JSONL cache stored at `<profile_dir>/teacher_checks.jsonl`.
#[derive(Debug, Clone)]
pub struct TeacherCheckCache {
    path: PathBuf,
    records: Vec<TeacherCheckRecord>,
    keys: BTreeSet<TeacherCheckKey>,
}

impl TeacherCheckCache {
    pub fn open(profile_dir: &Path) -> Result<Self, std::io::Error> {
        let path = profile_dir.join("teacher_checks.jsonl");
        let mut records = Vec::new();
        let mut keys = BTreeSet::new();
        if path.is_file() {
            let raw = fs::read_to_string(&path)?;
            for line in raw.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(rec) = serde_json::from_str::<TeacherCheckRecord>(trimmed) {
                    keys.insert(rec.key());
                    records.push(rec);
                }
            }
        }
        Ok(Self {
            path,
            records,
            keys,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn records(&self) -> &[TeacherCheckRecord] {
        &self.records
    }

    /// True when this exact `(utt_id, audio_sha256, model_id, model_rev)` was already checked.
    pub fn is_checked(
        &self,
        utt_id: &str,
        audio_sha256: &str,
        model_id: &str,
        model_rev: &str,
    ) -> bool {
        let key = TeacherCheckKey {
            utt_id: utt_id.to_owned(),
            audio_sha256: audio_sha256.to_owned(),
            model_id: model_id.to_owned(),
            model_rev: model_rev.to_owned(),
        };
        self.keys.contains(&key)
    }

    /// Persist a newly computed teacher check atomically with `fsync`.
    pub fn append(&mut self, record: TeacherCheckRecord) -> Result<(), std::io::Error> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut line = serde_json::to_string(&record)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        line.push('\n');
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        file.write_all(line.as_bytes())?;
        file.sync_all()?;
        self.keys.insert(record.key());
        self.records.push(record);
        Ok(())
    }

    /// Single-input queue selector: returns the next 1 active capture not yet scored by
    /// `(model_id, model_rev)` (newest/re-recorded clips prioritized first).
    pub fn next_unscored_job<'a>(
        &self,
        active_captures: &'a [CaptureRecord],
        model_id: &str,
        model_rev: &str,
    ) -> Option<&'a CaptureRecord> {
        active_captures
            .iter()
            .rev()
            .find(|c| !self.is_checked(&c.utt_id, &c.audio_sha256, model_id, model_rev))
    }

    /// Count how many active captures still need scoring by `(model_id, model_rev)`.
    pub fn unscored_count(
        &self,
        active_captures: &[CaptureRecord],
        model_id: &str,
        model_rev: &str,
    ) -> usize {
        active_captures
            .iter()
            .filter(|c| !self.is_checked(&c.utt_id, &c.audio_sha256, model_id, model_rev))
            .count()
    }

    /// Join every active capture with its cached teacher check(s), ranking worst issues first.
    /// Any newly recorded or re-recorded clip without a matching `(utt_id, audio_sha256)` entry
    /// automatically appears as `SanityVerdict::Unscored`.
    pub fn ranked_recordings(&self, active_captures: &[CaptureRecord]) -> Vec<RecordingReviewRow> {
        let mut by_clip: BTreeMap<(String, String), Vec<TeacherCheckRecord>> = BTreeMap::new();
        for rec in &self.records {
            by_clip
                .entry((rec.utt_id.clone(), rec.audio_sha256.clone()))
                .or_default()
                .push(rec.clone());
        }

        let mut rows = Vec::with_capacity(active_captures.len());
        for cap in active_captures {
            let checks = by_clip
                .remove(&(cap.utt_id.clone(), cap.audio_sha256.clone()))
                .unwrap_or_default();
            let (
                is_scored,
                verdict,
                max_wer_vs_prompt,
                worst_min_prob,
                mean_prob,
                inter_teacher_wer,
            ) = summarize_checks(&checks);
            rows.push(RecordingReviewRow {
                utt_id: cap.utt_id.clone(),
                prompt_id: cap.prompt_id.clone(),
                audio_relpath: cap.audio_relpath.clone(),
                audio_sha256: cap.audio_sha256.clone(),
                display_text: cap.display_text.clone(),
                spoken_text: cap.spoken_text.clone(),
                isosyll_hyp: cap.live_hyp.clone(),
                rate_bucket: cap.rate.measured_bucket,
                wpm: cap.rate.wpm,
                total_sec: cap.rate.total_sec,
                committed_at_ms: cap.committed_at_ms,
                is_scored,
                verdict,
                max_wer_vs_prompt,
                worst_min_prob,
                mean_prob,
                inter_teacher_wer,
                checks,
            });
        }

        rows.sort_by(|a, b| {
            a.verdict
                .urgency_rank()
                .cmp(&b.verdict.urgency_rank())
                .then_with(|| {
                    b.max_wer_vs_prompt
                        .unwrap_or(-1.0)
                        .total_cmp(&a.max_wer_vs_prompt.unwrap_or(-1.0))
                })
                .then_with(|| {
                    a.worst_min_prob
                        .unwrap_or(2.0)
                        .total_cmp(&b.worst_min_prob.unwrap_or(2.0))
                })
                .then_with(|| b.committed_at_ms.cmp(&a.committed_at_ms))
        });
        rows
    }
}

fn summarize_checks(
    checks: &[TeacherCheckRecord],
) -> (
    bool,
    SanityVerdict,
    Option<f64>,
    Option<f32>,
    Option<f32>,
    Option<f64>,
) {
    if checks.is_empty() {
        return (false, SanityVerdict::Unscored, None, None, None, None);
    }
    let max_wer = checks
        .iter()
        .map(|c| c.wer_vs_prompt)
        .fold(0.0_f64, f64::max);
    let worst_min = checks
        .iter()
        .map(|c| c.min_token_prob)
        .fold(1.0_f32, f32::min);
    let mean_prob = checks.iter().map(|c| c.mean_token_prob).sum::<f32>() / (checks.len() as f32);
    let inter = if checks.len() >= 2 {
        let a = normalise_words(&checks[0].teacher_hyp);
        let b = normalise_words(&checks[1].teacher_hyp);
        Some(align_words(&a, &b).edits.wer())
    } else {
        None
    };
    let mut verdict = checks
        .iter()
        .map(|c| c.verdict)
        .min_by_key(|v| v.urgency_rank())
        .unwrap_or(SanityVerdict::Pass);
    if inter.is_some_and(|w| w < 0.05) && checks.iter().all(|c| c.wer_vs_prompt >= 0.15) {
        verdict = SanityVerdict::ConsensusMisread;
    }
    (
        true,
        verdict,
        Some(max_wer),
        Some(worst_min),
        Some(mean_prob),
        inter,
    )
}

#[cfg(test)]
#[path = "teacher_cache_tests.rs"]
mod tests;
