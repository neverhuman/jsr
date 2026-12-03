//! Natural live-speech self-training inbox (`live_inbox.jsonl`), offline strong-teacher
//! comparison log (`live_teacher_scores.jsonl`), strict agreement auto-admit gate, and
//! mic-locked `DataSplit::Train` admission into `ProfileLedger`.
//!
//! Single-writer concurrency invariant:
//! - `isosyll` is the SOLE writer of `live_audio/*.wav`, `live_inbox.jsonl`, `live_asr_awake.flag`,
//!   and `ledger.jsonl`.
//! - `ultra-teacher live-queue` is strictly read-only on `ledger.jsonl` and `live_inbox.jsonl`,
//!   and is the SOLE writer of `live_teacher_scores.jsonl` and `live_worker.status.json`.
#![forbid(unsafe_code)]

use std::fs;
use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::text::{align_words, normalise_words};

#[path = "live_inbox_io.rs"]
mod io_store;
#[path = "live_inbox_store.rs"]
mod store;

pub use io_store::persist_clip_to_disk;
pub use store::LiveInboxStore;

pub const LIVE_INBOX_SCHEMA: &str = "ultra.live-inbox/v1";
pub const LIVE_SCORE_SCHEMA: &str = "ultra.live-score/v1";
pub const LIVE_INBOX_FILE: &str = "live_inbox.jsonl";
pub const LIVE_SCORES_FILE: &str = "live_teacher_scores.jsonl";
pub const LIVE_STATUS_FILE: &str = "live_worker.status.json";
pub const LIVE_ASR_AWAKE_FILE: &str = "live_asr_awake.flag";
pub const LOW_CONF_WORD_THRESHOLD: f32 = 0.75;
pub const LOW_CONF_MEAN_THRESHOLD: f32 = 0.85;

/// One finalized live utterance saved from `F1 Cockpit` into `<profile_dir>/live_audio/`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveClipCapture {
    pub clip_id: String,
    pub session_id: String,
    pub segment_id: u64,
    pub start_sample: u64,
    pub end_sample: u64,
    pub audio_relpath: String,
    pub audio_sha256: String,
    pub fast_text: String,
    pub fast_mean_conf: f32,
    pub fast_min_conf: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub low_conf_words: Vec<String>,
    pub word_count: usize,
    pub duration_sec: f32,
    pub voiced_sec: f32,
    pub clipping_frac: f32,
    pub wpm: f32,
    pub captured_at_ms: u64,
}

impl LiveClipCapture {
    /// True if any word fell below `LOW_CONF_WORD_THRESHOLD` (75%) or mean confidence < 85%.
    pub fn is_low_confidence(&self) -> bool {
        self.fast_min_conf < LOW_CONF_WORD_THRESHOLD
            || self.fast_mean_conf < LOW_CONF_MEAN_THRESHOLD
            || !self.low_conf_words.is_empty()
    }
}

/// Resolution of a live clip after comparing fast real-time Isosyll vs. strong offline teacher.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LiveClipDecision {
    AutoAdmitted,
    AcceptedTeacher,
    AcceptedFast,
    AcceptedEdited,
    Discarded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecidedBy {
    AutoAgreement,
    AutoTeacherHighConf,
    AutoTeacherConsensus,
    UserTui,
    UserCli,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LiveInboxEvent {
    Captured(Box<LiveClipCapture>),
    Decision {
        clip_id: String,
        audio_sha256: String,
        decision: LiveClipDecision,
        admitted_text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        admitted_utt_id: Option<String>,
        decided_by: DecidedBy,
        at_ms: u64,
    },
    Reopened {
        clip_id: String,
        at_ms: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveInboxRow {
    pub schema: String,
    pub event: LiveInboxEvent,
}

/// Offline strong-teacher transcription and comparison metrics (`live_teacher_scores.jsonl`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveTeacherScore {
    pub schema: String,
    pub clip_id: String,
    pub audio_sha256: String,
    pub model_id: String,
    pub model_rev: String,
    pub precision: String,
    pub teacher_text: String,
    pub teacher_mean_prob: f32,
    pub teacher_min_prob: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_speech_prob: Option<f32>,
    pub compression_ratio: f32,
    pub wer_vs_fast: f64,
    pub word_sim: f64,
    pub infer_ms: u64,
    pub scored_at_ms: u64,
}

impl LiveTeacherScore {
    #[allow(clippy::too_many_arguments)]
    pub fn from_inference(
        cap: &LiveClipCapture,
        model_id: impl Into<String>,
        model_rev: impl Into<String>,
        precision: impl Into<String>,
        teacher_text: impl Into<String>,
        teacher_mean_prob: f32,
        teacher_min_prob: f32,
        no_speech_prob: Option<f32>,
        compression_ratio: f32,
        infer_ms: u64,
        scored_at_ms: u64,
    ) -> Self {
        let teacher_text = teacher_text.into();
        let ref_words = normalise_words(&teacher_text);
        let hyp_words = normalise_words(&cap.fast_text);
        let align = align_words(&ref_words, &hyp_words);
        Self {
            schema: LIVE_SCORE_SCHEMA.to_owned(),
            clip_id: cap.clip_id.clone(),
            audio_sha256: cap.audio_sha256.clone(),
            model_id: model_id.into(),
            model_rev: model_rev.into(),
            precision: precision.into(),
            teacher_text,
            teacher_mean_prob,
            teacher_min_prob,
            no_speech_prob,
            compression_ratio,
            wer_vs_fast: align.edits.wer(),
            word_sim: align.edits.similarity(),
            infer_ms,
            scored_at_ms,
        }
    }
}

/// Live worker status persisted atomically to `<profile_dir>/live_worker.status.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveWorkerStatus {
    pub state: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_clip_id: Option<String>,
    pub queued_count: usize,
    pub scored_count: usize,
    #[serde(default)]
    pub models: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub download_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    pub updated_at_ms: u64,
}

impl LiveWorkerStatus {
    pub fn load(profile_dir: &Path) -> Option<Self> {
        let path = profile_dir.join(LIVE_STATUS_FILE);
        io_store::reject_symlinks(&path).ok()?;
        let raw = fs::read_to_string(path).ok()?;
        serde_json::from_str(&raw).ok()
    }

    pub fn save(&self, profile_dir: &Path) -> io::Result<()> {
        io_store::write_atomic_json(&profile_dir.join(LIVE_STATUS_FILE), self)
    }
}

/// Thresholds controlling automatic training admission vs. TUI review flagging.
///
/// Admission is driven by offline strong-teacher confidence and consensus rather than
/// requiring exact agreement with the weaker real-time model.
#[derive(Debug, Clone)]
pub struct AgreementConfig {
    pub required_teachers: usize,
    pub min_words: usize,
    pub min_duration_sec: f32,
    pub max_duration_sec: f32,
    pub min_teacher_mean_prob: f32,
    pub min_teacher_min_prob: f32,
    pub max_no_speech_prob: f32,
    pub discard_no_speech_prob: f32,
    pub max_compression_ratio: f32,
    pub max_clipping_frac: f32,
    pub max_auto_repeats_per_phrase: usize,
    /// Auto-admit a single strong teacher with high calibrated confidence even when fast differs.
    pub allow_teacher_high_conf_auto: bool,
    pub teacher_auto_min_mean_prob: f32,
    pub teacher_auto_min_token_prob: f32,
    pub teacher_auto_max_no_speech_prob: f32,
    pub teacher_auto_max_compression_ratio: f32,
    /// Auto-admit when >= 2 independent teachers unanimously agree on the normalized transcript.
    pub consensus_auto_min_mean_prob: f32,
    pub consensus_auto_min_token_prob: f32,
    pub consensus_auto_max_no_speech_prob: f32,
}

impl Default for AgreementConfig {
    fn default() -> Self {
        Self {
            required_teachers: 1,
            min_words: 3,
            min_duration_sec: 0.7,
            max_duration_sec: 25.0,
            min_teacher_mean_prob: 0.85,
            min_teacher_min_prob: 0.50,
            max_no_speech_prob: 0.30,
            discard_no_speech_prob: 0.80,
            max_compression_ratio: 2.2,
            max_clipping_frac: 0.01,
            max_auto_repeats_per_phrase: 3,
            allow_teacher_high_conf_auto: true,
            teacher_auto_min_mean_prob: 0.90,
            teacher_auto_min_token_prob: 0.55,
            teacher_auto_max_no_speech_prob: 0.20,
            teacher_auto_max_compression_ratio: 2.0,
            consensus_auto_min_mean_prob: 0.85,
            consensus_auto_min_token_prob: 0.45,
            consensus_auto_max_no_speech_prob: 0.25,
        }
    }
}

/// Decision produced by comparing fast real-time Isosyll against one or more offline teachers.
#[derive(Debug, Clone, PartialEq)]
pub enum AgreementOutcome {
    AutoAdmit {
        chosen_text: String,
        decided_by: DecidedBy,
        source: &'static str,
        high_value_error: bool,
    },
    FlaggedDiff {
        wer: f64,
        reason: String,
    },
    SkipNoise {
        reason: String,
    },
}

/// Pick the best representative teacher transcript (highest consensus vote, then highest confidence).
pub fn representative_teacher_score(scores: &[LiveTeacherScore]) -> Option<&LiveTeacherScore> {
    if scores.is_empty() {
        return None;
    }
    if scores.len() == 1 {
        return Some(&scores[0]);
    }
    let mut counts: std::collections::BTreeMap<Vec<String>, usize> =
        std::collections::BTreeMap::new();
    for s in scores {
        *counts.entry(normalise_words(&s.teacher_text)).or_insert(0) += 1;
    }
    scores.iter().max_by(|a, b| {
        let ca = counts
            .get(&normalise_words(&a.teacher_text))
            .copied()
            .unwrap_or(0);
        let cb = counts
            .get(&normalise_words(&b.teacher_text))
            .copied()
            .unwrap_or(0);
        ca.cmp(&cb).then_with(|| {
            a.teacher_mean_prob
                .partial_cmp(&b.teacher_mean_prob)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    })
}

/// Pure, deterministic teacher-authority admission classifier.
///
/// Auto-admits when:
/// 1. Fast == Teacher (`wer == 0`) with clean teacher confidence, OR
/// 2. >= 2 offline teachers unanimously agree with calibrated confidence (`consensus_auto_*`), OR
/// 3. A single strong offline teacher meets the strict high-confidence gate (`teacher_auto_*`)
///    when `allow_teacher_high_conf_auto` is enabled.
///
/// Any clip correcting a fast-model error (`wer > 0`) is marked `high_value_error = true` (1.75x).
pub fn evaluate_agreement(
    cap: &LiveClipCapture,
    scores: &[LiveTeacherScore],
    cfg: &AgreementConfig,
    existing_auto_repeats: usize,
) -> AgreementOutcome {
    let Some(chosen) = representative_teacher_score(scores) else {
        return AgreementOutcome::FlaggedDiff {
            wer: 1.0,
            reason: "no teacher score yet".into(),
        };
    };
    let worst_nsp = scores
        .iter()
        .filter_map(|s| s.no_speech_prob)
        .fold(0.0_f32, f32::max);
    if worst_nsp >= cfg.discard_no_speech_prob
        || scores
            .iter()
            .all(|s| normalise_words(&s.teacher_text).is_empty())
    {
        return AgreementOutcome::SkipNoise {
            reason: format!("non-speech clip (no_speech_prob={worst_nsp:.2})"),
        };
    }

    let chosen_text = chosen.teacher_text.trim().to_owned();
    let teacher_words = normalise_words(&chosen_text).len();
    let max_wer = scores.iter().map(|s| s.wer_vs_fast).fold(0.0_f64, f64::max);
    let worst_mean = scores
        .iter()
        .map(|s| s.teacher_mean_prob)
        .fold(1.0_f32, f32::min);
    let worst_min = scores
        .iter()
        .map(|s| s.teacher_min_prob)
        .fold(1.0_f32, f32::min);
    let max_comp = scores
        .iter()
        .map(|s| s.compression_ratio)
        .fold(0.0_f32, f32::max);

    if teacher_words < cfg.min_words {
        return AgreementOutcome::FlaggedDiff {
            wer: max_wer,
            reason: format!("short clip ({teacher_words} words < {})", cfg.min_words),
        };
    }
    if cap.duration_sec < cfg.min_duration_sec || cap.duration_sec > cfg.max_duration_sec {
        return AgreementOutcome::FlaggedDiff {
            wer: max_wer,
            reason: format!(
                "duration {:.1}s outside auto-admit window",
                cap.duration_sec
            ),
        };
    }
    if cap.clipping_frac > cfg.max_clipping_frac {
        return AgreementOutcome::FlaggedDiff {
            wer: max_wer,
            reason: format!("audio clipped ({:.1}%)", cap.clipping_frac * 100.0),
        };
    }

    let repeat_guard = |outcome: AgreementOutcome| {
        if existing_auto_repeats >= cfg.max_auto_repeats_per_phrase {
            AgreementOutcome::SkipNoise {
                reason: "duplicate phrase cap reached for auto-admit".into(),
            }
        } else {
            outcome
        }
    };

    // Path 1: Fast == Teacher agreement.
    if max_wer == 0.0 {
        if worst_mean >= cfg.min_teacher_mean_prob
            && worst_min >= cfg.min_teacher_min_prob
            && worst_nsp <= cfg.max_no_speech_prob
            && max_comp < cfg.max_compression_ratio
        {
            return repeat_guard(AgreementOutcome::AutoAdmit {
                chosen_text,
                decided_by: DecidedBy::AutoAgreement,
                source: "live_auto_agree",
                high_value_error: false,
            });
        }
        return AgreementOutcome::FlaggedDiff {
            wer: 0.0,
            reason: format!(
                "borderline teacher confidence (mean={:.0}%, min={:.0}%)",
                worst_mean * 100.0,
                worst_min * 100.0
            ),
        };
    }

    // Path 2: Multi-teacher consensus (>= 2 independent teachers).
    if let Some((agree, total)) = teacher_consensus_ratio(scores) {
        if agree == total {
            if worst_mean >= cfg.consensus_auto_min_mean_prob
                && worst_min >= cfg.consensus_auto_min_token_prob
                && worst_nsp <= cfg.consensus_auto_max_no_speech_prob
                && max_comp < cfg.teacher_auto_max_compression_ratio
            {
                return repeat_guard(AgreementOutcome::AutoAdmit {
                    chosen_text,
                    decided_by: DecidedBy::AutoTeacherConsensus,
                    source: "live_auto_consensus",
                    high_value_error: true,
                });
            }
            return AgreementOutcome::FlaggedDiff {
                wer: max_wer,
                reason: format!(
                    "{agree}/{total} teachers agree ({:.0}%/min {:.0}% < {:.0}%/{:.0}% auto gate)",
                    worst_mean * 100.0,
                    worst_min * 100.0,
                    cfg.consensus_auto_min_mean_prob * 100.0,
                    cfg.consensus_auto_min_token_prob * 100.0,
                ),
            };
        }
        return AgreementOutcome::FlaggedDiff {
            wer: max_wer,
            reason: format!("teachers split ({agree}/{total}) — listen [Space]"),
        };
    }

    // Path 3: Single strong teacher high-confidence authority (even when real-time fast erred).
    if cfg.allow_teacher_high_conf_auto
        && worst_mean >= cfg.teacher_auto_min_mean_prob
        && worst_min >= cfg.teacher_auto_min_token_prob
        && worst_nsp <= cfg.teacher_auto_max_no_speech_prob
        && max_comp < cfg.teacher_auto_max_compression_ratio
    {
        return repeat_guard(AgreementOutcome::AutoAdmit {
            chosen_text,
            decided_by: DecidedBy::AutoTeacherHighConf,
            source: "live_auto_teacher",
            high_value_error: true,
        });
    }

    let reason = if cfg.allow_teacher_high_conf_auto {
        format!(
            "teacher {:.0}%/min {:.0}% below {:.0}%/{:.0}% auto gate (WER {:.0}%)",
            worst_mean * 100.0,
            worst_min * 100.0,
            cfg.teacher_auto_min_mean_prob * 100.0,
            cfg.teacher_auto_min_token_prob * 100.0,
            max_wer * 100.0,
        )
    } else {
        format!("fast vs teacher differ ({:.0}% WER)", max_wer * 100.0)
    };
    AgreementOutcome::FlaggedDiff {
        wer: max_wer,
        reason,
    }
}

/// Composite quality/confidence score in `[0.0, 1.0]` driven by offline strong teacher(s)
/// and acoustic cleanliness. Returns `None` when no offline teacher has scored the clip yet.
pub fn clip_quality_score(cap: &LiveClipCapture, scores: &[LiveTeacherScore]) -> Option<f32> {
    if scores.is_empty() {
        return None;
    }
    let mean = scores
        .iter()
        .map(|s| s.teacher_mean_prob)
        .fold(1.0_f32, f32::min)
        .clamp(0.0, 1.0);
    let min = scores
        .iter()
        .map(|s| s.teacher_min_prob)
        .fold(1.0_f32, f32::min)
        .clamp(0.0, 1.0);
    let nsp = scores
        .iter()
        .filter_map(|s| s.no_speech_prob)
        .fold(0.0_f32, f32::max)
        .clamp(0.0, 1.0);
    let comp = scores
        .iter()
        .map(|s| s.compression_ratio)
        .fold(0.0_f32, f32::max);
    let acoustic =
        (1.0 - (cap.clipping_frac * 5.0).min(0.5) - (nsp * 0.5).min(0.5)).clamp(0.0, 1.0);
    let mut q = 0.65 * mean + 0.25 * min + 0.10 * acoustic;
    match teacher_consensus_ratio(scores) {
        Some((agree, total)) if agree == total && total >= 2 => q += 0.05,
        Some((agree, total)) if agree < total => q -= 0.15,
        _ => {}
    }
    if comp > 1.8 {
        q -= ((comp - 1.8) * 0.15).min(0.30);
    }
    Some(q.clamp(0.0, 1.0))
}

#[derive(Debug, Clone, PartialEq)]
pub enum LiveClipState {
    Queued,
    AutoAdmitted {
        admitted_text: String,
        utt_id: Option<String>,
        decided_by: DecidedBy,
    },
    FlaggedDiff {
        teacher_text: String,
        model_id: String,
        wer: f64,
        mean_prob: f32,
        consensus: Option<(usize, usize)>,
        reason: String,
    },
    UserAdmitted {
        decision: LiveClipDecision,
        admitted_text: String,
        utt_id: Option<String>,
    },
    Discarded {
        reason: String,
    },
}

/// Joined view of a live clip for `F1 Cockpit` inline chips and `[d]` Audio Bank drawer.
#[derive(Debug, Clone)]
pub struct LiveClipSummary {
    pub capture: LiveClipCapture,
    pub scores: Vec<LiveTeacherScore>,
    pub state: LiveClipState,
}

impl LiveClipSummary {
    pub fn quality_score(&self) -> Option<f32> {
        clip_quality_score(&self.capture, &self.scores)
    }

    pub fn teacher_mean_prob(&self) -> Option<f32> {
        (!self.scores.is_empty()).then(|| {
            self.scores
                .iter()
                .map(|s| s.teacher_mean_prob)
                .fold(1.0_f32, f32::min)
        })
    }

    pub fn teacher_min_prob(&self) -> Option<f32> {
        (!self.scores.is_empty()).then(|| {
            self.scores
                .iter()
                .map(|s| s.teacher_min_prob)
                .fold(1.0_f32, f32::min)
        })
    }

    pub fn max_wer_vs_fast(&self) -> Option<f64> {
        (!self.scores.is_empty()).then(|| {
            self.scores
                .iter()
                .map(|s| s.wer_vs_fast)
                .fold(0.0_f64, f64::max)
        })
    }

    /// True when the offline teacher(s) are uncertain or split, or (if unscored) fast model is low-conf.
    pub fn is_teacher_low_confidence(&self, cfg: &AgreementConfig) -> bool {
        if self.scores.is_empty() {
            return self.capture.is_low_confidence();
        }
        if matches!(teacher_consensus_ratio(&self.scores), Some((a, t)) if a < t) {
            return true;
        }
        let mean = self.teacher_mean_prob().unwrap_or(0.0);
        let min = self.teacher_min_prob().unwrap_or(0.0);
        mean < cfg.teacher_auto_min_mean_prob || min < cfg.teacher_auto_min_token_prob
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LiveInboxCounts {
    pub queued: usize,
    pub auto_admitted: usize,
    pub user_admitted: usize,
    pub flagged: usize,
    pub low_conf: usize,
    pub discarded: usize,
}

/// Count how many distinct offline teachers agree on the same normalized transcript (`>= 2` only).
pub fn teacher_consensus_ratio(scores: &[LiveTeacherScore]) -> Option<(usize, usize)> {
    if scores.len() < 2 {
        return None;
    }
    let mut counts: std::collections::BTreeMap<Vec<String>, usize> =
        std::collections::BTreeMap::new();
    for s in scores {
        *counts.entry(normalise_words(&s.teacher_text)).or_insert(0) += 1;
    }
    let max_agree = counts.values().copied().max().unwrap_or(1);
    Some((max_agree, scores.len()))
}

pub(super) fn classify_clip_state(
    cap: &LiveClipCapture,
    scores: &[LiveTeacherScore],
    decision: Option<&(LiveClipDecision, String, Option<String>, DecidedBy)>,
    reopened: bool,
    repeats: usize,
    cfg: &AgreementConfig,
) -> LiveClipState {
    if let Some((dec, txt, utt, by)) = decision {
        return match dec {
            LiveClipDecision::AutoAdmitted => LiveClipState::AutoAdmitted {
                admitted_text: txt.clone(),
                utt_id: utt.clone(),
                decided_by: *by,
            },
            LiveClipDecision::Discarded => LiveClipState::Discarded {
                reason: "discarded".into(),
            },
            other => LiveClipState::UserAdmitted {
                decision: *other,
                admitted_text: txt.clone(),
                utt_id: utt.clone(),
            },
        };
    }
    if scores.len() < cfg.required_teachers.max(1) {
        return LiveClipState::Queued;
    }
    let chosen = representative_teacher_score(scores).unwrap_or(&scores[scores.len() - 1]);
    if reopened {
        return LiveClipState::FlaggedDiff {
            teacher_text: chosen.teacher_text.clone(),
            model_id: chosen.model_id.clone(),
            wer: chosen.wer_vs_fast,
            mean_prob: chosen.teacher_mean_prob,
            consensus: teacher_consensus_ratio(scores),
            reason: "reopened for manual review".into(),
        };
    }
    match evaluate_agreement(cap, scores, cfg, repeats) {
        AgreementOutcome::FlaggedDiff { wer, reason } => LiveClipState::FlaggedDiff {
            teacher_text: chosen.teacher_text.clone(),
            model_id: chosen.model_id.clone(),
            wer,
            mean_prob: chosen.teacher_mean_prob,
            consensus: teacher_consensus_ratio(scores),
            reason,
        },
        AgreementOutcome::SkipNoise { reason } => LiveClipState::Discarded { reason },
        AgreementOutcome::AutoAdmit { .. } => LiveClipState::Queued,
    }
}

pub(super) fn tally_counts(
    summaries: &[LiveClipSummary],
    cfg: &AgreementConfig,
) -> LiveInboxCounts {
    let mut counts = LiveInboxCounts::default();
    for item in summaries {
        match item.state {
            LiveClipState::Queued => {
                counts.queued += 1;
                if item.is_teacher_low_confidence(cfg) {
                    counts.low_conf += 1;
                }
            }
            LiveClipState::AutoAdmitted { .. } => counts.auto_admitted += 1,
            LiveClipState::UserAdmitted { .. } => counts.user_admitted += 1,
            LiveClipState::FlaggedDiff { .. } => {
                counts.flagged += 1;
                if item.is_teacher_low_confidence(cfg) {
                    counts.low_conf += 1;
                }
            }
            LiveClipState::Discarded { .. } => counts.discarded += 1,
        }
    }
    counts
}

#[cfg(test)]
#[path = "live_inbox_tests.rs"]
mod tests;
