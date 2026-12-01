//! `LiveInboxStore`: single-writer capture persistence, teacher-score reconciliation,
//! leak-proof `DataSplit::Train` admission into `ProfileLedger`, and diff-queue queries.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path, PathBuf};

use crate::ledger::{CaptureRecord, ProfileLedger};
use crate::text::{normalise_text, normalise_words};

use super::io_store;
use super::{
    evaluate_agreement, AgreementConfig, AgreementOutcome, DecidedBy, LiveClipCapture,
    LiveClipDecision, LiveClipState, LiveClipSummary, LiveInboxCounts, LiveInboxEvent,
    LiveTeacherScore, LIVE_INBOX_FILE, LIVE_SCORES_FILE,
};

/// Per-profile Live Learn store synchronizing `live_inbox.jsonl` and `live_teacher_scores.jsonl`.
#[derive(Debug, Clone)]
pub struct LiveInboxStore {
    profile_dir: PathBuf,
    inbox_path: PathBuf,
    scores_path: PathBuf,
    captures: Vec<LiveClipCapture>,
    decisions: BTreeMap<String, (LiveClipDecision, String, Option<String>)>,
    scores_by_clip: BTreeMap<String, Vec<LiveTeacherScore>>,
    auto_phrase_counts: BTreeMap<String, usize>,
}

impl LiveInboxStore {
    pub fn open(profile_dir: impl Into<PathBuf>) -> io::Result<Self> {
        let profile_dir = profile_dir.into();
        let mut store = Self {
            inbox_path: profile_dir.join(LIVE_INBOX_FILE),
            scores_path: profile_dir.join(LIVE_SCORES_FILE),
            profile_dir,
            captures: Vec::new(),
            decisions: BTreeMap::new(),
            scores_by_clip: BTreeMap::new(),
            auto_phrase_counts: BTreeMap::new(),
        };
        store.reload_all()?;
        Ok(store)
    }

    pub fn profile_dir(&self) -> &Path {
        &self.profile_dir
    }

    pub fn reload_all(&mut self) -> io::Result<()> {
        let rows = io_store::read_validated_inbox(&self.inbox_path)?;
        self.captures.clear();
        self.decisions.clear();
        self.auto_phrase_counts.clear();
        for row in rows {
            match row.event {
                LiveInboxEvent::Captured(cap) => self.captures.push(*cap),
                LiveInboxEvent::Decision {
                    clip_id,
                    decision,
                    admitted_text,
                    admitted_utt_id,
                    ..
                } => {
                    if decision == LiveClipDecision::AutoAdmitted {
                        *self
                            .auto_phrase_counts
                            .entry(normalise_text(&admitted_text))
                            .or_insert(0) += 1;
                    }
                    self.decisions
                        .insert(clip_id, (decision, admitted_text, admitted_utt_id));
                }
                LiveInboxEvent::Reopened { clip_id, .. } => {
                    if let Some((LiveClipDecision::AutoAdmitted, prev_txt, _)) =
                        self.decisions.remove(&clip_id)
                    {
                        if let Some(c) = self.auto_phrase_counts.get_mut(&normalise_text(&prev_txt))
                        {
                            *c = c.saturating_sub(1);
                        }
                    }
                }
            }
        }
        self.reload_scores()
    }

    pub fn reload_scores(&mut self) -> io::Result<()> {
        let scores = io_store::read_validated_scores(&self.scores_path)?;
        self.scores_by_clip.clear();
        for score in scores {
            self.scores_by_clip
                .entry(score.clip_id.clone())
                .or_default()
                .push(score);
        }
        Ok(())
    }

    pub fn append_teacher_score(profile_dir: &Path, score: &LiveTeacherScore) -> io::Result<()> {
        io_store::append_jsonl(&profile_dir.join(LIVE_SCORES_FILE), score)
    }

    pub fn set_asr_awake_flag(profile_dir: &Path, awake: bool) {
        io_store::set_asr_awake_flag(profile_dir, awake);
    }

    pub fn is_asr_awake(profile_dir: &Path) -> bool {
        io_store::is_asr_awake(profile_dir)
    }

    pub fn ingest_persisted_capture(&mut self, cap: LiveClipCapture) {
        if !self.captures.iter().any(|c| c.clip_id == cap.clip_id) {
            self.captures.push(cap);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn capture_clip(
        &mut self,
        session_id: &str,
        segment_id: u64,
        start_sample: u64,
        end_sample: u64,
        fast_text: &str,
        fast_mean_conf: f32,
        fast_min_conf: f32,
        pcm_16k: &[i16],
        now_ms: u64,
    ) -> io::Result<Option<LiveClipCapture>> {
        let cap = io_store::persist_clip_to_disk(
            &self.profile_dir,
            session_id,
            segment_id,
            start_sample,
            end_sample,
            fast_text,
            fast_mean_conf,
            fast_min_conf,
            Vec::new(),
            pcm_16k,
            now_ms,
        )?;
        if let Some(ref c) = cap {
            self.captures.push(c.clone());
        }
        Ok(cap)
    }

    /// Resolve a playable WAV path from `live_audio/` or the immutable ledger `audio/pcm16k/`.
    pub fn resolve_clip_wav(&self, clip_id: &str) -> Option<PathBuf> {
        let cap = self.captures.iter().find(|c| c.clip_id == clip_id)?;
        let utt_id = self
            .decisions
            .get(clip_id)
            .and_then(|(_, _, utt)| utt.as_deref());
        io_store::resolve_clip_wav(&self.profile_dir, &cap.audio_relpath, utt_id)
    }

    pub fn captures(&self) -> &[LiveClipCapture] {
        &self.captures
    }

    pub fn next_unscored_clip_excluding(
        &self,
        model_id: &str,
        model_rev: &str,
        precision: &str,
        skip_ids: &BTreeSet<String>,
    ) -> Option<&LiveClipCapture> {
        self.captures.iter().rev().find(|cap| {
            !skip_ids.contains(&cap.clip_id)
                && !self.decisions.contains_key(&cap.clip_id)
                && !self.is_scored_by(cap, model_id, model_rev, precision)
        })
    }

    pub fn next_unscored_clip(
        &self,
        model_id: &str,
        model_rev: &str,
        precision: &str,
    ) -> Option<&LiveClipCapture> {
        self.next_unscored_clip_excluding(model_id, model_rev, precision, &BTreeSet::new())
    }

    pub fn unscored_count(&self, model_id: &str, model_rev: &str, precision: &str) -> usize {
        self.captures
            .iter()
            .filter(|c| {
                !self.decisions.contains_key(&c.clip_id)
                    && !self.is_scored_by(c, model_id, model_rev, precision)
            })
            .count()
    }

    fn is_scored_by(
        &self,
        cap: &LiveClipCapture,
        model_id: &str,
        model_rev: &str,
        precision: &str,
    ) -> bool {
        self.scores_by_clip.get(&cap.clip_id).is_some_and(|scores| {
            scores.iter().any(|s| {
                s.audio_sha256 == cap.audio_sha256
                    && s.model_id == model_id
                    && s.model_rev == model_rev
                    && s.precision == precision
            })
        })
    }

    /// Evaluate newly arrived teacher scores: auto-admit clean Fast==Teacher matches into
    /// `ledger.jsonl`, discard pure-noise clips, and return `(auto_admitted_ids, flagged_ids)`.
    #[allow(clippy::too_many_arguments)]
    pub fn reconcile_scores(
        &mut self,
        ledger: &mut ProfileLedger,
        session_id: &str,
        profile_id: &str,
        chain_revision_id: &str,
        cfg: &AgreementConfig,
        now_ms: u64,
    ) -> Result<(Vec<String>, Vec<String>), String> {
        self.reload_scores().map_err(|e| e.to_string())?;
        let held_out_grams = io_store::collect_held_out_six_grams(ledger)?;
        let mut auto_admitted = Vec::new();
        let mut flagged = Vec::new();

        let pending_caps: Vec<LiveClipCapture> = self
            .captures
            .iter()
            .filter(|c| !self.decisions.contains_key(&c.clip_id))
            .cloned()
            .collect();

        for cap in pending_caps {
            let Some(scores) = self.scores_by_clip.get(&cap.clip_id).cloned() else {
                continue;
            };
            let matching: Vec<LiveTeacherScore> = scores
                .into_iter()
                .filter(|s| s.audio_sha256 == cap.audio_sha256)
                .collect();
            if matching.len() < cfg.required_teachers.max(1) {
                continue;
            }
            let norm = normalise_text(&cap.fast_text);
            let repeats = self.auto_phrase_counts.get(&norm).copied().unwrap_or(0);
            match evaluate_agreement(&cap, &matching, cfg, repeats) {
                AgreementOutcome::AutoAdmit => {
                    let chosen = matching[0].teacher_text.trim().to_owned();
                    let rec = io_store::commit_clip_to_ledger(
                        &self.profile_dir,
                        ledger,
                        &cap,
                        None,
                        &chosen,
                        "live_auto_agree",
                        false,
                        &held_out_grams,
                        session_id,
                        profile_id,
                        chain_revision_id,
                        now_ms,
                    )?;
                    let utt_id = rec.as_ref().map(|r| r.utt_id.clone());
                    let dec = if utt_id.is_some() {
                        LiveClipDecision::AutoAdmitted
                    } else {
                        LiveClipDecision::Discarded
                    };
                    self.record_decision(
                        &cap,
                        dec,
                        &chosen,
                        utt_id,
                        DecidedBy::AutoAgreement,
                        now_ms,
                    )
                    .map_err(|e| e.to_string())?;
                    if dec == LiveClipDecision::AutoAdmitted {
                        auto_admitted.push(cap.clip_id.clone());
                    }
                    io_store::remove_live_wav(&self.profile_dir, &cap.audio_relpath);
                }
                AgreementOutcome::SkipNoise { .. } => {
                    self.record_decision(
                        &cap,
                        LiveClipDecision::Discarded,
                        "",
                        None,
                        DecidedBy::AutoAgreement,
                        now_ms,
                    )
                    .map_err(|e| e.to_string())?;
                    io_store::remove_live_wav(&self.profile_dir, &cap.audio_relpath);
                }
                AgreementOutcome::FlaggedDiff { .. } => {
                    flagged.push(cap.clip_id.clone());
                }
            }
        }
        Ok((auto_admitted, flagged))
    }

    fn find_capture(&self, clip_id: &str) -> Result<LiveClipCapture, String> {
        self.captures
            .iter()
            .find(|c| c.clip_id == clip_id)
            .cloned()
            .ok_or_else(|| format!("unknown live clip '{clip_id}'"))
    }

    /// Manually admit (or re-edit) a live clip into `ledger.jsonl`.
    #[allow(clippy::too_many_arguments)]
    pub fn admit_manual(
        &mut self,
        ledger: &mut ProfileLedger,
        clip_id: &str,
        decision: LiveClipDecision,
        admitted_text: &str,
        decided_by: DecidedBy,
        session_id: &str,
        profile_id: &str,
        chain_revision_id: &str,
        now_ms: u64,
    ) -> Result<Option<CaptureRecord>, String> {
        let cap = self.find_capture(clip_id)?;
        let trimmed = admitted_text.trim();
        if normalise_words(trimmed).is_empty() {
            return Err("cannot admit empty transcript".into());
        }
        let held_out_grams = io_store::collect_held_out_six_grams(ledger)?;
        let source = match decision {
            LiveClipDecision::AcceptedTeacher => "live_user_teacher",
            LiveClipDecision::AcceptedFast => "live_user_fast",
            LiveClipDecision::AcceptedEdited => "live_user_edited",
            _ => "live_user_manual",
        };
        let prev_utt_id = self.decisions.get(clip_id).and_then(|(_, _, u)| u.clone());
        let high_value = normalise_text(trimmed) != normalise_text(&cap.fast_text);
        let rec = io_store::commit_clip_to_ledger(
            &self.profile_dir,
            ledger,
            &cap,
            prev_utt_id.as_deref(),
            trimmed,
            source,
            high_value,
            &held_out_grams,
            session_id,
            profile_id,
            chain_revision_id,
            now_ms,
        )?;
        let utt_id = rec.as_ref().map(|r| r.utt_id.clone());
        self.record_decision(&cap, decision, trimmed, utt_id, decided_by, now_ms)
            .map_err(|e| e.to_string())?;
        Ok(rec)
    }

    pub fn discard_clip(
        &mut self,
        clip_id: &str,
        decided_by: DecidedBy,
        now_ms: u64,
    ) -> Result<(), String> {
        let cap = self.find_capture(clip_id)?;
        self.record_decision(
            &cap,
            LiveClipDecision::Discarded,
            "",
            None,
            decided_by,
            now_ms,
        )
        .map_err(|e| e.to_string())
    }

    /// Reopen a decided clip: tombstones any ledger record and logs `Reopened`.
    pub fn reopen_clip(
        &mut self,
        ledger: &mut ProfileLedger,
        clip_id: &str,
        now_ms: u64,
    ) -> Result<(), String> {
        let (dec, prev_txt, utt_id) = self
            .decisions
            .get(clip_id)
            .cloned()
            .ok_or_else(|| format!("clip '{clip_id}' has no decision to undo"))?;
        if let Some(uid) = utt_id {
            ledger
                .append_undo(&uid, &format!("live_{clip_id}"), "live_diff_undo", now_ms)
                .map_err(|e| e.to_string())?;
        }
        let ev = LiveInboxEvent::Reopened {
            clip_id: clip_id.to_owned(),
            at_ms: now_ms,
        };
        io_store::append_inbox_event(&self.inbox_path, ev).map_err(|e| e.to_string())?;
        self.decisions.remove(clip_id);
        if dec == LiveClipDecision::AutoAdmitted {
            if let Some(c) = self.auto_phrase_counts.get_mut(&normalise_text(&prev_txt)) {
                *c = c.saturating_sub(1);
            }
        }
        Ok(())
    }

    pub fn prune_decided_wavs(&self, keep_clip_id: Option<&str>) {
        for cap in &self.captures {
            if self.decisions.contains_key(&cap.clip_id) && keep_clip_id != Some(&cap.clip_id) {
                io_store::remove_live_wav(&self.profile_dir, &cap.audio_relpath);
            }
        }
    }

    fn record_decision(
        &mut self,
        cap: &LiveClipCapture,
        decision: LiveClipDecision,
        admitted_text: &str,
        admitted_utt_id: Option<String>,
        decided_by: DecidedBy,
        at_ms: u64,
    ) -> io::Result<()> {
        io_store::append_inbox_event(
            &self.inbox_path,
            LiveInboxEvent::Decision {
                clip_id: cap.clip_id.clone(),
                audio_sha256: cap.audio_sha256.clone(),
                decision,
                admitted_text: admitted_text.to_owned(),
                admitted_utt_id: admitted_utt_id.clone(),
                decided_by,
                at_ms,
            },
        )?;
        if decision == LiveClipDecision::AutoAdmitted {
            *self
                .auto_phrase_counts
                .entry(normalise_text(admitted_text))
                .or_insert(0) += 1;
        }
        self.decisions.insert(
            cap.clip_id.clone(),
            (decision, admitted_text.to_owned(), admitted_utt_id),
        );
        Ok(())
    }

    pub fn summaries(&self, cfg: &AgreementConfig) -> Vec<LiveClipSummary> {
        self.captures
            .iter()
            .rev()
            .map(|cap| {
                let scores = self
                    .scores_by_clip
                    .get(&cap.clip_id)
                    .cloned()
                    .unwrap_or_default();
                let repeats = self
                    .auto_phrase_counts
                    .get(&normalise_text(&cap.fast_text))
                    .copied()
                    .unwrap_or(0);
                let state = super::classify_clip_state(
                    cap,
                    &scores,
                    self.decisions.get(&cap.clip_id),
                    repeats,
                    cfg,
                );
                LiveClipSummary {
                    capture: cap.clone(),
                    scores,
                    state,
                }
            })
            .collect()
    }

    pub fn pending_diffs(&self, cfg: &AgreementConfig) -> Vec<LiveClipSummary> {
        self.summaries(cfg)
            .into_iter()
            .filter(|s| matches!(s.state, LiveClipState::FlaggedDiff { .. }))
            .collect()
    }

    pub fn counts(&self, cfg: &AgreementConfig) -> LiveInboxCounts {
        super::tally_counts(&self.summaries(cfg))
    }
}
