//! `isosyll personal live-status` and `live-reconcile` for the Live Learn Audio Bank.
#![forbid(unsafe_code)]

use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::json;
use ultra_personal::{
    evaluate_agreement, AgreementConfig, AgreementOutcome, DecidedBy, LiveClipState,
    LiveInboxStore, ProfileLedger, ProfileStore,
};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn percentile(sorted: &[f32], q: f32) -> Option<f32> {
    if sorted.is_empty() {
        return None;
    }
    let idx = (((sorted.len() - 1) as f32) * q.clamp(0.0, 1.0)).round() as usize;
    sorted.get(idx).copied()
}

pub(super) fn show_status(
    store: &ProfileStore,
    profile_id: &str,
    as_json: bool,
) -> Result<(), String> {
    let dir = store.profile_dir(profile_id).map_err(|e| e.to_string())?;
    if !dir.join("profile.json").is_file() {
        return Err(format!(
            "profile '{profile_id}' not found in {}",
            store.root().display()
        ));
    }
    let inbox = LiveInboxStore::open(&dir).map_err(|e| e.to_string())?;
    let cfg = AgreementConfig::default();
    let summaries = inbox.summaries(&cfg);
    let counts = inbox.counts(&cfg);
    let scored = summaries.iter().filter(|s| !s.scores.is_empty()).count();
    let mut t_means: Vec<f32> = summaries
        .iter()
        .filter_map(|s| s.teacher_mean_prob())
        .collect();
    t_means.sort_by(|a, b| a.total_cmp(b));
    let mut eligible_auto_now = 0usize;
    for s in &summaries {
        if matches!(s.state, LiveClipState::Queued)
            && !s.scores.is_empty()
            && matches!(
                evaluate_agreement(&s.capture, &s.scores, &cfg, 0),
                AgreementOutcome::AutoAdmit { .. }
            )
        {
            eligible_auto_now += 1;
        }
    }
    let payload = json!({
        "profile_id": profile_id,
        "profile_dir": dir.display().to_string(),
        "captured": summaries.len(),
        "scored": scored,
        "queued": counts.queued,
        "eligible_auto_now": eligible_auto_now,
        "auto_admitted": counts.auto_admitted,
        "user_admitted": counts.user_admitted,
        "flagged": counts.flagged,
        "low_conf": counts.low_conf,
        "discarded": counts.discarded,
        "teacher_mean_prob_p50": percentile(&t_means, 0.50),
        "teacher_mean_prob_p90": percentile(&t_means, 0.90),
    });
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "Profile {profile_id}: captured={} scored={} queued={} eligible_auto_now={} auto={} manual={} flagged={} low_conf={} discarded={}",
            summaries.len(),
            scored,
            counts.queued,
            eligible_auto_now,
            counts.auto_admitted,
            counts.user_admitted,
            counts.flagged,
            counts.low_conf,
            counts.discarded
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn reconcile(
    store: &ProfileStore,
    profile_id: &str,
    teacher_min_mean: Option<f32>,
    teacher_min_token: Option<f32>,
    required_teachers: Option<usize>,
    dry_run: bool,
    as_json: bool,
) -> Result<(), String> {
    let dir = store.profile_dir(profile_id).map_err(|e| e.to_string())?;
    let profile = store.load_profile(profile_id).map_err(|e| e.to_string())?;
    let mut cfg = AgreementConfig::default();
    if let Some(m) = teacher_min_mean {
        cfg.teacher_auto_min_mean_prob = m.clamp(0.50, 0.999);
    }
    if let Some(t) = teacher_min_token {
        cfg.teacher_auto_min_token_prob = t.clamp(0.10, 0.999);
    }
    if let Some(r) = required_teachers {
        cfg.required_teachers = r.max(1);
    }

    let mut inbox = LiveInboxStore::open(&dir).map_err(|e| e.to_string())?;
    if dry_run {
        let summaries = inbox.summaries(&cfg);
        let (mut auto_agree, mut auto_teacher, mut auto_consensus, mut flagged, mut noise) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        for s in &summaries {
            if !matches!(s.state, LiveClipState::Queued)
                || s.scores.len() < cfg.required_teachers.max(1)
            {
                if matches!(s.state, LiveClipState::FlaggedDiff { .. }) {
                    flagged += 1;
                }
                continue;
            }
            match evaluate_agreement(&s.capture, &s.scores, &cfg, 0) {
                AgreementOutcome::AutoAdmit { decided_by, .. } => match decided_by {
                    DecidedBy::AutoAgreement => auto_agree += 1,
                    DecidedBy::AutoTeacherConsensus => auto_consensus += 1,
                    _ => auto_teacher += 1,
                },
                AgreementOutcome::FlaggedDiff { .. } => flagged += 1,
                AgreementOutcome::SkipNoise { .. } => noise += 1,
            }
        }
        let payload = json!({
            "profile_id": profile_id,
            "dry_run": true,
            "would_auto_admit": auto_agree + auto_teacher + auto_consensus,
            "would_auto_agree": auto_agree,
            "would_auto_teacher_high_conf": auto_teacher,
            "would_auto_consensus": auto_consensus,
            "flagged_for_review": flagged,
            "would_discard_noise": noise,
            "teacher_min_mean": cfg.teacher_auto_min_mean_prob,
            "teacher_min_token": cfg.teacher_auto_min_token_prob,
            "required_teachers": cfg.required_teachers,
        });
        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
            );
        } else {
            println!(
                "Dry-run {profile_id}: would_auto_admit={} (agree={} teacher_high_conf={} consensus={}) flagged={} noise={}",
                auto_agree + auto_teacher + auto_consensus,
                auto_agree,
                auto_teacher,
                auto_consensus,
                flagged,
                noise
            );
        }
        return Ok(());
    }

    // Exclusive profile writer lease protects ledger.jsonl & live_inbox.jsonl.
    let mut ledger = ProfileLedger::open(&dir).map_err(|e| e.to_string())?;
    let ts = now_ms();
    let session_id = format!("live_cli_{ts}");
    let (auto_ids, flagged_ids) = inbox.reconcile_scores(
        &mut ledger,
        &session_id,
        &profile.profile_id,
        &profile.chain_revision_id,
        &cfg,
        ts,
    )?;
    let counts = inbox.counts(&cfg);
    let payload = json!({
        "profile_id": profile_id,
        "dry_run": false,
        "newly_auto_admitted": auto_ids.len(),
        "flagged_for_review": flagged_ids.len(),
        "totals": {
            "auto_admitted": counts.auto_admitted,
            "user_admitted": counts.user_admitted,
            "flagged": counts.flagged,
            "low_conf": counts.low_conf,
            "queued": counts.queued,
            "discarded": counts.discarded,
        }
    });
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "Reconciled {profile_id}: newly_auto_admitted={} total_admitted={} flagged={} queued={}",
            auto_ids.len(),
            counts.auto_admitted + counts.user_admitted,
            counts.flagged,
            counts.queued
        );
    }
    Ok(())
}
