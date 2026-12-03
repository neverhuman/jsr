use super::*;
use crate::bank::{DataSplit, PromptItem, PromptTier};
use crate::ledger::ProfileLedger;
use crate::matcher::PendingSave;
use crate::rate::{measure_rate, RateBucket};

fn synthetic_pcm(seconds: f32) -> Vec<i16> {
    let n = (seconds * 16_000.0) as usize;
    (0..n)
        .map(|i| (((i % 80) as f32 / 80.0 - 0.5) * 9_000.0) as i16)
        .collect()
}

#[test]
fn auto_admits_exact_agreement_and_flags_split_word_disagreement() {
    let tmp = tempfile::tempdir().unwrap();
    let mut ledger = ProfileLedger::open(tmp.path()).unwrap();
    let mut inbox = LiveInboxStore::open(tmp.path()).unwrap();
    let cfg = AgreementConfig::default();

    // Clip 1: exact normalized match ("YESTERDAY WAS TERRIBLE" == "Yesterday was terrible.")
    let pcm1 = synthetic_pcm(2.1);
    let c1 = inbox
        .capture_clip(
            "sess_1",
            1,
            0,
            pcm1.len() as u64,
            "YESTERDAY WAS TERRIBLE",
            0.94,
            0.88,
            &pcm1,
            1_000,
        )
        .unwrap()
        .unwrap();
    let s1 = LiveTeacherScore::from_inference(
        &c1,
        "thewhisper-large-v3-turbo",
        "rev1",
        "int8",
        "Yesterday was terrible.",
        0.96,
        0.85,
        Some(0.02),
        1.1,
        420,
        2_000,
    );
    LiveInboxStore::append_teacher_score(tmp.path(), &s1).unwrap();

    // Clip 2: high-conf offline teacher corrects fast split-word error -> Teacher-Authority
    // auto-admits with high_value_error=true (1.75x training weight)!
    let pcm2 = synthetic_pcm(2.4);
    let c2 = inbox
        .capture_clip(
            "sess_1",
            2,
            35_000,
            35_000 + pcm2.len() as u64,
            "I'M TEACHING A CLASS TO DAY",
            0.89,
            0.52,
            &pcm2,
            3_000,
        )
        .unwrap()
        .unwrap();
    let s2 = LiveTeacherScore::from_inference(
        &c2,
        "thewhisper-large-v3-turbo",
        "rev1",
        "int8",
        "I'm teaching a class today.",
        0.97,
        0.91,
        Some(0.01),
        1.0,
        450,
        4_000,
    );
    LiveInboxStore::append_teacher_score(tmp.path(), &s2).unwrap();

    // Clip 3: borderline teacher confidence -> stays FlaggedDiff for human review/editing.
    let pcm3 = synthetic_pcm(2.2);
    let c3 = inbox
        .capture_clip(
            "sess_1",
            3,
            80_000,
            80_000 + pcm3.len() as u64,
            "WE DEPLOYED JANKER TODAY",
            0.74,
            0.41,
            &pcm3,
            4_500,
        )
        .unwrap()
        .unwrap();
    let s3 = LiveTeacherScore::from_inference(
        &c3,
        "thewhisper-large-v3-turbo",
        "rev1",
        "int8",
        "We deployed Jankurai today.",
        0.82,
        0.46,
        Some(0.04),
        1.0,
        410,
        4_800,
    );
    LiveInboxStore::append_teacher_score(tmp.path(), &s3).unwrap();

    let (auto, flagged) = inbox
        .reconcile_scores(&mut ledger, "sess_1", "ben--bose", "chain1", &cfg, 5_000)
        .unwrap();
    assert_eq!(auto, vec![c1.clip_id.clone(), c2.clip_id.clone()]);
    assert_eq!(flagged, vec![c3.clip_id.clone()]);

    let mat = ledger.materialize().unwrap();
    assert_eq!(mat.captures.len(), 2);
    assert_eq!(mat.captures[0].split, DataSplit::Train);
    assert!(!mat.captures[0].high_value_error);
    assert_eq!(mat.captures[1].split, DataSplit::Train);
    assert!(mat.captures[1].high_value_error);
    assert_eq!(mat.captures[1].spoken_text, "I'm teaching a class today.");

    let diffs = inbox.pending_diffs(&cfg);
    assert_eq!(diffs.len(), 1);
    assert_eq!(diffs[0].capture.clip_id, c3.clip_id);

    // User presses [t] to accept teacher text -> enters ledger as high-value error (1.75x)!
    let admitted = inbox
        .admit_manual(
            &mut ledger,
            &c3.clip_id,
            LiveClipDecision::AcceptedTeacher,
            "We deployed Jankurai today.",
            DecidedBy::UserTui,
            "sess_1",
            "ben--bose",
            "chain1",
            6_000,
        )
        .unwrap()
        .unwrap();
    assert_eq!(admitted.split, DataSplit::Train);
    assert!(admitted.high_value_error);
    assert_eq!(admitted.spoken_text, "We deployed Jankurai today.");
    assert!(inbox.pending_diffs(&cfg).is_empty());
}

#[test]
fn enforces_anti_dominance_noise_skip_and_held_out_anti_leakage() {
    let tmp = tempfile::tempdir().unwrap();
    let mut ledger = ProfileLedger::open(tmp.path()).unwrap();

    // Seed a Dev prompt in ledger to verify live speech matching its 6-gram never leaks into Train.
    let dev_prompt = (0..1024)
        .map(|index| {
            PromptItem::new(
                PromptTier::CorePhonetic,
                "builtin",
                "Bright clouds drifted past the quiet harbor before sunrise.",
                "Bright clouds drifted past the quiet harbor before sunrise.",
                Some(&format!("dev_fam_{index}")),
            )
        })
        .find(|prompt| prompt.split == DataSplit::Dev)
        .unwrap();
    let dev_pcm = synthetic_pcm(2.5);
    let pending = PendingSave {
        attempt_id: 1,
        prompt: dev_prompt,
        live_hyp: "bright clouds drifted past the quiet harbor before sunrise".into(),
        final_hyp: None,
        pcm_16k: dev_pcm.clone(),
        word_sim: 1.0,
        char_sim: 1.0,
        rate: measure_rate(
            "Bright clouds drifted past the quiet harbor before sunrise.",
            &dev_pcm,
        ),
        target_rate: RateBucket::Normal,
        high_value_error: false,
        acoustic_drift: false,
        note: "dev".into(),
        captured_at_ms: 500,
        commit_deadline_ms: 600,
    };
    ledger
        .commit_pending(&pending, "s0", "ben--bose", "c1", 600)
        .unwrap();

    let mut inbox = LiveInboxStore::open(tmp.path()).unwrap();
    let cfg = AgreementConfig {
        max_auto_repeats_per_phrase: 1,
        ..AgreementConfig::default()
    };

    // Live clip accidentally repeating the held-out Dev sentence must NOT leak into Train!
    let c_leak = inbox
        .capture_clip(
            "s1",
            10,
            0,
            dev_pcm.len() as u64,
            "Bright clouds drifted past the quiet harbor before sunrise.",
            0.98,
            0.95,
            &dev_pcm,
            1_000,
        )
        .unwrap()
        .unwrap();
    let s_leak = LiveTeacherScore::from_inference(
        &c_leak,
        "thewhisper-large-v3-turbo",
        "rev1",
        "int8",
        "Bright clouds drifted past the quiet harbor before sunrise.",
        0.98,
        0.95,
        Some(0.01),
        1.0,
        200,
        1_500,
    );
    LiveInboxStore::append_teacher_score(tmp.path(), &s_leak).unwrap();

    // Pure-noise clip is auto-discarded without spamming review queue.
    let pcm_noise = synthetic_pcm(1.5);
    let c_noise = inbox
        .capture_clip(
            "s1",
            11,
            0,
            pcm_noise.len() as u64,
            "uh huh yeah",
            0.50,
            0.40,
            &pcm_noise,
            2_000,
        )
        .unwrap()
        .unwrap();
    let s_noise = LiveTeacherScore::from_inference(
        &c_noise,
        "thewhisper-large-v3-turbo",
        "rev1",
        "int8",
        "",
        0.30,
        0.20,
        Some(0.92),
        1.0,
        180,
        2_500,
    );
    LiveInboxStore::append_teacher_score(tmp.path(), &s_noise).unwrap();

    let (auto, flagged) = inbox
        .reconcile_scores(&mut ledger, "s1", "ben--bose", "c1", &cfg, 3_000)
        .unwrap();
    assert!(auto.is_empty());
    assert!(flagged.is_empty());
    assert_eq!(ledger.materialize().unwrap().captures.len(), 1);
}

#[test]
fn rejects_tampered_live_wav_before_ledger_commit() {
    let tmp = tempfile::tempdir().unwrap();
    let mut ledger = ProfileLedger::open(tmp.path()).unwrap();
    let mut inbox = LiveInboxStore::open(tmp.path()).unwrap();
    let pcm = synthetic_pcm(1.8);
    let cap = inbox
        .capture_clip(
            "s1",
            1,
            0,
            pcm.len() as u64,
            "testing audio hash check",
            0.95,
            0.90,
            &pcm,
            1_000,
        )
        .unwrap()
        .unwrap();
    // Overwrite WAV with different samples.
    // Preserve the valid format and length so this specifically exercises PCM identity.
    let mut tampered = pcm.clone();
    tampered[0] ^= 1;
    ultra_frontend::write_wav_pcm16(
        &tmp.path().join(&cap.audio_relpath),
        crate::rate::SAMPLE_RATE_HZ,
        &tampered,
    )
    .unwrap();
    let err = inbox
        .admit_manual(
            &mut ledger,
            &cap.clip_id,
            LiveClipDecision::AcceptedFast,
            "testing audio hash check",
            DecidedBy::UserTui,
            "s1",
            "ben--bose",
            "c1",
            2_000,
        )
        .unwrap_err();
    assert!(err.contains("decoded PCM hash mismatch"), "{err}");
    assert!(ledger.materialize().unwrap().captures.is_empty());
}

#[test]
fn reopen_clip_undoes_ledger_commit_and_restores_flagged_diff_across_reload() {
    let tmp = tempfile::tempdir().unwrap();
    let mut ledger = ProfileLedger::open(tmp.path()).unwrap();
    let mut inbox = LiveInboxStore::open(tmp.path()).unwrap();
    let pcm = synthetic_pcm(2.0);
    let cap = inbox
        .capture_clip(
            "s1",
            1,
            0,
            pcm.len() as u64,
            "I'M TEACHING A CLASS TO DAY",
            0.80,
            0.60,
            &pcm,
            1_000,
        )
        .unwrap()
        .unwrap();
    let score = LiveTeacherScore::from_inference(
        &cap,
        "thewhisper-large-v3-turbo",
        "rev1",
        "int8",
        "I'm teaching a class today.",
        0.95,
        0.85,
        Some(0.02),
        1.1,
        100,
        1_500,
    );
    LiveInboxStore::append_teacher_score(tmp.path(), &score).unwrap();
    inbox.reload_scores().unwrap();

    inbox
        .admit_manual(
            &mut ledger,
            &cap.clip_id,
            LiveClipDecision::AcceptedTeacher,
            "I'm teaching a class today.",
            DecidedBy::UserTui,
            "s1",
            "ben--bose",
            "c1",
            2_000,
        )
        .unwrap();
    assert_eq!(ledger.materialize().unwrap().captures.len(), 1);
    assert!(inbox.pending_diffs(&AgreementConfig::default()).is_empty());

    // Undo restores clip to pending_diffs and tombstones ledger entry.
    inbox.reopen_clip(&mut ledger, &cap.clip_id, 2_500).unwrap();
    assert_eq!(ledger.materialize().unwrap().captures.len(), 0);
    assert_eq!(inbox.pending_diffs(&AgreementConfig::default()).len(), 1);

    // Reloading from disk preserves reopened state.
    let reloaded = LiveInboxStore::open(tmp.path()).unwrap();
    assert_eq!(reloaded.pending_diffs(&AgreementConfig::default()).len(), 1);
}

#[test]
fn two_family_teacher_consensus_waits_for_both_and_flags_consensus_or_split() {
    let tmp = tempfile::tempdir().unwrap();
    let mut ledger = ProfileLedger::open(tmp.path()).unwrap();
    let mut inbox = LiveInboxStore::open(tmp.path()).unwrap();
    let pcm = synthetic_pcm(2.0);
    let cap = inbox
        .capture_clip(
            "s1",
            1,
            0,
            pcm.len() as u64,
            "I'M TEACHING A CLASS TO DAY",
            0.80,
            0.60,
            &pcm,
            1_000,
        )
        .unwrap()
        .unwrap();

    let cfg2 = AgreementConfig {
        required_teachers: 2,
        ..AgreementConfig::default()
    };
    let s1 = LiveTeacherScore::from_inference(
        &cap,
        "thewhisper-large-v3-turbo",
        "rev_w",
        "int8",
        "I'm teaching a class today.",
        0.95,
        0.88,
        Some(0.01),
        1.0,
        200,
        1_200,
    );
    LiveInboxStore::append_teacher_score(tmp.path(), &s1).unwrap();
    let (auto1, flag1) = inbox
        .reconcile_scores(&mut ledger, "s1", "ben--bose", "c1", &cfg2, 1_300)
        .unwrap();
    assert!(auto1.is_empty() && flag1.is_empty());
    assert_eq!(inbox.counts(&cfg2).queued, 1);

    // Second independent teacher (Qwen3-ASR) agrees with Whisper at high confidence
    // -> 2/2 consensus auto-admits with high_value_error=true!
    let s2 = LiveTeacherScore::from_inference(
        &cap,
        "musci-qwen3-asr",
        "rev_q",
        "int8",
        "I'm teaching a class today.",
        0.97,
        0.90,
        Some(0.01),
        1.0,
        180,
        1_400,
    );
    LiveInboxStore::append_teacher_score(tmp.path(), &s2).unwrap();
    let (auto2, flag2) = inbox
        .reconcile_scores(&mut ledger, "s1", "ben--bose", "c1", &cfg2, 1_500)
        .unwrap();
    assert_eq!(auto2, vec![cap.clip_id.clone()]);
    assert!(flag2.is_empty());
    let mat = ledger.materialize().unwrap();
    assert_eq!(mat.captures.len(), 1);
    assert!(mat.captures[0].high_value_error);
    let summary = inbox
        .summaries(&cfg2)
        .into_iter()
        .find(|s| s.capture.clip_id == cap.clip_id)
        .unwrap();
    assert!(matches!(
        summary.state,
        LiveClipState::AutoAdmitted {
            decided_by: DecidedBy::AutoTeacherConsensus,
            ..
        }
    ));

    // Clip B: 2/2 teachers agree on text, but confidence is borderline -> stays FlaggedDiff!
    let cap_b = inbox
        .capture_clip(
            "s1",
            2,
            40_000,
            40_000 + pcm.len() as u64,
            "MAYBE MUMBLE WORD HERE",
            0.65,
            0.40,
            &pcm,
            2_000,
        )
        .unwrap()
        .unwrap();
    for (m, rev, mean, min) in [
        ("thewhisper-large-v3-turbo", "rev_w", 0.80, 0.40),
        ("musci-qwen3-asr", "rev_q", 0.82, 0.42),
    ] {
        let sc = LiveTeacherScore::from_inference(
            &cap_b,
            m,
            rev,
            "int8",
            "Maybe mumbled words here.",
            mean,
            min,
            Some(0.04),
            1.0,
            190,
            2_100,
        );
        LiveInboxStore::append_teacher_score(tmp.path(), &sc).unwrap();
    }

    // Clip C: 2 high-conf teachers disagree with EACH OTHER (1/2 split) -> stays FlaggedDiff!
    let cap_c = inbox
        .capture_clip(
            "s1",
            3,
            80_000,
            80_000 + pcm.len() as u64,
            "DEPLOY THE NEW FEATURE",
            0.80,
            0.55,
            &pcm,
            2_500,
        )
        .unwrap()
        .unwrap();
    LiveInboxStore::append_teacher_score(
        tmp.path(),
        &LiveTeacherScore::from_inference(
            &cap_c,
            "thewhisper-large-v3-turbo",
            "rev_w",
            "int8",
            "Deploy the new feature.",
            0.96,
            0.90,
            Some(0.01),
            1.0,
            190,
            2_600,
        ),
    )
    .unwrap();
    LiveInboxStore::append_teacher_score(
        tmp.path(),
        &LiveTeacherScore::from_inference(
            &cap_c,
            "musci-qwen3-asr",
            "rev_q",
            "int8",
            "Deploy the new future.",
            0.95,
            0.89,
            Some(0.01),
            1.0,
            190,
            2_700,
        ),
    )
    .unwrap();

    let (auto3, flag3) = inbox
        .reconcile_scores(&mut ledger, "s1", "ben--bose", "c1", &cfg2, 3_000)
        .unwrap();
    assert!(auto3.is_empty());
    assert_eq!(flag3.len(), 2);
    let diffs = inbox.pending_diffs(&cfg2);
    assert_eq!(diffs.len(), 2);
    let diff_b = diffs
        .iter()
        .find(|d| d.capture.clip_id == cap_b.clip_id)
        .unwrap();
    match &diff_b.state {
        LiveClipState::FlaggedDiff {
            consensus, reason, ..
        } => {
            assert_eq!(*consensus, Some((2, 2)));
            assert!(reason.contains("2/2 teachers agree"), "{reason}");
        }
        other => panic!("expected FlaggedDiff, got {other:?}"),
    }
    let diff_c = diffs
        .iter()
        .find(|d| d.capture.clip_id == cap_c.clip_id)
        .unwrap();
    match &diff_c.state {
        LiveClipState::FlaggedDiff { consensus, .. } => {
            assert_eq!(*consensus, Some((1, 2)));
        }
        other => panic!("expected split FlaggedDiff, got {other:?}"),
    }
}

#[test]
fn reopened_auto_admitted_clip_is_not_re_auto_admitted_and_reedit_tombstones_old_utt() {
    let tmp = tempfile::tempdir().unwrap();
    let mut ledger = ProfileLedger::open(tmp.path()).unwrap();
    let mut inbox = LiveInboxStore::open(tmp.path()).unwrap();
    let cfg = AgreementConfig::default();
    let pcm = synthetic_pcm(2.1);
    let cap = inbox
        .capture_clip(
            "s1",
            1,
            0,
            pcm.len() as u64,
            "I'M TEACHING A CLASS TO DAY",
            0.82,
            0.50,
            &pcm,
            1_000,
        )
        .unwrap()
        .unwrap();
    LiveInboxStore::append_teacher_score(
        tmp.path(),
        &LiveTeacherScore::from_inference(
            &cap,
            "thewhisper-large-v3-turbo",
            "rev1",
            "int8",
            "I'm teaching a class today.",
            0.96,
            0.90,
            Some(0.01),
            1.0,
            250,
            1_500,
        ),
    )
    .unwrap();
    let (auto, _) = inbox
        .reconcile_scores(&mut ledger, "s1", "ben--bose", "c1", &cfg, 2_000)
        .unwrap();
    assert_eq!(auto, vec![cap.clip_id.clone()]);
    assert_eq!(ledger.materialize().unwrap().captures.len(), 1);

    // Re-editing an AutoAdmitted clip tombstones the old utt_id and writes the corrected text.
    let edited = inbox
        .admit_manual(
            &mut ledger,
            &cap.clip_id,
            LiveClipDecision::AcceptedEdited,
            "I'm teaching a class today!",
            DecidedBy::UserTui,
            "s1",
            "ben--bose",
            "c1",
            2_500,
        )
        .unwrap()
        .unwrap();
    let mat = ledger.materialize().unwrap();
    assert_eq!(mat.captures.len(), 1);
    assert_eq!(mat.captures[0].utt_id, edited.utt_id);
    assert_eq!(mat.captures[0].spoken_text, "I'm teaching a class today!");

    // Reopening the clip prevents subsequent reconcile_scores from silently re-auto-admitting it.
    inbox.reopen_clip(&mut ledger, &cap.clip_id, 3_000).unwrap();
    assert!(ledger.materialize().unwrap().captures.is_empty());
    let (auto_after, _) = inbox
        .reconcile_scores(&mut ledger, "s1", "ben--bose", "c1", &cfg, 3_500)
        .unwrap();
    assert!(auto_after.is_empty());
    assert!(ledger.materialize().unwrap().captures.is_empty());
    assert_eq!(inbox.pending_diffs(&cfg).len(), 1);
}

#[test]
fn clip_quality_score_orders_consensus_above_single_high_above_borderline_and_unscored() {
    let tmp = tempfile::tempdir().unwrap();
    let mut inbox = LiveInboxStore::open(tmp.path()).unwrap();
    let pcm = synthetic_pcm(2.0);
    let cap = inbox
        .capture_clip(
            "s1",
            1,
            0,
            pcm.len() as u64,
            "hello world test",
            0.85,
            0.70,
            &pcm,
            1_000,
        )
        .unwrap()
        .unwrap();
    let s_hi_1 = LiveTeacherScore::from_inference(
        &cap,
        "thewhisper-large-v3-turbo",
        "r1",
        "int8",
        "Hello world test.",
        0.95,
        0.88,
        Some(0.01),
        1.0,
        200,
        1_100,
    );
    let s_hi_2 = LiveTeacherScore::from_inference(
        &cap,
        "musci-qwen3-asr",
        "r2",
        "int8",
        "Hello world test.",
        0.94,
        0.86,
        Some(0.01),
        1.0,
        200,
        1_200,
    );
    let s_mid = LiveTeacherScore::from_inference(
        &cap,
        "thewhisper-large-v3-turbo",
        "r1",
        "int8",
        "Hello world test.",
        0.78,
        0.45,
        Some(0.05),
        1.0,
        200,
        1_300,
    );
    let s_split_2 = LiveTeacherScore::from_inference(
        &cap,
        "musci-qwen3-asr",
        "r2",
        "int8",
        "Yellow world rest.",
        0.94,
        0.86,
        Some(0.01),
        1.0,
        200,
        1_400,
    );
    let q_consensus = clip_quality_score(&cap, &[s_hi_1.clone(), s_hi_2]).unwrap();
    let q_single_hi = clip_quality_score(&cap, std::slice::from_ref(&s_hi_1)).unwrap();
    let q_split = clip_quality_score(&cap, &[s_hi_1, s_split_2]).unwrap();
    let q_mid = clip_quality_score(&cap, &[s_mid]).unwrap();
    let q_unscored = clip_quality_score(&cap, &[]);
    assert!(q_consensus > q_single_hi, "{q_consensus} vs {q_single_hi}");
    assert!(q_single_hi > q_mid, "{q_single_hi} vs {q_mid}");
    assert!(q_single_hi > q_split, "{q_single_hi} vs {q_split}");
    assert!(q_unscored.is_none(), "unscored clips should yield None");
}

#[path = "live_inbox_retention_tests.rs"]
mod retention;
