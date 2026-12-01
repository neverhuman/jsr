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

    // Clip 2: real disagreement ("I'M TEACHING A CLASS TO DAY" vs "I'm teaching a class today.")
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

    let (auto, flagged) = inbox
        .reconcile_scores(&mut ledger, "sess_1", "ben--bose", "chain1", &cfg, 5_000)
        .unwrap();
    assert_eq!(auto, vec![c1.clip_id.clone()]);
    assert_eq!(flagged, vec![c2.clip_id.clone()]);

    let mat = ledger.materialize().unwrap();
    assert_eq!(mat.captures.len(), 1);
    assert_eq!(mat.captures[0].split, DataSplit::Train);
    assert!(!mat.captures[0].high_value_error);

    let diffs = inbox.pending_diffs(&cfg);
    assert_eq!(diffs.len(), 1);
    assert_eq!(diffs[0].capture.clip_id, c2.clip_id);

    // User presses [t] to accept teacher text -> enters ledger as high-value error (1.75x)!
    let admitted = inbox
        .admit_manual(
            &mut ledger,
            &c2.clip_id,
            LiveClipDecision::AcceptedTeacher,
            "I'm teaching a class today.",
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
    assert_eq!(admitted.spoken_text, "I'm teaching a class today.");
    assert!(inbox.pending_diffs(&cfg).is_empty());
}

#[test]
fn enforces_anti_dominance_noise_skip_and_held_out_anti_leakage() {
    let tmp = tempfile::tempdir().unwrap();
    let mut ledger = ProfileLedger::open(tmp.path()).unwrap();

    // Seed a Dev prompt in ledger to verify live speech matching its 6-gram never leaks into Train.
    let mut dev_prompt = PromptItem::new(
        PromptTier::CorePhonetic,
        "builtin",
        "Bright clouds drifted past the quiet harbor before sunrise.",
        "Bright clouds drifted past the quiet harbor before sunrise.",
        Some("dev_fam"),
    );
    dev_prompt.split = DataSplit::Dev;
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
    let tampered = synthetic_pcm(1.9);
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
    assert!(err.contains("SHA mismatch"));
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
fn auto_admit_prunes_temporary_live_wav_while_keeping_ledger_wav() {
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
            "we should ship this feature cleanly",
            0.94,
            0.88,
            &pcm,
            1_000,
        )
        .unwrap()
        .unwrap();
    let live_wav = tmp.path().join(&cap.audio_relpath);
    assert!(live_wav.is_file());
    let score = LiveTeacherScore::from_inference(
        &cap,
        "thewhisper-large-v3-turbo",
        "rev1",
        "int8",
        "We should ship this feature cleanly.",
        0.96,
        0.88,
        Some(0.01),
        1.05,
        90,
        1_200,
    );
    LiveInboxStore::append_teacher_score(tmp.path(), &score).unwrap();
    let (auto, _) = inbox
        .reconcile_scores(
            &mut ledger,
            "s1",
            "ben--bose",
            "c1",
            &AgreementConfig::default(),
            2_000,
        )
        .unwrap();
    assert_eq!(auto.len(), 1);
    assert!(!live_wav.exists(), "temporary live WAV should be pruned");
    let mat = ledger.materialize().unwrap();
    assert_eq!(mat.captures.len(), 1);
    assert!(tmp.path().join(&mat.captures[0].audio_relpath).is_file());

    // Even after temporary live WAV pruning, resolve_clip_wav finds the ledger WAV and
    // re-editing replaces the auto-admitted entry cleanly via LedgerPayload::Undo!
    let resolved = inbox.resolve_clip_wav(&cap.clip_id).unwrap();
    assert!(resolved.is_file());
    let edited = inbox
        .admit_manual(
            &mut ledger,
            &cap.clip_id,
            LiveClipDecision::AcceptedEdited,
            "We should ship this feature super cleanly.",
            DecidedBy::UserTui,
            "s1",
            "ben--bose",
            "c1",
            3_000,
        )
        .unwrap()
        .unwrap();
    let mat2 = ledger.materialize().unwrap();
    assert_eq!(mat2.captures.len(), 1);
    assert_eq!(mat2.captures[0].utt_id, edited.utt_id);
    assert_eq!(
        mat2.captures[0].spoken_text,
        "We should ship this feature super cleanly."
    );
    assert!(mat2.captures[0].high_value_error);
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

    // Second independent teacher (Qwen3-ASR) agrees with Whisper -> 2/2 consensus vs Fast!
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
    let (_, flag2) = inbox
        .reconcile_scores(&mut ledger, "s1", "ben--bose", "c1", &cfg2, 1_500)
        .unwrap();
    assert_eq!(flag2.len(), 1);
    let diffs = inbox.pending_diffs(&cfg2);
    assert_eq!(diffs.len(), 1);
    match &diffs[0].state {
        LiveClipState::FlaggedDiff {
            consensus, reason, ..
        } => {
            assert_eq!(*consensus, Some((2, 2)));
            assert!(reason.contains("2/2 teachers agree"));
        }
        other => panic!("expected FlaggedDiff, got {other:?}"),
    }
}
