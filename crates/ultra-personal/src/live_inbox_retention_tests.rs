use super::*;

#[test]
fn auto_admit_retains_original_live_wav_and_ledger_wav_through_reedit() {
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
    let original_live_bytes = std::fs::read(&live_wav).unwrap();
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
    assert!(
        live_wav.exists(),
        "durable original live WAV must remain retained"
    );
    assert_eq!(std::fs::read(&live_wav).unwrap(), original_live_bytes);
    let mat = ledger.materialize().unwrap();
    assert_eq!(mat.captures.len(), 1);
    assert!(tmp.path().join(&mat.captures[0].audio_relpath).is_file());

    // Original and approved copies both remain readable; re-editing withdraws only
    // the prior ledger label via LedgerPayload::Undo, preserving every WAV.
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
fn accept_reject_prune_and_reopen_retain_every_original_wav_byte() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let mut ledger = ProfileLedger::open(&root).unwrap();
    let mut inbox = LiveInboxStore::open(&root).unwrap();
    let pcm = synthetic_pcm(2.0);
    let accepted = inbox
        .capture_clip(
            "recording",
            1,
            0,
            pcm.len() as u64,
            "Keep every captured training take.",
            0.9,
            0.9,
            &pcm,
            1,
        )
        .unwrap()
        .unwrap();
    let rejected = inbox
        .capture_clip(
            "recording",
            2,
            0,
            pcm.len() as u64,
            "Keep rejected raw takes as well.",
            0.9,
            0.9,
            &pcm,
            1,
        )
        .unwrap()
        .unwrap();
    assert_ne!(
        accepted.clip_id, rejected.clip_id,
        "identical timing and PCM cannot overwrite another capture"
    );
    let originals = [&accepted, &rejected].map(|cap| {
        (
            root.join(&cap.audio_relpath),
            std::fs::read(root.join(&cap.audio_relpath)).unwrap(),
        )
    });
    let record = inbox
        .admit_manual(
            &mut ledger,
            &accepted.clip_id,
            LiveClipDecision::AcceptedFast,
            &accepted.fast_text,
            DecidedBy::UserTui,
            "admission",
            "fixture-profile",
            "fixture-chain",
            2,
        )
        .unwrap()
        .unwrap();
    let approved_path = root.join(&record.audio_relpath);
    let approved_bytes = std::fs::read(&approved_path).unwrap();
    inbox
        .discard_clip(&rejected.clip_id, DecidedBy::UserTui, 3)
        .unwrap();
    assert_eq!(inbox.prune_decided_wavs(None), 2);
    inbox
        .reopen_clip(&mut ledger, &accepted.clip_id, 4)
        .unwrap();
    for (path, bytes) in originals {
        assert_eq!(std::fs::read(path).unwrap(), bytes);
    }
    assert_eq!(std::fs::read(approved_path).unwrap(), approved_bytes);
    assert_eq!(inbox.verified_clip_pcm(&accepted.clip_id).unwrap(), pcm);
    assert!(ledger.materialize().unwrap().captures.is_empty());
    assert_eq!(ledger.capture_history().unwrap().len(), 1);
}

#[test]
fn limited_reconciliation_advances_past_unscored_items_and_strict_pcm_detects_changes() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let mut ledger = ProfileLedger::open(&root).unwrap();
    let mut inbox = LiveInboxStore::open(&root).unwrap();
    let pcm = synthetic_pcm(2.0);
    let first = inbox
        .capture_clip(
            "recording",
            1,
            0,
            pcm.len() as u64,
            "This unscored item must not block progress.",
            0.95,
            0.95,
            &pcm,
            1,
        )
        .unwrap()
        .unwrap();
    let second = inbox
        .capture_clip(
            "recording",
            2,
            0,
            pcm.len() as u64,
            "This second item has teacher agreement.",
            0.95,
            0.95,
            &pcm,
            2,
        )
        .unwrap()
        .unwrap();
    let score = LiveTeacherScore::from_inference(
        &second,
        "teacher",
        "rev1",
        "fp32",
        &second.fast_text,
        0.99,
        0.95,
        Some(0.01),
        1.0,
        10,
        3,
    );
    LiveInboxStore::append_teacher_score(&root, &score).unwrap();
    let cfg = AgreementConfig::default();
    assert!(inbox
        .reconcile_scores_limited(
            &mut ledger,
            "admit",
            "fixture-profile",
            "fixture-chain",
            &cfg,
            4,
            1
        )
        .unwrap()
        .0
        .is_empty());
    assert_eq!(
        inbox
            .reconcile_scores_limited(
                &mut ledger,
                "admit",
                "fixture-profile",
                "fixture-chain",
                &cfg,
                5,
                1
            )
            .unwrap()
            .0,
        vec![second.clip_id.clone()]
    );
    assert_eq!(ledger.capture_history().unwrap().len(), 1);
    let path = root.join(&first.audio_relpath);
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[44] ^= 1;
    std::fs::write(&path, bytes).unwrap();
    assert!(inbox.verified_clip_pcm(&first.clip_id).is_err());
}

#[test]
fn decision_append_failure_retries_same_supervised_capture_without_duplicate_ledger_rows() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let mut ledger = ProfileLedger::open(&root).unwrap();
    let mut inbox = LiveInboxStore::open(&root).unwrap();
    let pcm = synthetic_pcm(2.0);
    let cap = inbox
        .capture_clip(
            "record",
            1,
            0,
            pcm.len() as u64,
            "Retry the same supervised capture safely.",
            0.95,
            0.95,
            &pcm,
            1,
        )
        .unwrap()
        .unwrap();
    crate::storage::fail_next("live_decision_append");
    assert!(inbox
        .admit_manual(
            &mut ledger,
            &cap.clip_id,
            LiveClipDecision::AcceptedFast,
            &cap.fast_text,
            DecidedBy::UserTui,
            "admit",
            "fixture-profile",
            "fixture-chain",
            2
        )
        .is_err());
    assert_eq!(ledger.capture_history().unwrap().len(), 1);
    inbox
        .admit_manual(
            &mut ledger,
            &cap.clip_id,
            LiveClipDecision::AcceptedFast,
            &cap.fast_text,
            DecidedBy::UserTui,
            "admit",
            "fixture-profile",
            "fixture-chain",
            3,
        )
        .unwrap()
        .unwrap();
    assert_eq!(ledger.capture_history().unwrap().len(), 1);
    assert_eq!(inbox.verified_clip_pcm(&cap.clip_id).unwrap(), pcm);
}

#[test]
fn withdrawn_short_held_out_label_stays_excluded_and_original_audio_is_retained() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let mut ledger = ProfileLedger::open(&root).unwrap();
    let text = "Keep this heldout phrase.";
    let prompt = (0..1024)
        .map(|index| {
            PromptItem::new(
                PromptTier::CorePhonetic,
                "fixture",
                text,
                text,
                Some(&format!("heldout-{index}")),
            )
        })
        .find(|prompt| prompt.split == DataSplit::Dev)
        .unwrap();
    let pcm = synthetic_pcm(2.0);
    let pending = PendingSave {
        attempt_id: 1,
        prompt,
        live_hyp: text.into(),
        final_hyp: None,
        pcm_16k: pcm.clone(),
        word_sim: 1.0,
        char_sim: 1.0,
        rate: measure_rate(text, &pcm),
        target_rate: RateBucket::Normal,
        high_value_error: false,
        acoustic_drift: false,
        note: "heldout".into(),
        captured_at_ms: 1,
        commit_deadline_ms: 2,
    };
    let heldout = ledger
        .commit_pending(&pending, "heldout", "fixture-profile", "fixture-chain", 2)
        .unwrap();
    ledger
        .append_undo(&heldout.utt_id, &heldout.prompt_id, "withdraw", 3)
        .unwrap();
    let mut inbox = LiveInboxStore::open(&root).unwrap();
    let cap = inbox
        .capture_clip("record", 1, 0, pcm.len() as u64, text, 0.95, 0.95, &pcm, 4)
        .unwrap()
        .unwrap();
    let original = std::fs::read(root.join(&cap.audio_relpath)).unwrap();
    assert!(inbox
        .admit_manual(
            &mut ledger,
            &cap.clip_id,
            LiveClipDecision::AcceptedFast,
            text,
            DecidedBy::UserTui,
            "admit",
            "fixture-profile",
            "fixture-chain",
            5
        )
        .unwrap()
        .is_none());
    inbox.prune_decided_wavs(None);
    assert_eq!(
        std::fs::read(root.join(&cap.audio_relpath)).unwrap(),
        original
    );
    assert_eq!(ledger.capture_history().unwrap().len(), 1);
    assert!(ledger.materialize().unwrap().captures.is_empty());
}
