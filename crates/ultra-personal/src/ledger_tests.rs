use super::*;
use crate::bank::PromptItem;
use crate::rate::measure_rate;

#[test]
fn ledger_commits_wav_verifies_hash_chain_and_honors_undo_tombstones() {
    let tmp = tempfile::tempdir().unwrap();
    let mut ledger = ProfileLedger::open(tmp.path().canonicalize().unwrap()).unwrap();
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
    drop(ledger);
    let mut reopened = ProfileLedger::open(tmp.path().canonicalize().unwrap()).unwrap();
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

#[test]
fn complex_float_payloads_reopen_after_every_append_without_rewriting_bytes() {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let mut random = 0x9e37_79b9_7f4a_7c15u64;
    for attempt in 0..32 {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        let value = f64::from_bits((1022u64 << 52) | (random & ((1u64 << 52) - 1)));
        let mut ledger = ProfileLedger::open(&root).unwrap();
        ledger
            .append(LedgerPayload::EvalReceipt {
                generation: format!("synthetic_{attempt}"),
                rate_bucket: RateBucket::Normal,
                dev_wer: value,
                dev_words: 100,
                promoted: false,
                at_ms: attempt,
            })
            .unwrap();
        let before = fs::read(ledger.ledger_path()).unwrap();
        drop(ledger);
        let reopened = ProfileLedger::open(&root).unwrap();
        assert_eq!(fs::read(reopened.ledger_path()).unwrap(), before);
    }
}

#[test]
fn explicitly_requested_profile_verification_is_read_only() {
    let Ok(root) = std::env::var("ISOSYLL_PERSONAL_VERIFY_PROFILE") else {
        return;
    };
    let root = Path::new(&root);
    let path = root.join("ledger.jsonl");
    let original = fs::read(&path).expect("requested ledger must exist");
    let count = verify_profile_data(root).expect("requested profile integrity verification failed");
    assert!(
        sha256_hex(&fs::read(&path).unwrap()) == sha256_hex(&original),
        "verification must leave source ledger byte-exact"
    );
    eprintln!(
        "verified_profile_capture_count={count} ledger_sha256={}",
        sha256_hex(&original)
    );
}

fn synthetic_float_pending(attempt_id: u64, value: f64) -> PendingSave {
    let prompt = PromptItem::new(
        PromptTier::CorePhonetic,
        "synthetic",
        "Only synthetic audio is used for this fixture.",
        "Only synthetic audio is used for this fixture.",
        None,
    );
    let pcm: Vec<i16> = (0..32_000).map(|i| ((i % 200) as i16) * 60).collect();
    PendingSave {
        attempt_id,
        prompt: prompt.clone(),
        live_hyp: prompt.spoken_text.clone(),
        final_hyp: None,
        rate: measure_rate(&prompt.spoken_text, &pcm),
        pcm_16k: pcm,
        word_sim: value,
        char_sim: value,
        target_rate: RateBucket::Normal,
        high_value_error: false,
        acoustic_drift: false,
        note: "synthetic float regression".into(),
        captured_at_ms: 1_000,
        commit_deadline_ms: 5_000,
    }
}

#[test]
fn capture_float_payloads_survive_restarts_and_portable_snapshot_roundtrip() {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let profile = root.join("profile");
    let mut random = 0x9e37_79b9_7f4a_7c15u64;
    for attempt in 0..32 {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        let value = f64::from_bits((1022u64 << 52) | (random & ((1u64 << 52) - 1)));
        let mut pending = synthetic_float_pending(attempt, value);
        pending.rate.wpm = f32::from_bits((134u32 << 23) | (random as u32 & ((1u32 << 23) - 1)));
        pending.rate.syllables_per_sec =
            f32::from_bits((129u32 << 23) | (random as u32 & ((1u32 << 23) - 1)));
        let mut ledger = ProfileLedger::open(&profile).unwrap();
        ledger
            .commit_pending(
                &pending,
                "synthetic_float_session",
                "float-fixture",
                "float-chain",
                attempt,
            )
            .unwrap();
        let before = fs::read(ledger.ledger_path()).unwrap();
        drop(ledger);
        let ledger = ProfileLedger::open(&profile).unwrap();
        assert_eq!(fs::read(ledger.ledger_path()).unwrap(), before);
        assert_eq!(
            ledger.materialize().unwrap().captures.len(),
            attempt as usize + 1
        );
    }
    let ledger = ProfileLedger::open(&profile).unwrap();
    let original = fs::read(ledger.ledger_path()).unwrap();
    let exported = std::env::var_os("ISOSYLL_PERSONAL_FLOAT_SNAPSHOT_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("portable"));
    assert_eq!(
        ledger
            .export_portable_snapshot("float-regression", &exported)
            .unwrap()
            .total_captures,
        32
    );
    let imported = root.join("relocated");
    assert_eq!(
        crate::snapshot::import_portable_snapshot(&exported, &imported)
            .unwrap()
            .total_captures,
        32
    );
    assert_eq!(fs::read(imported.join("ledger.jsonl")).unwrap(), original);
    assert_eq!(fs::read(ledger.ledger_path()).unwrap(), original);
}

#[test]
fn valid_complex_float_uncertain_commit_reconciles_without_rewriting_ledger() {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let pending = synthetic_float_pending(1, f64::from_bits(0x3fe3_1415_9265_3589));
    let mut ledger = ProfileLedger::open(&root).unwrap();
    storage::fail_next("ledger_sync");
    assert!(matches!(
        ledger.commit_pending(
            &pending,
            "synthetic_float_session",
            "float-fixture",
            "float-chain",
            1
        ),
        Err(LedgerError::Uncertain(_))
    ));
    let original = fs::read(ledger.ledger_path()).unwrap();
    assert!(root.join("UNCERTAIN.json").exists());
    drop(ledger);
    let ledger = ProfileLedger::open(&root).unwrap();
    assert_eq!(ledger.materialize().unwrap().captures.len(), 1);
    assert_eq!(fs::read(ledger.ledger_path()).unwrap(), original);
    assert!(!root.join("UNCERTAIN.json").exists());
}

#[test]
fn append_preserves_historical_envelope_serialization() {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let payload = LedgerPayload::EvalReceipt {
        generation: "synthetic-serialization-compatibility".into(),
        rate_bucket: RateBucket::Normal,
        dev_wer: 0.7142857142857143,
        dev_words: 100,
        promoted: false,
        at_ms: 1,
    };
    let previous = "0".repeat(64);
    let mut original_hash_input = format!("1:{previous}:").into_bytes();
    original_hash_input.extend_from_slice(&serde_json::to_vec(&payload).unwrap());
    let expected = LedgerEntry {
        seq: 1,
        prev_sha256: previous,
        entry_sha256: sha256_hex(&original_hash_input),
        payload: payload.clone(),
    };
    let expected = format!("{}\n", serde_json::to_string(&expected).unwrap());
    let mut ledger = ProfileLedger::open(root).unwrap();
    ledger.append(payload).unwrap();
    assert_eq!(fs::read_to_string(ledger.ledger_path()).unwrap(), expected);
}

fn sample_pending(text: &str, attempt_id: u64, at_ms: u64) -> PendingSave {
    let p = PromptItem::new(PromptTier::CorePhonetic, "test", text, text, None);
    let pcm: Vec<i16> = (0..32_000)
        .map(|i| (((i + attempt_id as usize * 7) % 200) as i16) * 60)
        .collect();
    let rate = measure_rate(&p.spoken_text, &pcm);
    PendingSave {
        attempt_id,
        prompt: p,
        live_hyp: text.to_ascii_lowercase(),
        final_hyp: None,
        pcm_16k: pcm,
        word_sim: 1.0,
        char_sim: 1.0,
        rate,
        target_rate: RateBucket::Normal,
        high_value_error: false,
        acoustic_drift: false,
        note: "clean".into(),
        captured_at_ms: at_ms,
        commit_deadline_ms: at_ms + 1_000,
    }
}

#[test]
fn incoming_ledger_commits_wav_verifies_hash_chain_and_honors_undo_tombstones() {
    let tmp = tempfile::tempdir().unwrap();
    let mut ledger = ProfileLedger::open(tmp.path().canonicalize().unwrap()).unwrap();
    let pending = sample_pending("Fresh coffee steamed beside the keyboard.", 7, 1_000);

    let rec = ledger
        .commit_pending(&pending, "sess_1", "ben--mic", "abc123", 5_000)
        .unwrap();
    assert!(tmp.path().join(&rec.audio_relpath).is_file());

    // Reopen verifies hash chain cleanly after the exclusive writer handoff.
    drop(ledger);
    let mut reopened = ProfileLedger::open(tmp.path().canonicalize().unwrap()).unwrap();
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

#[test]
fn dual_ledger_handles_interleaved_commits_preserve_valid_hash_chain() {
    let tmp = tempfile::tempdir().unwrap();
    let mut live_ledger = ProfileLedger::open(tmp.path().canonicalize().unwrap()).unwrap();
    assert!(
        ProfileLedger::open(tmp.path().canonicalize().unwrap()).is_err(),
        "a second concurrent writer must be refused"
    );

    let p1 = sample_pending("First utterance from live learn cockpit.", 1, 1_000);
    let p2 = sample_pending("Second utterance from rapid read train.", 2, 2_000);
    let p3 = sample_pending("Third utterance back in live learn cockpit.", 3, 3_000);

    live_ledger
        .commit_pending(&p1, "live_1", "ben--mic", "rev1", 1_500)
        .unwrap();
    drop(live_ledger);
    let mut train_ledger = ProfileLedger::open(tmp.path().canonicalize().unwrap()).unwrap();
    train_ledger
        .commit_pending(&p2, "train_1", "ben--mic", "rev1", 2_500)
        .unwrap();
    drop(train_ledger);
    let mut live_ledger = ProfileLedger::open(tmp.path().canonicalize().unwrap()).unwrap();
    live_ledger
        .commit_pending(&p3, "live_1", "ben--mic", "rev1", 3_500)
        .unwrap();

    drop(live_ledger);
    let verified = ProfileLedger::open(tmp.path().canonicalize().unwrap()).unwrap();
    assert_eq!(verified.materialize().unwrap().captures.len(), 3);
}

#[test]
fn verified_resync_rejects_same_length_tampering_without_appending_more_bytes() {
    let tmp = tempfile::tempdir().unwrap();
    let mut ledger = ProfileLedger::open(tmp.path().canonicalize().unwrap()).unwrap();
    ledger.append_skip("safe_a", 1).unwrap();
    let original = fs::read_to_string(ledger.ledger_path()).unwrap();
    let tampered = original.replace("safe_a", "safe_b");
    assert_eq!(tampered.len(), original.len());
    fs::write(ledger.ledger_path(), &tampered).unwrap();
    assert!(ledger.sync_from_disk().is_err());
    assert!(ledger.append_skip("must_not_append", 2).is_err());
    assert_eq!(fs::read_to_string(ledger.ledger_path()).unwrap(), tampered);
}

#[test]
fn verified_resync_accepts_valid_extension_and_advances_next_sequence() {
    let tmp = tempfile::tempdir().unwrap();
    let mut ledger = ProfileLedger::open(tmp.path().canonicalize().unwrap()).unwrap();
    ledger.append_skip("first", 1).unwrap();
    let entries = read_verified_entries(ledger.ledger_path(), Some(ledger.profile_dir())).unwrap();
    let previous = entries.last().unwrap().entry_sha256.clone();
    let payload = LedgerPayload::Skip {
        prompt_id: "external_extension".into(),
        at_ms: 2,
    };
    let payload_bytes = serde_json::to_vec(&payload).unwrap();
    let mut hash_input = format!("2:{previous}:").into_bytes();
    hash_input.extend_from_slice(&payload_bytes);
    let extension = LedgerEntry {
        seq: 2,
        prev_sha256: previous,
        entry_sha256: sha256_hex(&hash_input),
        payload,
    };
    let mut file = OpenOptions::new()
        .append(true)
        .open(ledger.ledger_path())
        .unwrap();
    writeln!(file, "{}", serde_json::to_string(&extension).unwrap()).unwrap();
    file.sync_all().unwrap();
    drop(file);
    ledger.sync_from_disk().unwrap();
    ledger.append_skip("third", 3).unwrap();
    let entries = read_verified_entries(ledger.ledger_path(), Some(ledger.profile_dir())).unwrap();
    assert_eq!(entries.len(), 3);
    assert_eq!(entries.last().unwrap().seq, 3);
}
