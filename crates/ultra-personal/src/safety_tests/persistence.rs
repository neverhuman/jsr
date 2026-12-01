use super::*;

#[test]
fn failed_wav_write_and_sync_preserve_pending_for_retry() {
    for stage in ["wav_write", "wav_sync"] {
        let (_tmp, root) = temporary();
        let mut sess = session(&root);
        let context = arm(&mut sess);
        complete(&mut sess, &context, 100);
        storage::fail_next(stage);
        assert!(sess.flush_pending(5000).is_err());
        assert_eq!(sess.pending_saves().len(), 1);
        assert_eq!(sess.session_saved(), 0);
        assert_eq!(sess.flush_pending(5001).unwrap(), 1);
        assert!(sess.pending_saves().is_empty());
    }
}

#[test]
fn failed_append_blocks_retry_export_and_restart_with_orphan_audio() {
    let (_tmp, root) = temporary();
    let mut sess = session(&root);
    let id = sess.profile().profile_id.clone();
    let context = arm(&mut sess);
    complete(&mut sess, &context, 100);
    storage::fail_next("ledger_append");
    assert!(sess.flush_pending(5000).is_err());
    assert_eq!(sess.pending_saves().len(), 1);
    assert!(sess.flush_pending(5001).is_err());
    drop(sess);
    assert!(ProfileLedger::open(ProfileStore::new(root).profile_dir(&id).unwrap()).is_err());
}

#[test]
fn restart_reconciles_complete_but_unacknowledged_synced_record() {
    let (_tmp, root) = temporary();
    let mut sess = session(&root);
    let id = sess.profile().profile_id.clone();
    let context = arm(&mut sess);
    complete(&mut sess, &context, 100);
    storage::fail_next("ledger_sync");
    assert!(sess.flush_pending(5000).is_err());
    assert_eq!(sess.pending_saves().len(), 1);
    assert_eq!(sess.session_saved(), 0);
    drop(sess);
    let dir = ProfileStore::new(root).profile_dir(&id).unwrap();
    let ledger = ProfileLedger::open(&dir).unwrap();
    assert_eq!(ledger.materialize().unwrap().captures.len(), 1);
    assert!(!dir.join("UNCERTAIN.json").exists());
}

#[test]
fn profile_sync_failure_does_not_accept_the_take() {
    let (_tmp, root) = temporary();
    let mut sess = session(&root);
    let context = arm(&mut sess);
    storage::fail_next("profile_sync");
    assert!(sess
        .on_context_segment_complete(
            &context,
            100,
            40100,
            0,
            false,
            false,
            &context.prompts[0].spoken_text,
            speech(),
            100
        )
        .is_err());
    assert!(sess.pending_saves().is_empty());
    assert_eq!(sess.session_saved(), 0);
}

#[test]
fn profile_writer_lease_excludes_capture_export_and_import_mutation() {
    let (_tmp, root) = temporary();
    let sess = session(&root);
    let dir = ProfileStore::new(&root)
        .profile_dir(&sess.profile().profile_id)
        .unwrap();
    assert!(ProfileLedger::open(&dir).is_err());
    assert!(ProfileStore::new(&root)
        .save_profile(sess.profile())
        .is_err());
    drop(sess);
    assert!(ProfileLedger::open(&dir).is_ok());
}

#[test]
fn imported_prompts_are_loaded_and_corrupt_registry_is_not_skipped() {
    let (_tmp, root) = temporary();
    let sess = session(&root);
    let id = sess.profile().profile_id.clone();
    drop(sess);
    let dir = ProfileStore::new(&root).profile_dir(&id).unwrap();
    let p = PromptItem::new(
        PromptTier::PersonalDomain,
        "fixture",
        "A unique quasar quietly crossed the crimson horizon.",
        "A unique quasar quietly crossed the crimson horizon.",
        None,
    );
    storage::atomic_replace(
        &dir.join("personal_bank.jsonl"),
        format!(
            "{}\n{}\n",
            serde_json::to_string(&p).unwrap(),
            serde_json::to_string(&p).unwrap()
        )
        .as_bytes(),
    )
    .unwrap();
    let mut sess = session(&root);
    let mut saw = false;
    for i in 0..100 {
        if sess.top_prompt().is_some_and(|top| top.id == p.id) {
            saw = true;
            break;
        }
        sess.skip_top(i).unwrap();
    }
    assert!(saw);
    drop(sess);
    fs::write(dir.join("profile.json"), b"invalid").unwrap();
    assert!(ProfileStore::new(&root).list_profiles().is_err());
}

#[test]
fn ledger_recomputes_payload_hash_and_sequence_and_never_repairs_source() {
    for field in ["seq", "payload"] {
        let (_tmp, root) = temporary();
        let ledger = saved_ledger(&root);
        let path = ledger.ledger_path().to_path_buf();
        drop(ledger);
        let mut row: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        if field == "seq" {
            row["seq"] = serde_json::json!(9);
        } else {
            row["payload"]["spoken_text"] = serde_json::json!("changed");
        }
        let corrupt = format!("{}\n", serde_json::to_string(&row).unwrap());
        fs::write(&path, &corrupt).unwrap();
        assert!(ProfileLedger::open(path.parent().unwrap()).is_err());
        assert_eq!(fs::read_to_string(path).unwrap(), corrupt);
    }
}

#[test]
fn undo_receipt_before_deadline_cancels_and_after_deadline_withdraws_durable_take() {
    for (receipt, durable) in [(4099, false), (4100, true)] {
        let (_tmp, root) = temporary();
        let mut sess = session(&root);
        let id = sess.profile().profile_id.clone();
        let context = arm(&mut sess);
        complete(&mut sess, &context, 100);
        assert!(sess.undo_latest(receipt).unwrap());
        assert!(sess.pending_saves().is_empty());
        assert_eq!(sess.session_saved(), 0);
        drop(sess);
        let dir = ProfileStore::new(root).profile_dir(&id).unwrap();
        let ledger = ProfileLedger::open(&dir).unwrap();
        assert!(ledger.materialize().unwrap().captures.is_empty());
        assert_eq!(dir.join("ledger.jsonl").exists(), durable);
        if durable {
            assert_eq!(fs::read_dir(dir.join("audio/pcm16k")).unwrap().count(), 1);
        }
    }
}

#[test]
fn session_and_take_ids_are_unique_when_monotonic_time_repeats() {
    let (_tmp, root) = temporary();
    let mut ids = BTreeSet::new();
    let mut sessions = BTreeSet::new();
    for _ in 0..2 {
        let mut sess = session(&root);
        let context = arm(&mut sess);
        assert!(sessions.insert(context.session_id.clone()));
        complete(&mut sess, &context, 100);
        sess.flush_pending(5000).unwrap();
        ids.insert(sess.recent_saved()[0].utt_id.clone());
    }
    assert_eq!(ids.len(), 2);
}

#[test]
fn existing_snapshot_id_is_not_overwritten() {
    let (_tmp, root) = temporary();
    let ledger = saved_ledger(&root);
    let snapshot = ledger.export_snapshot("same").unwrap();
    let before = fs::read(snapshot.snapshot_dir.join("meta.jsonl")).unwrap();
    assert!(ledger.export_snapshot("same").is_err());
    assert_eq!(
        before,
        fs::read(snapshot.snapshot_dir.join("meta.jsonl")).unwrap()
    );
}
