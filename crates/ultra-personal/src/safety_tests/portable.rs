use super::*;

#[test]
fn portable_roundtrip_relocates_and_preserves_original_ledger_and_metadata() {
    let (_tmp, root) = temporary();
    let ledger = saved_ledger(&root);
    let before = fs::read(ledger.ledger_path()).unwrap();
    let out = root.join("portable");
    let summary = ledger
        .export_portable_snapshot("fixture_snapshot", &out)
        .unwrap();
    assert_eq!(summary.total_captures, 1);
    assert_eq!(fs::read(out.join("ledger.jsonl")).unwrap(), before);
    assert_eq!(fs::read(ledger.ledger_path()).unwrap(), before);
    let copied = root.join("relocated");
    import_portable_snapshot(&out, &copied).unwrap();
    assert_eq!(
        fs::read(copied.join("MANIFEST.json")).unwrap(),
        fs::read(out.join("MANIFEST.json")).unwrap()
    );
    assert_eq!(
        fs::read(copied.join("summary.json")).unwrap(),
        fs::read(out.join("summary.json")).unwrap()
    );
    assert_eq!(
        verify_portable_snapshot(&copied).unwrap().snapshot_dir,
        copied
    );
    assert!(import_portable_snapshot(&out, &copied).is_err());
    assert!(import_portable_snapshot(&out, &out.join("nested-copy")).is_err());
    assert!(!out.join("nested-copy").exists());
    assert!(ledger
        .export_portable_snapshot("../escape", &root.join("escape"))
        .is_err());
    assert!(ledger.export_snapshot("../escape").is_err());
    assert!(!root.join("escape").exists());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(out.join("meta.jsonl"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        assert_eq!(
            fs::metadata(&out).unwrap().permissions().mode() & 0o777,
            0o700
        );
    }
}

#[test]
fn portable_verification_refuses_tampering_undeclared_files_symlinks_and_interruption() {
    let (_tmp, root) = temporary();
    let ledger = saved_ledger(&root);
    let out = root.join("portable");
    ledger
        .export_portable_snapshot("fixture_snapshot", &out)
        .unwrap();
    fs::write(out.join("undeclared.txt"), b"extra").unwrap();
    assert!(verify_portable_snapshot(&out).is_err());
    fs::remove_file(out.join("undeclared.txt")).unwrap();
    let meta = fs::read(out.join("meta.jsonl")).unwrap();
    fs::write(out.join("meta.jsonl"), b"changed").unwrap();
    assert!(verify_portable_snapshot(&out).is_err());
    fs::write(out.join("meta.jsonl"), meta).unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("/etc/passwd", out.join("link")).unwrap();
        assert!(verify_portable_snapshot(&out).is_err());
        fs::remove_file(out.join("link")).unwrap();
    }
    fs::remove_file(out.join("MANIFEST.json")).unwrap();
    assert!(verify_portable_snapshot(&out).is_err());
}

#[test]
fn optional_permitted_fixture_export_for_pipeline_smoke() {
    let Ok(destination) = std::env::var("ISOSYLL_PERSONAL_FIXTURE_OUT") else {
        return;
    };
    let (_tmp, root) = temporary();
    let store = ProfileStore::new(&root);
    let profile = store
        .open_or_create_for_device(
            "permitted-synthetic-fixture",
            device(),
            storage::unix_ms().unwrap(),
        )
        .unwrap();
    let dir = store.profile_dir(&profile.profile_id).unwrap();
    let mut ledger = ProfileLedger::open(&dir).unwrap();
    for (index, split) in [DataSplit::Train, DataSplit::Dev, DataSplit::Seal]
        .into_iter()
        .enumerate()
    {
        let prompt = builtin_starter_prompts()
            .into_iter()
            .find(|p| p.split == split)
            .unwrap();
        let pcm = speech();
        let pending = PendingSave {
            attempt_id: index as u64 + 1,
            prompt: prompt.clone(),
            live_hyp: prompt.spoken_text.clone(),
            final_hyp: None,
            rate: measure_rate(&prompt.spoken_text, &pcm),
            pcm_16k: pcm,
            word_sim: 1.0,
            char_sim: 1.0,
            target_rate: RateBucket::Normal,
            high_value_error: false,
            acoustic_drift: false,
            note: "explicitly permitted synthetic smoke fixture".into(),
            captured_at_ms: 0,
            commit_deadline_ms: 0,
        };
        ledger
            .commit_pending(
                &pending,
                "sess_permitted_synthetic_fixture",
                &profile.profile_id,
                &profile.chain_revision_id,
                storage::unix_ms().unwrap(),
            )
            .unwrap();
    }
    let summary = ledger
        .export_portable_snapshot("permitted-synthetic-fixture", Path::new(&destination))
        .unwrap();
    assert_eq!(summary.total_captures, 3);
    assert_eq!(summary.counts_by_split[&DataSplit::Train], 1);
}

fn refresh_file_hash(root: &Path, name: &str) {
    let path = root.join("MANIFEST.json");
    let mut manifest: SnapshotManifest = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let bytes = fs::read(root.join(name)).unwrap();
    let row = manifest.files.iter_mut().find(|f| f.path == name).unwrap();
    row.bytes = bytes.len() as u64;
    row.sha256 = sha256_hex(&bytes);
    fs::write(path, serde_json::to_vec(&manifest).unwrap()).unwrap();
}

#[test]
fn portable_provenance_rejects_rehashed_metadata_duplicates_and_tsv_mismatch() {
    for mutation in ["text", "duplicate", "tsv"] {
        let (_tmp, root) = temporary();
        let ledger = saved_ledger(&root);
        let out = root.join("portable");
        ledger.export_portable_snapshot("fixture", &out).unwrap();
        if mutation == "tsv" {
            fs::write(out.join("train.tsv"), b"forged row\n").unwrap();
            refresh_file_hash(&out, "train.tsv");
        } else {
            let content = fs::read_to_string(out.join("meta.jsonl")).unwrap();
            let changed = if mutation == "duplicate" {
                format!("{content}{content}")
            } else {
                let mut row: serde_json::Value = serde_json::from_str(content.trim()).unwrap();
                row["text"] = serde_json::json!("a forged prompt label");
                format!("{}\n", serde_json::to_string(&row).unwrap())
            };
            fs::write(out.join("meta.jsonl"), changed).unwrap();
            refresh_file_hash(&out, "meta.jsonl");
        }
        assert!(verify_portable_snapshot(&out).is_err(), "{mutation}");
    }
}

#[test]
fn portable_manifest_refuses_traversal_and_duplicate_paths() {
    for mutation in ["escape", "duplicate"] {
        let (_tmp, root) = temporary();
        let ledger = saved_ledger(&root);
        let out = root.join("portable");
        ledger.export_portable_snapshot("fixture", &out).unwrap();
        let mut manifest: SnapshotManifest =
            serde_json::from_slice(&fs::read(out.join("MANIFEST.json")).unwrap()).unwrap();
        if mutation == "escape" {
            manifest.files[0].path = "../ledger.jsonl".into();
        } else {
            manifest.files.push(manifest.files[0].clone());
        }
        fs::write(
            out.join("MANIFEST.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        assert!(verify_portable_snapshot(&out).is_err());
    }
}

#[test]
fn strict_wav_format_is_verified_separately_from_pcm_and_file_hashes() {
    let (_tmp, root) = temporary();
    let ledger = saved_ledger(&root);
    let out = root.join("portable");
    ledger.export_portable_snapshot("fixture", &out).unwrap();
    let meta: serde_json::Value =
        serde_json::from_str(fs::read_to_string(out.join("meta.jsonl")).unwrap().trim()).unwrap();
    let audio = meta["audio_path"].as_str().unwrap();
    let mut bytes = fs::read(out.join(audio)).unwrap();
    bytes[28..32].copy_from_slice(&16000u32.to_le_bytes());
    fs::write(out.join(audio), bytes).unwrap();
    refresh_file_hash(&out, audio);
    assert!(verify_portable_snapshot(&out).is_err());
}
