use super::*;
use ultra_personal::RateBucket;

#[test]
fn default_dataset_export_is_portable_persistent_and_never_overwrites_originals() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap().join("private-data");
    let store = ProfileStore::new(&root);
    let device = ultra_personal::DeviceIdentity {
        os: "fixture".into(),
        backend: "fixture".into(),
        device_id: Some("retention-fixture".into()),
        device_name: "fixture".into(),
        sample_rate_hz: 16000,
        channels: 1,
        sample_format: "i16".into(),
        channel_policy: "mono".into(),
    };
    let mut train = ultra_personal::TrainSession::open(
        store.clone(),
        "fixture",
        device,
        None,
        RateBucket::Normal,
        Some(4000),
        0,
    )
    .unwrap();
    train.mark_presented();
    train.mark_source_ready(100);
    let context = train.capture_context(100).unwrap();
    let text = context.prompts[0].spoken_text.clone();
    let pcm: Vec<_> = (0..19200)
        .map(|index| {
            ((index as f64 * std::f64::consts::TAU * 300.0 / 16000.0).sin() * 7000.0) as i16
        })
        .collect();
    train
        .on_context_segment_complete(&context, 100, 19300, 0, false, false, &text, pcm, 1000)
        .unwrap();
    train.flush_pending(6000).unwrap();
    let profile = train.profile().profile_id.clone();
    let dir = train.profile_directory().to_path_buf();
    let ledger_before = fs::read(dir.join("ledger.jsonl")).unwrap();
    let audio = fs::read_dir(dir.join("audio/pcm16k"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let audio_before = fs::read(&audio).unwrap();
    drop(train);
    let cmd = PersonalCmd::Snapshot {
        personal_dir: Some(root.clone()),
        profile: profile.clone(),
        snapshot_id: Some("retained-fixture".into()),
        portable_out: None,
        json: true,
    };
    run(&cmd).unwrap();
    let out = root
        .join("datasets")
        .join(&profile)
        .join("retained-fixture");
    assert_eq!(
        ultra_personal::verify_portable_snapshot(&out)
            .unwrap()
            .total_captures,
        1
    );
    let receipt = root
        .join("receipts")
        .join(&profile)
        .join("retained-fixture.json");
    let receipt_before = fs::read(&receipt).unwrap();
    let value: serde_json::Value = serde_json::from_slice(&receipt_before).unwrap();
    assert_eq!(value["recorded_clips"], 1);
    assert_eq!(value["pcm_samples"], 19200);
    assert_eq!(value["original_recordings_retained"], true);
    assert!(run(&cmd).is_err());
    assert_eq!(fs::read(&receipt).unwrap(), receipt_before);
    assert_eq!(fs::read(&audio).unwrap(), audio_before);
    assert_eq!(fs::read(dir.join("ledger.jsonl")).unwrap(), ledger_before);
    let _writer = ProfileLedger::open(&dir).unwrap();
    run(&PersonalCmd::Profiles {
        personal_dir: Some(root),
        json: true,
    })
    .unwrap();
    assert_eq!(fs::read(dir.join("ledger.jsonl")).unwrap(), ledger_before);
}
fn parse(s: &str) -> Result<Option<PersonalCmd>, String> {
    parse_args(&s.split_whitespace().map(str::to_owned).collect::<Vec<_>>())
}
#[test]
fn portable_commands_require_explicit_roots_and_fresh_destination() {
    assert!(matches!(
        parse("snapshot --profile p --id s --portable-out out").unwrap(),
        Some(PersonalCmd::Snapshot {
            portable_out: Some(_),
            ..
        })
    ));
    assert!(matches!(
        parse("snapshot-verify root").unwrap(),
        Some(PersonalCmd::SnapshotVerify { .. })
    ));
    assert!(matches!(
        parse("snapshot-import root --out fresh").unwrap(),
        Some(PersonalCmd::SnapshotImport { .. })
    ));
    for args in [
        "snapshot-verify",
        "snapshot-verify a b",
        "snapshot-verify a --out b",
        "snapshot-import root",
        "snapshot-import --out",
        "snapshot --profile p --portable-out",
    ] {
        assert!(parse(args).is_err(), "{args}");
    }
}

#[test]
fn personal_evaluation_requires_explicit_models_and_private_output() {
    assert!(matches!(
        parse("evaluate --snapshot data --baseline model --out fresh").unwrap(),
        Some(PersonalCmd::Evaluate {
            candidate: None,
            ..
        })
    ));
    assert!(matches!(
        parse("evaluate --snapshot data --baseline base --candidate tuned --out fresh").unwrap(),
        Some(PersonalCmd::Evaluate {
            candidate: Some(_),
            ..
        })
    ));
    for args in [
        "evaluate --snapshot data",
        "evaluate --baseline model --out fresh",
        "evaluate --snapshot data --baseline model --out fresh --split seal",
        "evaluate --snapshot data --baseline model --baseline other --out fresh",
    ] {
        assert!(parse(args).is_err(), "{args}");
    }
}

#[test]
fn bank_import_deduplicates_previous_imports_and_respects_capture_lease() {
    let tmp = tempfile::tempdir().unwrap();
    let store = ProfileStore::new(tmp.path().canonicalize().unwrap().join("personal"));
    let profile = store
        .open_or_create_for_device(
            "fixture",
            ultra_personal::DeviceIdentity {
                os: "fixture".into(),
                backend: "fixture".into(),
                device_id: Some("explicit-isolated-fixture".into()),
                device_name: "fixture".into(),
                sample_rate_hz: 16_000,
                channels: 1,
                sample_format: "i16".into(),
                channel_policy: "mono".into(),
            },
            1,
        )
        .unwrap();
    let text = tmp.path().join("explicit-fixture.txt");
    fs::write(
        &text,
        "Purple lanterns brighten every quiet evening beside our garden.",
    )
    .unwrap();
    let cmd = PersonalCmd::BankImport {
        personal_dir: Some(store.root().to_path_buf()),
        profile: profile.profile_id.clone(),
        paths: vec![text],
        max_sentences: 100,
        jsonl: false,
    };
    run(&cmd).unwrap();
    let dir = store.profile_dir(&profile.profile_id).unwrap();
    let bank = dir.join("personal_bank.jsonl");
    let first = fs::read(&bank).unwrap();
    assert!(!first.is_empty());
    run(&cmd).unwrap();
    assert_eq!(first, fs::read(&bank).unwrap());
    let ledger = ProfileLedger::open(&dir).unwrap();
    assert!(run(&cmd).is_err());
    assert_eq!(first, fs::read(&bank).unwrap());
    drop(ledger);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(bank).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
}

#[test]
fn bank_import_excludes_generated_and_short_capture_history_including_withdrawn() {
    use ultra_personal::{DataSplit, DeviceIdentity, PromptTier};

    for held_out in [DataSplit::Dev, DataSplit::Seal] {
        for withdrawn in [false, true] {
            let temporary = tempfile::tempdir().unwrap();
            let root = temporary.path().canonicalize().unwrap();
            let store = ProfileStore::new(root.join("personal"));
            let profile = store
                .open_or_create_for_device(
                    "history-import-fixture",
                    DeviceIdentity {
                        os: "fixture".into(),
                        backend: "fixture".into(),
                        device_id: Some("isolated-history-import-fixture".into()),
                        device_name: "History import fixture".into(),
                        sample_rate_hz: 16_000,
                        channels: 1,
                        sample_format: "i16".into(),
                        channel_policy: "mono".into(),
                    },
                    1,
                )
                .unwrap();
            let dir = store.profile_dir(&profile.profile_id).unwrap();
            let mut generator = ultra_personal::bank::ContinuousPrompts::new(0);
            let generated = generator.next_batch(1).pop().unwrap();
            assert_eq!(generated.split, DataSplit::Train);
            assert!(generated.id.starts_with("p_c1_"));
            let words = ultra_personal::normalise_words(&generated.spoken_text);
            assert!(words.len() >= 6);
            let overlap = format!("Kindly {}.", words[..6].join(" "));
            assert_ne!(
                ultra_personal::normalise_text(&overlap),
                ultra_personal::normalise_text(&generated.spoken_text)
            );
            let mut prompts = vec![generated];
            for text in [
                "Velvet lanterns shimmer softly.",
                "Crimson kites drift above meadows.",
            ] {
                let prompt = PromptItem::new(
                    PromptTier::CorePhonetic,
                    "synthetic-history",
                    text,
                    text,
                    Some("continuous-reading-v1:transfer-request"),
                );
                assert_eq!(prompt.split, DataSplit::Train);
                assert!((4..=5).contains(&prompt.word_count()));
                prompts.push(prompt);
            }
            let captures = capture_import_history(&dir, &profile, &prompts, withdrawn);
            let ledger_before = fs::read(dir.join("ledger.jsonl")).unwrap();
            let audio_before: Vec<_> = captures
                .iter()
                .map(|capture| fs::read(dir.join(&capture.audio_relpath)).unwrap())
                .collect();

            // A new source filename must not reclassify previously captured text
            // into a held-out family, even after capture Undo withdrew its clips.
            let filename = (0..256)
                .map(|index| format!("heldout-history-{index}.txt"))
                .find(|name| {
                    PromptItem::new(
                        PromptTier::PersonalDomain,
                        name.as_str(),
                        "Synthetic family selection.",
                        "Synthetic family selection.",
                        Some(name),
                    )
                    .split
                        == held_out
                })
                .unwrap();
            let text_path = root.join(filename);
            let control = "Amber fireflies circle above the hidden orchard.";
            let mut input: Vec<_> = prompts
                .iter()
                .map(|prompt| prompt.spoken_text.clone())
                .collect();
            input.extend([overlap, control.to_owned()]);
            fs::write(&text_path, input.join("\n")).unwrap();
            run(&PersonalCmd::BankImport {
                personal_dir: Some(store.root().to_path_buf()),
                profile: profile.profile_id.clone(),
                paths: vec![text_path],
                max_sentences: 100,
                jsonl: false,
            })
            .unwrap();
            let bank = fs::read_to_string(dir.join("personal_bank.jsonl")).unwrap();
            let imported: Vec<PromptItem> = bank
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            assert_eq!(
                imported.len(),
                1,
                "split={held_out:?}, withdrawn={withdrawn}"
            );
            assert_eq!(imported[0].split, held_out);
            assert_eq!(imported[0].spoken_text, control);
            assert_eq!(fs::read(dir.join("ledger.jsonl")).unwrap(), ledger_before);
            for (capture, before) in captures.iter().zip(audio_before) {
                assert_eq!(fs::read(dir.join(&capture.audio_relpath)).unwrap(), before);
            }
        }
    }
}

fn capture_import_history(
    dir: &std::path::Path,
    profile: &ultra_personal::ProfileRecord,
    prompts: &[PromptItem],
    withdrawn: bool,
) -> Vec<ultra_personal::CaptureRecord> {
    use ultra_personal::{measure_rate, PendingSave};

    let mut ledger = ProfileLedger::open(dir).unwrap();
    let mut captures = Vec::new();
    for (index, prompt) in prompts.iter().enumerate() {
        let pcm: Vec<i16> = (0..3200)
            .map(|sample| ((sample % 100) as i16 - 50) * 100)
            .collect();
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
            note: "synthetic import admission regression".into(),
            captured_at_ms: 1_000,
            commit_deadline_ms: 5_000,
        };
        let capture = ledger
            .commit_pending(
                &pending,
                "sess_import_history_fixture",
                &profile.profile_id,
                &profile.chain_revision_id,
                5_000,
            )
            .unwrap();
        if withdrawn {
            ledger
                .append_undo(&capture.utt_id, &capture.prompt_id, "user_undo", 6_000)
                .unwrap();
        }
        captures.push(capture);
    }
    assert_eq!(ledger.capture_history().unwrap().len(), prompts.len());
    assert_eq!(
        ledger.materialize().unwrap().captures.len(),
        if withdrawn { 0 } else { prompts.len() }
    );
    captures
}

#[test]
fn personal_live_status_and_live_reconcile_parse_dry_run_and_commit() {
    use ultra_personal::{LiveInboxStore, LiveTeacherScore};

    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap().join("private-data");
    let store = ProfileStore::new(&root);
    let device = ultra_personal::DeviceIdentity {
        os: "fixture".into(),
        backend: "fixture".into(),
        device_id: Some("live-reconcile-fixture".into()),
        device_name: "Fixture Mic".into(),
        sample_rate_hz: 16_000,
        channels: 1,
        sample_format: "i16".into(),
        channel_policy: "mono".into(),
    };
    let profile = store
        .open_or_create_for_device("fixture", device, 1_000)
        .unwrap();
    let dir = store.profile_dir(&profile.profile_id).unwrap();

    // Parse CLI flags for both new subcommands.
    let parsed_status = parse_args(&[
        "live-status".into(),
        "--profile".into(),
        profile.profile_id.clone(),
        "--personal-dir".into(),
        root.display().to_string(),
        "--json".into(),
    ])
    .unwrap()
    .unwrap();
    assert!(matches!(
        parsed_status,
        PersonalCmd::LiveStatus { json: true, .. }
    ));

    let parsed_reconcile = parse_args(&[
        "live-reconcile".into(),
        "--profile".into(),
        profile.profile_id.clone(),
        "--personal-dir".into(),
        root.display().to_string(),
        "--teacher-min-mean".into(),
        "0.88".into(),
        "--teacher-min-token".into(),
        "0.50".into(),
        "--required-teachers".into(),
        "1".into(),
        "--dry-run".into(),
        "--json".into(),
    ])
    .unwrap()
    .unwrap();
    assert!(matches!(
        parsed_reconcile,
        PersonalCmd::LiveReconcile {
            dry_run: true,
            json: true,
            required_teachers: Some(1),
            ..
        }
    ));

    // Seed two scored live clips: one high-conf teacher (95/90), one borderline (80/42).
    let pcm: Vec<i16> = (0..32_000)
        .map(|i| (((i % 80) as f32 / 80.0 - 0.5) * 9_000.0) as i16)
        .collect();
    let mut inbox = LiveInboxStore::open(&dir).unwrap();
    let c_hi = inbox
        .capture_clip(
            "sess_cli",
            1,
            0,
            pcm.len() as u64,
            "I AM TEACHING A CLASS TO DAY",
            0.80,
            0.50,
            &pcm,
            2_000,
        )
        .unwrap()
        .unwrap();
    let c_lo = inbox
        .capture_clip(
            "sess_cli",
            2,
            40_000,
            40_000 + pcm.len() as u64,
            "MAYBE MUMBLE WORD HERE",
            0.60,
            0.35,
            &pcm,
            2_500,
        )
        .unwrap()
        .unwrap();
    LiveInboxStore::append_teacher_score(
        &dir,
        &LiveTeacherScore::from_inference(
            &c_hi,
            "thewhisper-large-v3-turbo",
            "rev1",
            "int8",
            "I am teaching a class today.",
            0.95,
            0.90,
            Some(0.01),
            1.0,
            200,
            3_000,
        ),
    )
    .unwrap();
    LiveInboxStore::append_teacher_score(
        &dir,
        &LiveTeacherScore::from_inference(
            &c_lo,
            "thewhisper-large-v3-turbo",
            "rev1",
            "int8",
            "Maybe mumbled words here.",
            0.80,
            0.42,
            Some(0.04),
            1.0,
            210,
            3_100,
        ),
    )
    .unwrap();
    drop(inbox);

    // 1) Read-only status succeeds and does not write ledger.
    run(&parsed_status).unwrap();
    assert!(ProfileLedger::open(&dir)
        .unwrap()
        .materialize()
        .unwrap()
        .captures
        .is_empty());

    // 2) Dry-run reconcile succeeds and writes nothing to ledger.
    run(&parsed_reconcile).unwrap();
    assert!(ProfileLedger::open(&dir)
        .unwrap()
        .materialize()
        .unwrap()
        .captures
        .is_empty());

    // 3) Real reconcile admits the 95/90 clip into ledger.jsonl and leaves 80/42 flagged.
    run(&PersonalCmd::LiveReconcile {
        personal_dir: Some(root),
        profile: profile.profile_id,
        teacher_min_mean: None,
        teacher_min_token: None,
        required_teachers: None,
        dry_run: false,
        json: true,
    })
    .unwrap();
    let mat = ProfileLedger::open(&dir).unwrap().materialize().unwrap();
    assert_eq!(mat.captures.len(), 1);
    assert_eq!(mat.captures[0].spoken_text, "I am teaching a class today.");
    assert!(mat.captures[0].high_value_error);
}
