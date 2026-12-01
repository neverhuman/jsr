use super::*;
use crate::{
    measure_rate, DeviceIdentity, PendingSave, ProfileLedger, ProfileStore, PromptItem, PromptTier,
};
use std::path::PathBuf;

struct Fixture {
    _temporary: tempfile::TempDir,
    dir: PathBuf,
    ledger: ProfileLedger,
    captures: Vec<crate::CaptureRecord>,
}

fn fixture() -> Fixture {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let store = ProfileStore::new(root.join("personal"));
    let profile = store
        .open_or_create_for_device(
            "inventory-fixture",
            DeviceIdentity {
                os: "fixture".into(),
                backend: "fixture".into(),
                device_id: Some("isolated-inventory-microphone".into()),
                device_name: "Inventory fixture".into(),
                sample_rate_hz: 16_000,
                channels: 1,
                sample_format: "i16".into(),
                channel_policy: "mono".into(),
            },
            1,
        )
        .unwrap();
    let dir = store.profile_dir(&profile.profile_id).unwrap();
    let mut ledger = ProfileLedger::open(&dir).unwrap();
    let mut captures = Vec::new();
    for (index, (samples, split)) in [(16_001, DataSplit::Train), (8_003, DataSplit::Dev)]
        .into_iter()
        .enumerate()
    {
        let prompt = (0..256)
            .map(|family| {
                PromptItem::new(
                    PromptTier::CorePhonetic,
                    "synthetic-inventory",
                    "Synthetic recordings remain safely on disk.",
                    "Synthetic recordings remain safely on disk.",
                    Some(&format!("inventory-{index}-{family}")),
                )
            })
            .find(|prompt| prompt.split == split)
            .unwrap();
        let pcm: Vec<i16> = (0..samples)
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
            acoustic_drift: index == 1,
            note: "synthetic preservation fixture".into(),
            captured_at_ms: 1_000,
            commit_deadline_ms: 5_000,
        };
        captures.push(
            ledger
                .commit_pending(
                    &pending,
                    "sess_inventory_fixture",
                    &profile.profile_id,
                    &profile.chain_revision_id,
                    5_000,
                )
                .unwrap(),
        );
    }
    Fixture {
        _temporary: temporary,
        dir,
        ledger,
        captures,
    }
}

fn file_inventory(root: &Path) -> BTreeMap<PathBuf, (Vec<u8>, bool)> {
    fn visit(root: &Path, path: &Path, out: &mut BTreeMap<PathBuf, (Vec<u8>, bool)>) {
        for entry in fs::read_dir(path).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            if entry.file_type().unwrap().is_dir() {
                visit(root, &path, out);
            } else {
                out.insert(
                    path.strip_prefix(root).unwrap().to_path_buf(),
                    (
                        fs::read(&path).unwrap(),
                        fs::metadata(path).unwrap().permissions().readonly(),
                    ),
                );
            }
        }
    }
    let mut out = BTreeMap::new();
    visit(root, root, &mut out);
    out
}

#[test]
fn inventory_reads_while_writer_is_held_and_reports_exact_pcm_not_stored_duration() {
    let fixture = fixture();
    let before = file_inventory(&fixture.dir);
    let inventory = inspect_profile(&fixture.dir).unwrap();
    assert_eq!(inventory.recorded_clips, 2);
    assert_eq!(inventory.active_captures, 2);
    assert_eq!(inventory.withdrawn_captures, 0);
    assert_eq!(inventory.wav_files, 2);
    assert_eq!(inventory.unreferenced_wavs, 0);
    assert_eq!(inventory.pcm_samples, 24_004);
    assert_eq!(inventory.audio_seconds, 24_004.0 / 16_000.0);
    assert_eq!(inventory.recording_file_bytes, 2 * 44 + 24_004 * 2);
    assert_eq!(inventory.counts_by_split[&DataSplit::Train], 1);
    assert_eq!(
        inventory.counts_by_split[&DataSplit::Dev],
        1,
        "active inventory includes acoustic drift"
    );
    assert_eq!(inventory.counts_by_rate.values().sum::<usize>(), 2);
    assert_eq!(
        inventory.total_voiced_sec,
        fixture
            .captures
            .iter()
            .map(|capture| f64::from(capture.rate.voiced_sec))
            .sum::<f64>()
    );
    assert_eq!(
        inventory.ledger_sha256,
        sha256_hex(&fs::read(fixture.dir.join("ledger.jsonl")).unwrap())
    );
    assert_eq!(inventory.ledger_head.len(), 64);
    assert_eq!(before, file_inventory(&fixture.dir));
    assert!(
        ProfileLedger::open(&fixture.dir).is_err(),
        "reader did not release writer's lease"
    );
}

#[test]
fn undo_reopen_and_snapshot_copies_preserve_recording_totals_and_original_bytes() {
    let mut fixture = fixture();
    let first = inspect_profile(&fixture.dir).unwrap();
    let capture = &fixture.captures[0];
    let audio_before = fs::read(fixture.dir.join(&capture.audio_relpath)).unwrap();
    fixture
        .ledger
        .append_undo(&capture.utt_id, &capture.prompt_id, "user_undo", 6_000)
        .unwrap();
    let before_export = file_inventory(&fixture.dir);
    let after_undo = inspect_profile(&fixture.dir).unwrap();
    assert_eq!(after_undo.recorded_clips, 2);
    assert_eq!(after_undo.active_captures, 1);
    assert_eq!(after_undo.withdrawn_captures, 1);
    assert_eq!(after_undo.audio_seconds, first.audio_seconds);
    assert_eq!(after_undo.recording_file_bytes, first.recording_file_bytes);
    assert_eq!(after_undo.counts_by_split.get(&DataSplit::Train), None);
    assert_eq!(after_undo.counts_by_split[&DataSplit::Dev], 1);
    let portable = fixture.dir.join("snapshots/portable-fixture");
    fixture
        .ledger
        .export_portable_snapshot("portable-fixture", &portable)
        .unwrap();
    fixture.ledger.export_snapshot("local-fixture").unwrap();
    for (relative, bytes) in before_export {
        assert_eq!(
            file_inventory(&fixture.dir)[&relative],
            bytes,
            "original file changed"
        );
    }
    assert_eq!(inspect_profile(&fixture.dir).unwrap().recorded_clips, 2);
    assert_eq!(
        inspect_profile(&fixture.dir).unwrap().recording_file_bytes,
        first.recording_file_bytes
    );
    let dir = fixture.dir.clone();
    drop(fixture.ledger);
    let reopened = ProfileLedger::open(&dir).unwrap();
    let after_restart = inspect_profile(&dir).unwrap();
    assert_eq!(after_restart.recorded_clips, 2);
    assert_eq!(after_restart.withdrawn_captures, 1);
    assert_eq!(
        fs::read(dir.join(&capture.audio_relpath)).unwrap(),
        audio_before
    );
    assert_eq!(reopened.materialize().unwrap().captures.len(), 1);
}

#[test]
fn unreferenced_wavs_add_file_bytes_without_becoming_recorded_clips() {
    let fixture = fixture();
    let baseline = inspect_profile(&fixture.dir).unwrap();
    let copy = fs::read(fixture.dir.join(&fixture.captures[0].audio_relpath)).unwrap();
    fs::write(fixture.dir.join("audio/pcm16k/orphan.wav"), &copy).unwrap();
    fs::write(
        fixture.dir.join("audio/pcm16k/.tmp_owned_fixture"),
        b"temporary",
    )
    .unwrap();
    let before = file_inventory(&fixture.dir);
    let inventory = inspect_profile(&fixture.dir).unwrap();
    assert_eq!(inventory.recorded_clips, 2);
    assert_eq!(inventory.pcm_samples, baseline.pcm_samples);
    assert_eq!(inventory.wav_files, 3);
    assert_eq!(inventory.unreferenced_wavs, 1);
    assert_eq!(
        inventory.recording_file_bytes,
        baseline.recording_file_bytes + copy.len() as u64
    );
    assert_eq!(before, file_inventory(&fixture.dir));
}

#[test]
fn missing_root_or_required_files_are_unavailable_without_creating_zero_totals() {
    let temporary = tempfile::tempdir().unwrap();
    let missing = temporary.path().join("missing-profile");
    assert!(inspect_profile(&missing).is_err());
    assert!(!missing.exists());
    let fixture = fixture();
    fs::remove_file(fixture.dir.join("ledger.jsonl")).unwrap();
    let before = file_inventory(&fixture.dir);
    assert!(inspect_profile(&fixture.dir).is_err());
    assert_eq!(before, file_inventory(&fixture.dir));
}

#[test]
fn corrupt_missing_and_uncertain_profiles_fail_without_repairs_or_cleanup() {
    for failure in 0..4 {
        let fixture = fixture();
        match failure {
            0 => fs::write(
                fixture.dir.join(&fixture.captures[0].audio_relpath),
                b"broken WAV",
            )
            .unwrap(),
            1 => fs::remove_file(fixture.dir.join(&fixture.captures[0].audio_relpath)).unwrap(),
            2 => fs::write(fixture.dir.join("ledger.jsonl"), b"malformed ledger\n").unwrap(),
            _ => fs::write(fixture.dir.join("UNCERTAIN.json"), b"unresolved marker").unwrap(),
        }
        let before = file_inventory(&fixture.dir);
        let result = inspect_profile(&fixture.dir);
        assert!(result.is_err());
        if failure == 3 {
            assert!(matches!(result, Err(LedgerError::Uncertain(_))));
        }
        assert_eq!(before, file_inventory(&fixture.dir));
    }
}

#[test]
fn concurrent_durable_append_returns_uncertain_instead_of_mixed_totals() {
    let mut fixture = fixture();
    let dir = fixture.dir.clone();
    let result = inspect_after_read(&dir, || {
        fixture
            .ledger
            .append_skip("synthetic-concurrent-skip", 7_000)
            .unwrap()
    });
    assert!(matches!(result, Err(LedgerError::Uncertain(_))));
    assert_eq!(inspect_profile(&dir).unwrap().recorded_clips, 2);
}

#[cfg(unix)]
#[test]
fn symlink_recordings_are_refused_without_following_or_removing_them() {
    use std::os::unix::fs::symlink;
    let fixture = fixture();
    let path = fixture.dir.join("audio/pcm16k/linked.wav");
    symlink(fixture.dir.join(&fixture.captures[0].audio_relpath), &path).unwrap();
    assert!(inspect_profile(&fixture.dir).is_err());
    assert!(fs::symlink_metadata(path).unwrap().file_type().is_symlink());
    assert_eq!(fixture.ledger.capture_history().unwrap().len(), 2);
}
