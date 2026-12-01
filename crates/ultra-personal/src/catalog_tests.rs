use super::*;
use crate::{
    measure_rate, DeviceIdentity, PendingSave, ProfileLedger, ProfileStore, PromptItem, PromptTier,
    RateBucket,
};

fn setup() -> (tempfile::TempDir, PathBuf, ProfileLedger) {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let store = ProfileStore::new(&root);
    let profile = store
        .open_or_create_for_device(
            "catalog-fixture",
            DeviceIdentity {
                os: "fixture".into(),
                backend: "fixture".into(),
                device_id: Some("catalog-owned-fixture".into()),
                device_name: "Catalog fixture".into(),
                sample_rate_hz: 16000,
                channels: 1,
                sample_format: "i16".into(),
                channel_policy: "mono".into(),
            },
            1,
        )
        .unwrap();
    let dir = store.profile_dir(&profile.profile_id).unwrap();
    let mut ledger = ProfileLedger::open(&dir).unwrap();
    for (index, split) in [DataSplit::Train, DataSplit::Dev, DataSplit::Seal]
        .into_iter()
        .enumerate()
    {
        let prompt = (0..256)
            .map(|family| {
                PromptItem::new(
                    PromptTier::CorePhonetic,
                    "catalog-fixture",
                    "Synthetic evidence stays private.",
                    "Synthetic evidence stays private.",
                    Some(&format!("catalog-{index}-{family}")),
                )
            })
            .find(|prompt| prompt.split == split)
            .unwrap();
        let pcm: Vec<i16> = (0..16001)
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
            note: "synthetic fixture".into(),
            captured_at_ms: 1000,
            commit_deadline_ms: 5000,
        };
        ledger
            .commit_pending(
                &pending,
                "sess_catalog_fixture",
                &profile.profile_id,
                &profile.chain_revision_id,
                5000,
            )
            .unwrap();
    }
    (temporary, dir, ledger)
}

#[test]
fn catalog_reads_under_writer_lease_and_pcm_never_falls_back_to_held_out() {
    let (_temporary, dir, ledger) = setup();
    let before = fs::read(dir.join("ledger.jsonl")).unwrap();
    let catalog = read_profile_catalog(&dir).unwrap();
    assert_eq!(catalog.clips.len(), 3);
    assert!(catalog
        .clips
        .iter()
        .all(|clip| clip.capture_entry_sha256.len() == 64));
    for clip in &catalog.clips {
        let result = load_verified_pcm(&dir, clip);
        if clip.capture.split == DataSplit::Train {
            let pcm = result.unwrap();
            assert_eq!(pcm.len(), 16001);
            assert_eq!(pcm[0], -5000);
        } else {
            assert!(result.is_err());
        }
    }
    assert_eq!(fs::read(dir.join("ledger.jsonl")).unwrap(), before);
    assert_eq!(ledger.materialize().unwrap().captures.len(), 3);
}

#[test]
fn withdrawn_and_changed_capture_identities_cannot_produce_playback_pcm() {
    let (_temporary, dir, mut ledger) = setup();
    let catalog = read_profile_catalog(&dir).unwrap();
    let clip = catalog
        .clips
        .iter()
        .find(|clip| clip.capture.split == DataSplit::Train)
        .unwrap();
    let mut mismatched = clip.clone();
    mismatched.capture_entry_sha256 = "0".repeat(64);
    assert!(load_verified_pcm(&dir, &mismatched).is_err());
    mismatched = clip.clone();
    mismatched.capture.audio_sha256 = "0".repeat(64);
    assert!(load_verified_pcm(&dir, &mismatched).is_err());
    ledger
        .append_undo(
            &clip.capture.utt_id,
            &clip.capture.prompt_id,
            "user_undo",
            6000,
        )
        .unwrap();
    assert!(load_verified_pcm(&dir, clip).is_err());
    assert!(read_profile_catalog(&dir)
        .unwrap()
        .clips
        .iter()
        .any(|clip| clip.withdrawn));
    assert!(dir.join(&clip.capture.audio_relpath).is_file());
}

#[test]
fn missing_corrupt_or_uncertain_catalogs_fail_without_mutating_or_repairing() {
    let temporary = tempfile::tempdir().unwrap();
    let missing = temporary.path().join("absent");
    assert!(read_profile_catalog(&missing).is_err());
    assert!(!missing.exists());
    for failure in 0..3 {
        let (_temporary, dir, _ledger) = setup();
        let clip = read_profile_catalog(&dir).unwrap().clips[0].clone();
        let path = dir.join(&clip.capture.audio_relpath);
        match failure {
            0 => fs::write(&path, b"corrupt owned fixture").unwrap(),
            1 => fs::remove_file(&path).unwrap(),
            _ => fs::write(dir.join("UNCERTAIN.json"), b"retained unresolved marker").unwrap(),
        }
        let ledger_before = fs::read(dir.join("ledger.jsonl")).unwrap();
        assert!(read_profile_catalog(&dir).is_err());
        assert!(load_verified_pcm(&dir, &clip).is_err());
        assert_eq!(fs::read(dir.join("ledger.jsonl")).unwrap(), ledger_before);
        if failure == 2 {
            assert_eq!(
                fs::read(dir.join("UNCERTAIN.json")).unwrap(),
                b"retained unresolved marker"
            );
        }
    }
}
