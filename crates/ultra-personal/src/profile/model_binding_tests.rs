use super::*;

fn device() -> DeviceIdentity {
    DeviceIdentity {
        os: "fixture".into(),
        backend: "mic".into(),
        device_id: Some("stable-one".into()),
        device_name: "Synthetic microphone".into(),
        sample_rate_hz: 48_000,
        channels: 1,
        sample_format: "f32".into(),
        channel_policy: "mono".into(),
    }
}

fn fixture() -> (tempfile::TempDir, ProfileStore, ProfileRecord) {
    let tmp = tempfile::tempdir().unwrap();
    let store = ProfileStore::new(tmp.path().canonicalize().unwrap());
    let profile = store
        .open_or_create_for_device("speaker", device(), 1)
        .unwrap();
    (tmp, store, profile)
}

fn proof(profile: &ProfileRecord, root: &Path) -> ModelEvaluationProof {
    ModelEvaluationProof {
        profile_id: profile.profile_id.clone(),
        chain_revision_id: profile.chain_revision_id.clone(),
        model_manifest_sha256: "a".repeat(64),
        baseline_manifest_sha256: "b".repeat(64),
        snapshot_manifest_sha256: "c".repeat(64),
        protocol_sha256: "d".repeat(64),
        report_sha256: "e".repeat(64),
        executable_sha256: "f".repeat(64),
        evaluation_dir: root.join("evaluation"),
        snapshot_dir: root.join("snapshot"),
        baseline_dir: root.join("baseline"),
        baseline_wer: 0.25,
        candidate_wer: 0.20,
        limited_clusters: true,
        rates: [RateBucket::Normal, RateBucket::Fast, RateBucket::Turbo]
            .into_iter()
            .map(|rate| {
                (
                    rate,
                    ModelRateEvidence {
                        utterances: 2,
                        baseline_wer: 0.25,
                        candidate_wer: 0.20,
                    },
                )
            })
            .collect(),
    }
}

#[test]
fn binding_receipts_preserve_prior_generation_and_deactivation_never_deletes_models() {
    let (_tmp, store, profile) = fixture();
    let model = store.root().join("generation");
    fs::create_dir(&model).unwrap();
    fs::write(model.join("synthetic.weights"), b"retained fixture bytes").unwrap();
    let first = store
        .activate_model(
            &profile.profile_id,
            RateBucket::All,
            model.clone(),
            proof(&profile, store.root()),
        )
        .unwrap()
        .value;
    let current = store.load_profile(&profile.profile_id).unwrap();
    store
        .verify_model_binding(&current, RateBucket::All, &first)
        .unwrap();
    let receipts = store
        .profile_dir(&profile.profile_id)
        .unwrap()
        .join("model-activations");
    let first_receipt = fs::read(
        receipts.join(
            Path::new(&first.binding.as_ref().unwrap().receipt_file)
                .file_name()
                .unwrap(),
        ),
    )
    .unwrap();
    let mut second_proof = proof(&profile, store.root());
    second_proof.model_manifest_sha256 = "1".repeat(64);
    let second = store
        .activate_model(
            &profile.profile_id,
            RateBucket::All,
            model.clone(),
            second_proof,
        )
        .unwrap()
        .value;
    let next: Receipt = serde_json::from_slice(
        &fs::read(
            store
                .profile_dir(&profile.profile_id)
                .unwrap()
                .join(&second.binding.as_ref().unwrap().receipt_file),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(next.previous, Some(first.clone()));
    assert!(
        store
            .deactivate_model(&profile.profile_id, RateBucket::All)
            .unwrap()
            .value
    );
    assert!(
        !store
            .deactivate_model(&profile.profile_id, RateBucket::All)
            .unwrap()
            .value
    );
    assert!(store
        .load_profile(&profile.profile_id)
        .unwrap()
        .active_models
        .is_empty());
    assert_eq!(
        fs::read(model.join("synthetic.weights")).unwrap(),
        b"retained fixture bytes"
    );
    assert_eq!(fs::read_dir(&receipts).unwrap().count(), 3);
    assert_eq!(
        fs::read(
            store
                .profile_dir(&profile.profile_id)
                .unwrap()
                .join(&first.binding.as_ref().unwrap().receipt_file)
        )
        .unwrap(),
        first_receipt
    );
}

#[test]
fn failed_pointer_save_retains_old_profile_and_new_receipt() {
    let (_tmp, store, profile) = fixture();
    let path = store
        .profile_dir(&profile.profile_id)
        .unwrap()
        .join("profile.json");
    let before = fs::read(&path).unwrap();
    storage::fail_next("profile_sync");
    assert!(store
        .activate_model(
            &profile.profile_id,
            RateBucket::Normal,
            store.root().join("model"),
            proof(&profile, store.root())
        )
        .is_err());
    assert_eq!(fs::read(path).unwrap(), before);
    assert_eq!(
        fs::read_dir(
            store
                .profile_dir(&profile.profile_id)
                .unwrap()
                .join("model-activations")
        )
        .unwrap()
        .count(),
        1
    );
}

#[test]
fn active_writer_wrong_identity_worse_score_and_receipt_corruption_are_refused() {
    let (_tmp, store, profile) = fixture();
    let dir = store.profile_dir(&profile.profile_id).unwrap();
    let model = store.root().join("model");
    let lease = storage::WriterLease::acquire(&dir).unwrap();
    assert!(store
        .activate_model(
            &profile.profile_id,
            RateBucket::Normal,
            model.clone(),
            proof(&profile, store.root())
        )
        .is_err());
    drop(lease);
    for changed in ["profile", "chain", "score"] {
        let mut invalid = proof(&profile, store.root());
        match changed {
            "profile" => invalid.profile_id = "foreign".into(),
            "chain" => invalid.chain_revision_id = "foreign".into(),
            _ => invalid.candidate_wer = 0.5,
        }
        assert!(store
            .activate_model(
                &profile.profile_id,
                RateBucket::Normal,
                model.clone(),
                invalid
            )
            .is_err());
    }
    let slot = store
        .activate_model(
            &profile.profile_id,
            RateBucket::Normal,
            model,
            proof(&profile, store.root()),
        )
        .unwrap()
        .value;
    fs::write(
        dir.join(&slot.binding.as_ref().unwrap().receipt_file),
        b"corrupt receipt",
    )
    .unwrap();
    assert!(store
        .verify_model_binding(
            &store.load_profile(&profile.profile_id).unwrap(),
            RateBucket::Normal,
            &slot
        )
        .is_err());
}

#[test]
fn exact_lookup_rejects_ambiguity_and_profile_id_collision_preserves_original() {
    let (_tmp, store, profile) = fixture();
    let mut collision = ProfileRecord::new("different-speaker", device(), 2);
    collision.profile_id = profile.profile_id.clone();
    let before = fs::read(
        store
            .profile_dir(&profile.profile_id)
            .unwrap()
            .join("profile.json"),
    )
    .unwrap();
    assert!(store.save_profile(&collision).is_err());
    assert_eq!(
        fs::read(
            store
                .profile_dir(&profile.profile_id)
                .unwrap()
                .join("profile.json")
        )
        .unwrap(),
        before
    );
    let mut duplicate = profile.clone();
    duplicate.profile_id = "explicit-duplicate".into();
    store.save_profile(&duplicate).unwrap();
    assert!(store.find_matching_profile(&device(), None).is_err());
    assert!(store
        .open_or_create_for_device("speaker", device(), 3)
        .is_err());
}

#[test]
fn all_rate_requires_every_held_out_bucket_and_exact_rate_refuses_its_regression() {
    let (_tmp, store, profile) = fixture();
    let mut missing = proof(&profile, store.root());
    missing.rates.remove(&RateBucket::Turbo);
    assert!(missing
        .validate_rate(RateBucket::All)
        .unwrap_err()
        .to_string()
        .contains("turbo"));
    assert!(missing.validate_rate(RateBucket::Normal).is_ok());
    let mut worse = proof(&profile, store.root());
    worse
        .rates
        .get_mut(&RateBucket::Fast)
        .unwrap()
        .candidate_wer = 0.5;
    assert!(worse.validate_rate(RateBucket::All).is_err());
    assert!(worse.validate_rate(RateBucket::Fast).is_err());
    assert!(worse.validate_rate(RateBucket::Normal).is_ok());
}

#[test]
fn lookup_prefers_exact_then_all_and_ignores_unbound_legacy_slot() {
    let (_tmp, store, profile) = fixture();
    let all = store
        .activate_model(
            &profile.profile_id,
            RateBucket::All,
            store.root().join("all"),
            proof(&profile, store.root()),
        )
        .unwrap()
        .value;
    let normal = store
        .activate_model(
            &profile.profile_id,
            RateBucket::Normal,
            store.root().join("normal"),
            proof(&profile, store.root()),
        )
        .unwrap()
        .value;
    let mut current = store.load_profile(&profile.profile_id).unwrap();
    assert_eq!(
        current
            .bound_model_for_rate(RateBucket::Normal)
            .unwrap()
            .1
            .model_dir,
        normal.model_dir
    );
    assert_eq!(
        current
            .bound_model_for_rate(RateBucket::Fast)
            .unwrap()
            .1
            .model_dir,
        all.model_dir
    );
    current
        .active_models
        .get_mut(&RateBucket::Normal)
        .unwrap()
        .binding = None;
    assert_eq!(
        current.bound_model_for_rate(RateBucket::Normal).unwrap().0,
        RateBucket::All
    );
}

#[test]
fn post_rename_sync_failure_blocks_fallback_and_explicit_recovery_preserves_other_rates() {
    let (_tmp, store, profile) = fixture();
    let dir = store.profile_dir(&profile.profile_id).unwrap();
    let all = store
        .activate_model(
            &profile.profile_id,
            RateBucket::All,
            store.root().join("all"),
            proof(&profile, store.root()),
        )
        .unwrap()
        .value;
    storage::fail_next("model_pointer_parent_sync");
    let error = store
        .activate_model(
            &profile.profile_id,
            RateBucket::Normal,
            store.root().join("normal"),
            proof(&profile, store.root()),
        )
        .unwrap_err();
    assert!(error.to_string().contains("publication uncertain"));
    let current = store.load_profile(&profile.profile_id).unwrap();
    assert!(
        current.active_models.contains_key(&RateBucket::Normal),
        "failure occurs after rename, not before publication"
    );
    assert!(
        store
            .verify_model_binding(&current, RateBucket::All, &all)
            .is_err(),
        "pending Normal update must also fence All fallback"
    );
    let intent = fs::read(dir.join(publication::INTENT_FILE)).unwrap();
    assert!(store
        .deactivate_model(&profile.profile_id, RateBucket::Fast)
        .is_err());
    assert_eq!(
        fs::read(dir.join(publication::INTENT_FILE)).unwrap(),
        intent
    );
    assert!(store
        .activate_model(
            &profile.profile_id,
            RateBucket::All,
            store.root().join("replacement"),
            proof(&profile, store.root())
        )
        .is_err());
    storage::fail_next("model_pointer_parent_sync");
    assert!(store
        .deactivate_model(&profile.profile_id, RateBucket::Normal)
        .is_err());
    assert!(
        store
            .ensure_model_update_certain(&profile.profile_id)
            .is_err(),
        "failed recovery remains fenced"
    );
    let recovered = store
        .deactivate_model(&profile.profile_id, RateBucket::Normal)
        .unwrap();
    assert!(
        !recovered.value,
        "prior recovery already removed pointer before its fsync failed"
    );
    assert!(!recovered.cleanup_uncertain);
    let current = store.load_profile(&profile.profile_id).unwrap();
    assert!(!current.active_models.contains_key(&RateBucket::Normal));
    assert_eq!(current.active_models.get(&RateBucket::All), Some(&all));
    store
        .verify_model_binding(&current, RateBucket::All, &all)
        .unwrap();
    let retained = fs::read_dir(dir.join("model-activations"))
        .unwrap()
        .map(|file| {
            serde_json::from_slice::<Receipt>(&fs::read(file.unwrap().path()).unwrap()).unwrap()
        })
        .collect::<Vec<_>>();
    assert!(retained
        .iter()
        .any(|receipt| receipt.pending_update.is_some() && receipt.next.is_none()));
}

#[test]
fn acknowledged_pointer_with_cleanup_failure_is_reported_committed_and_remains_recoverable() {
    let (_tmp, store, profile) = fixture();
    storage::fail_next("model_intent_cleanup_sync");
    let committed = store
        .activate_model(
            &profile.profile_id,
            RateBucket::Normal,
            store.root().join("normal"),
            proof(&profile, store.root()),
        )
        .unwrap();
    assert!(
        committed.cleanup_uncertain,
        "cleanup failure must not falsely report an uncommitted activation"
    );
    let current = store.load_profile(&profile.profile_id).unwrap();
    assert_eq!(
        current.active_models.get(&RateBucket::Normal),
        Some(&committed.value)
    );
    assert!(store
        .ensure_model_update_certain(&profile.profile_id)
        .is_err());
    let recovered = store
        .deactivate_model(&profile.profile_id, RateBucket::Normal)
        .unwrap();
    assert!(recovered.value);
    assert!(!recovered.cleanup_uncertain);
    assert!(store
        .load_profile(&profile.profile_id)
        .unwrap()
        .active_models
        .is_empty());
    store
        .ensure_model_update_certain(&profile.profile_id)
        .unwrap();
}
