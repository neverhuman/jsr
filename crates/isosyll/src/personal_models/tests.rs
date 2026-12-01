use super::*;

#[test]
fn activation_parser_requires_profile_evaluation_and_refuses_duplicate_fields() {
    fn parse_cli(text: &str) -> Result<Option<super::super::PersonalCmd>, String> {
        super::super::parse_args(
            &text
                .split_whitespace()
                .map(str::to_owned)
                .collect::<Vec<_>>(),
        )
    }
    assert!(matches!(
        parse_cli("model-activate --profile fixture --evaluation /durable/eval").unwrap(),
        Some(super::super::PersonalCmd::Model(ModelCommand::Activate {
            rate: RateBucket::All,
            ..
        }))
    ));
    for invalid in [
        "model-activate --profile fixture",
        "model-activate --evaluation /durable/eval",
        "model-activate --profile a --profile b --evaluation /durable/eval",
        "model-deactivate --profile fixture --evaluation /durable/eval",
        "model-deactivate --profile fixture --rate unknown",
    ] {
        assert!(parse_cli(invalid).is_err());
    }
}

#[test]
fn forbidden_cloud_checkout_and_temporary_paths_are_refused_without_writes() {
    for path in [
        "s3://bucket/private",
        "gs://bucket/private",
        "/tmp/generation",
        "/private/var/folders/fixture",
        "/durable/.agent/generation",
        "/durable/target/generation",
    ] {
        assert!(paths::durable(Path::new(path)).is_err());
    }
    assert!(paths::durable(Path::new(env!("CARGO_MANIFEST_DIR"))).is_err());
}

#[test]
fn no_profile_selection_creates_no_directory_and_missing_uid_fails_closed() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("absent-root");
    let store = ProfileStore::new(&root);
    let mut device = DeviceIdentity {
        os: "fixture".into(),
        backend: "mic".into(),
        device_id: Some("stable".into()),
        device_name: "fixture".into(),
        sample_rate_hz: 48_000,
        channels: 1,
        sample_format: "f32".into(),
        channel_policy: "mono".into(),
    };
    assert!(select(&store, None, &device, RateBucket::Normal)
        .unwrap()
        .is_none());
    device.device_id = None;
    assert!(select(&store, None, &device, RateBucket::Normal).is_err());
    assert!(!root.exists());
}

#[test]
fn incomplete_evaluation_is_never_activation_evidence() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let device = DeviceIdentity {
        os: "fixture".into(),
        backend: "mic".into(),
        device_id: Some("stable".into()),
        device_name: "fixture".into(),
        sample_rate_hz: 48_000,
        channels: 1,
        sample_format: "f32".into(),
        channel_policy: "mono".into(),
    };
    let profile = ProfileRecord::new("fixture", device, 1);
    fs::write(root.join("STATUS.json"), br#"{"schema":"isosyll.personal-eval-status/v1","state":"failed","stage":"candidate-decoding","partition":"dev","decoder":"live","reference_basis":"intended_prompt_not_verified_verbatim"}"#).unwrap();
    assert!(evidence::admit(&root, &profile, &"a".repeat(64), RateBucket::All).is_err());
    assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
}
