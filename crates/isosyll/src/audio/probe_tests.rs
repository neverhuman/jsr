use super::*;

fn microphone(id: &str) -> AudioFormat {
    AudioFormat {
        label: "Same display name".into(),
        sample_rate: 48_000,
        channels: 2,
        sample_format: "f32".into(),
        is_microphone: true,
        device_id: Some(id.into()),
    }
}

#[test]
fn same_names_do_not_alias_distinct_uids() {
    let first = microphone("coreaudio:first");
    let second = microphone("coreaudio:second");
    assert_ne!(first.device_identity(), second.device_identity());
    assert!(verify_input(&first, &second)
        .unwrap_err()
        .to_string()
        .contains("restart"));
}

#[test]
fn probe_open_races_reject_every_capture_identity_change() {
    let expected = microphone("coreaudio:stable");
    assert!(verify_input(&expected, &expected).is_ok());
    let mut changes = Vec::new();
    let mut actual = expected.clone();
    actual.label.push('2');
    changes.push(actual);
    let mut actual = expected.clone();
    actual.sample_rate = 44_100;
    changes.push(actual);
    let mut actual = expected.clone();
    actual.channels = 1;
    changes.push(actual);
    let mut actual = expected.clone();
    actual.sample_format = "i16".into();
    changes.push(actual);
    let mut actual = expected.clone();
    actual.is_microphone = false;
    changes.push(actual);
    for actual in changes {
        assert!(verify_input(&expected, &actual).is_err());
    }
    let mut unstable = expected.clone();
    unstable.device_id = None;
    assert!(verify_input(&unstable, &unstable).is_err());
}

#[test]
fn train_identity_includes_native_chain_and_downmix() {
    let format = microphone("coreaudio:stable");
    let identity = format.device_identity();
    assert_eq!(identity.backend, "mic");
    assert_eq!(identity.sample_rate_hz, 48_000);
    assert_eq!(identity.channels, 2);
    assert_eq!(identity.channel_policy, "downmix");
    assert_eq!(identity.device_name, format.label);
    assert_eq!(identity.sample_format, format.sample_format);
    assert_eq!(identity.device_id, format.device_id);
}
