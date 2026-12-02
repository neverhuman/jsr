use super::*;
use crate::args::{parse, Command};
use crate::audio::AudioFormat;

fn arguments(extra: &str) -> crate::args::TuiArgs {
    let Command::Tui(args) =
        parse(format!("tui {extra}").split_whitespace().map(str::to_owned)).unwrap()
    else {
        panic!("tui")
    };
    *args
}
fn format(microphone: bool) -> AudioFormat {
    AudioFormat {
        label: "synthetic source".into(),
        sample_rate: 16_000,
        channels: 1,
        sample_format: "PCM16".into(),
        is_microphone: microphone,
        device_id: microphone.then(|| "coreaudio:synthetic".into()),
    }
}
fn app() -> App {
    App::new(
        "pending".into(),
        String::new(),
        "synthetic model".into(),
        "fixture".into(),
        super::super::scheduler::PowerMode::Auto,
        false,
    )
}

#[test]
fn explicit_file_learning_uses_content_identity_and_never_a_microphone_uid() {
    let tmp = tempfile::tempdir().unwrap();
    let first = tmp.path().join("first.pcm");
    let second = tmp.path().join("second.pcm");
    std::fs::write(&first, b"synthetic first bytes").unwrap();
    std::fs::write(&second, b"synthetic second bytes").unwrap();
    let mut args = arguments("--learn");
    args.file = Some(first.clone());
    let original = source_identity(&args, &format(false)).unwrap();
    assert_eq!(original, source_identity(&args, &format(false)).unwrap());
    args.file = Some(second);
    let different = source_identity(&args, &format(false)).unwrap();
    assert_ne!(original.device_id, different.device_id);
    assert_eq!(original.backend, "file");
    assert!(original.device_id.unwrap().starts_with("file:"));
    assert_ne!(
        different,
        source_identity(&arguments(""), &format(true)).unwrap()
    );
    let args = arguments("--no-learn");
    assert!(
        source_identity(&args, &format(false))
            .unwrap()
            .device_id
            .is_none(),
        "no explicit learning means no file hashing"
    );
}

#[test]
fn microphone_ready_enables_passive_learning_once_and_optout_creates_nothing() {
    for disabled in [false, true] {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().canonicalize().unwrap().join("personal");
        let mut args = arguments(if disabled { "--no-learn" } else { "" });
        args.personal_dir = Some(root.clone());
        let mut app = app();
        app.train_cfg.personal_dir = Some(root.clone());
        super::super::loop_tick::apply_source_ready(&mut app, &args, &format(true), 1);
        assert_eq!(app.live_learn.active, !disabled);
        if disabled {
            assert!(!root.exists());
        } else {
            app.live_learn.set_enabled(
                false,
                &app.train_cfg,
                app.train_device.as_ref(),
                &app.source,
                2,
            );
            super::super::loop_tick::apply_source_ready(&mut app, &args, &format(true), 3);
            assert!(
                !app.live_learn.active,
                "fresh source resume cannot override explicit L-off"
            );
            app.ensure_train_session(4);
            assert!(
                app.train.is_some(),
                "Live Learn must not retain a second writer lease"
            );
        }
    }
}

#[test]
fn explicit_profile_cannot_attach_foreign_microphone_audio() {
    let tmp = tempfile::tempdir().unwrap();
    let store = ultra_personal::ProfileStore::new(tmp.path().canonicalize().unwrap());
    let profile = store
        .open_or_create_for_device("speaker", format(true).device_identity(), 1)
        .unwrap();
    let mut app = app();
    app.train_cfg.personal_dir = Some(store.root().to_path_buf());
    app.train_cfg.profile = Some(profile.profile_id);
    let mut foreign = format(true).device_identity();
    foreign.device_id = Some("coreaudio:other".into());
    let result = app
        .live_learn
        .set_enabled(true, &app.train_cfg, Some(&foreign), "foreign", 2);
    assert!(result.contains("capture chain"));
    assert!(!app.live_learn.active);
    assert!(app.live_learn.profile_dir.is_none());
}
