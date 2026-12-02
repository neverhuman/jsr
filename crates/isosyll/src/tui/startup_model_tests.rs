use super::*;
use crate::args::{parse, Command};
use std::cell::Cell;

fn args(extra: &str) -> TuiArgs {
    let Command::Tui(args) =
        parse(format!("tui {extra}").split_whitespace().map(str::to_owned)).unwrap()
    else {
        panic!("tui arguments")
    };
    *args
}

fn microphone() -> AudioFormat {
    AudioFormat {
        label: "Synthetic microphone".into(),
        sample_rate: 48_000,
        channels: 1,
        sample_format: "f32".into(),
        is_microphone: true,
        device_id: Some("coreaudio:fixture".into()),
    }
}

#[test]
fn explicit_model_file_input_and_optout_never_probe_or_read_profiles() {
    for extra in [
        "--model /pinned",
        "input.wav",
        "--personal-model off",
        "--no-personal-model",
    ] {
        let args = args(extra);
        let choice = choose_with(
            &args,
            |_| panic!("must not probe"),
            |_| panic!("must not read profile"),
        )
        .unwrap();
        assert!(choice.expected_input.is_none());
        assert!(choice.selected.is_none());
        assert_eq!(choice.path, args.model);
    }
}

#[test]
fn fallback_is_not_an_explicit_pin_and_probe_identity_is_preserved() {
    let args = args("--baseline-model /baseline --device coreaudio:fixture --rate all");
    let format = microphone();
    let expected = format.clone();
    let choice = choose_with(
        &args,
        |id| {
            assert_eq!(id, Some("coreaudio:fixture"));
            Ok(Some(format))
        },
        |device| {
            assert_eq!(*device, expected.device_identity());
            Ok(Some(Selection {
                model_dir: "/adapted".into(),
                profile_id: "synthetic-profile".into(),
                manifest_sha256: "a".repeat(64),
                device: device.clone(),
            }))
        },
    )
    .unwrap();
    assert_eq!(choice.path, Some("/adapted".into()));
    assert_eq!(choice.expected_input, Some(expected));
}

#[test]
fn no_binding_uses_baseline_without_creating_personal_root() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("never-created");
    let mut args = args("--baseline-model /baseline");
    args.personal_dir = Some(root.clone());
    let format = microphone();
    let choice = choose_with(
        &args,
        |_| Ok(Some(format)),
        |device| models::select(&ProfileStore::new(&root), None, device, args.rate),
    )
    .unwrap();
    assert_eq!(choice.path, Some("/baseline".into()));
    assert!(choice.selected.is_none());
    assert!(choice.expected_input.is_some());
    assert!(!root.exists());
}

#[test]
fn failed_probe_ambiguous_binding_or_mismatched_chain_never_falls_back() {
    let args = args("--baseline-model /baseline");
    assert!(choose_with(
        &args,
        |_| Err("device disappeared".into()),
        |_| panic!("no selection")
    )
    .is_err());
    assert!(choose_with(
        &args,
        |_| Ok(Some(microphone())),
        |_| Err("ambiguous profile".into())
    )
    .err()
    .unwrap()
    .contains("ambiguous"));
    let choice = choose_with(
        &args,
        |_| Ok(Some(microphone())),
        |device| {
            let mut wrong = device.clone();
            wrong.device_id = Some("coreaudio:other".into());
            Ok(Some(Selection {
                model_dir: "/wrong".into(),
                profile_id: "other".into(),
                manifest_sha256: "a".repeat(64),
                device: wrong,
            }))
        },
    );
    assert!(choice.is_err());
}

#[test]
fn unsupported_probe_does_not_guess_profile() {
    let invoked = Cell::new(false);
    let choice = choose_with(
        &args("--baseline-model /baseline"),
        |_| Ok(None),
        |_| {
            invoked.set(true);
            Ok(None)
        },
    )
    .unwrap();
    assert!(!invoked.get());
    assert_eq!(choice.path, Some("/baseline".into()));
}

fn selected_bundle() -> (tempfile::TempDir, ModelDir, Choice) {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap().join("generation");
    std::fs::create_dir(&root).unwrap();
    let mut manifest = String::new();
    for relative in [
        "arch.json",
        "weights.int8.safetensors",
        "tokens.txt",
        "bpe.model",
        "mel_fbank.f32",
        "lm/live.ulm",
        "lm/final.ulm",
        "lm/t2.utfr",
        "final/arch.json",
        "final/weights.int8.safetensors",
        "final/content-fit.json",
        "final/content-lexicon.json",
    ] {
        let path = root.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let bytes = format!("synthetic {relative}");
        std::fs::write(path, &bytes).unwrap();
        manifest.push_str(&format!(
            "{}  {relative}\n",
            ultra_personal::sha256_hex(bytes.as_bytes())
        ));
    }
    std::fs::write(root.join("MANIFEST"), manifest).unwrap();
    let dir = ModelDir { root: root.clone() };
    let choice = Choice {
        path: Some(root.clone()),
        expected_input: Some(microphone()),
        selected: Some(Selection {
            model_dir: root,
            profile_id: "fixture".into(),
            manifest_sha256: crate::model::sha256_file(&dir.manifest()).unwrap(),
            device: microphone().device_identity(),
        }),
    };
    choice.verify(&dir).unwrap();
    (tmp, dir, choice)
}

#[test]
fn changed_generation_or_asset_during_loading_is_rejected() {
    let (_tmp, dir, choice) = selected_bundle();
    std::fs::write(dir.root.join("weights.int8.safetensors"), b"changed").unwrap();
    assert!(choice.verify(&dir).is_err());
    std::fs::write(dir.manifest(), b"changed manifest").unwrap();
    assert!(choice.verify(&dir).is_err());
}

#[test]
fn undeclared_file_added_after_selection_is_rejected_before_inference() {
    let (_tmp, dir, choice) = selected_bundle();
    std::fs::write(
        dir.root.join("unexpected-asset"),
        b"not in frozen inventory",
    )
    .unwrap();
    let error = choice.verify(&dir).unwrap_err();
    assert!(error.contains("inventory"));
}

#[cfg(unix)]
#[test]
fn declared_asset_replaced_with_same_hash_symlink_is_rejected_before_inference() {
    let (tmp, dir, choice) = selected_bundle();
    let declared = dir.root.join("weights.int8.safetensors");
    let owned = tmp.path().canonicalize().unwrap().join("same-owned-bytes");
    std::fs::write(&owned, std::fs::read(&declared).unwrap()).unwrap();
    assert_eq!(
        crate::model::sha256_file(&declared).unwrap(),
        crate::model::sha256_file(&owned).unwrap()
    );
    std::fs::remove_file(&declared).unwrap();
    std::os::unix::fs::symlink(&owned, &declared).unwrap();
    assert!(choice.verify(&dir).is_err());
}
