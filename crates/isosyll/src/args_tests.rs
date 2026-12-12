//! Unit tests for `args.rs`.

use super::*;

fn p(s: &str) -> Result<Command, String> {
    parse(s.split_whitespace().map(String::from))
}

#[test]
fn tui_personal_model_policy_and_baseline_are_explicit() {
    let Ok(Command::Tui(defaults)) = p("tui") else {
        panic!("tui")
    };
    assert_eq!(defaults.personal_model, AutoOff::Auto);
    assert!(defaults.baseline_model.is_none());
    let Ok(Command::Tui(args)) =
        p("tui --baseline-model /baseline --model /pinned --personal-model=off")
    else {
        panic!("tui flags")
    };
    assert_eq!(args.model, Some("/pinned".into()));
    assert_eq!(args.baseline_model, Some("/baseline".into()));
    assert_eq!(args.personal_model, AutoOff::Off);
    let Ok(Command::Tui(args)) = p("tui --no-personal-model") else {
        panic!("alias")
    };
    assert_eq!(args.personal_model, AutoOff::Off);
    assert!(p("tui --personal-model maybe").is_err());
    assert!(p("tui --personal-model").is_err());
    assert!(p("tui --no-personal-model=true").is_err());
}

#[test]
fn transcribe_defaults() {
    let Ok(Command::Transcribe(a)) = p("transcribe a.wav") else {
        panic!("parse");
    };
    assert_eq!(a.mode, Mode::Final);
    assert_eq!((a.json, a.rms_norm, a.threads), (false, false, 1));
    assert_eq!(a.files, vec![PathBuf::from("a.wav")]);
    assert!(a.model.is_none());
}

#[test]
fn transcribe_all_flags_and_many_files() {
    let Ok(Command::Transcribe(a)) =
        p("transcribe a.wav b.wav --mode live --json --model /m --threads 2")
    else {
        panic!("parse");
    };
    assert_eq!(a.mode, Mode::Live);
    assert!(a.json && !a.rms_norm);
    assert!(p("transcribe a.wav --mode live --rms-norm").is_err());
    assert!(p("transcribe a.wav --rms-norm").is_ok());
    assert!(p("stream a.wav --speed 1e-300").is_err());
    assert!(p("stream a.wav --speed 1e300").is_err());
    assert!(p("stream a.wav --speed 0").is_ok());
    assert_eq!(a.threads, 2);
    assert_eq!(a.model, Some(PathBuf::from("/m")));
    assert_eq!(a.files.len(), 2);
    let Ok(Command::Transcribe(b)) = p("transcribe --mode=final --model=/x a.wav") else {
        panic!("parse");
    };
    assert_eq!(b.mode, Mode::Final);
    assert_eq!(b.model, Some(PathBuf::from("/x")));
}

#[test]
fn transcribe_errors() {
    assert!(p("transcribe").is_err());
    assert!(p("transcribe a.wav --mode fast").is_err());
    assert!(p("transcribe a.wav --threads 0").is_err());
    assert!(p("transcribe a.wav --threads x").is_err());
    assert!(p("transcribe a.wav --bogus").is_err());
    assert!(p("transcribe a.wav --model").is_err());
}

#[test]
fn double_dash_allows_dashed_filenames() {
    let Ok(Command::Transcribe(a)) = p("transcribe -- -odd.wav") else {
        panic!("parse");
    };
    assert_eq!(a.files, vec![PathBuf::from("-odd.wav")]);
}

#[test]
fn stream_args() {
    let Ok(Command::Stream(a)) = p("stream x.wav --speed 0 --model /m") else {
        panic!("parse");
    };
    assert_eq!(a.speed, 0.0);
    assert_eq!(a.model, Some(PathBuf::from("/m")));
    let Ok(Command::Stream(d)) = p("stream x.wav") else {
        panic!("parse");
    };
    assert_eq!(d.speed, 1.0);
    assert!(p("stream").is_err());
    assert!(p("stream a.wav b.wav").is_err());
    assert!(p("stream a.wav --speed -1").is_err());
    assert!(p("stream a.wav --speed nan").is_err());
}

#[test]
fn model_verify_and_meta() {
    assert_eq!(
        p("model verify --model /m"),
        Ok(Command::ModelVerify {
            model: Some(PathBuf::from("/m"))
        })
    );
    assert_eq!(p("model verify"), Ok(Command::ModelVerify { model: None }));
    assert!(p("model nope").is_err());
    assert_eq!(p("--version"), Ok(Command::Version));
    assert_eq!(p("-V"), Ok(Command::Version));
    assert_eq!(p("-h"), Ok(Command::Help(HelpTopic::Main)));
    assert_eq!(p(""), Ok(Command::Help(HelpTopic::Main)));
    assert_eq!(
        p("transcribe --help"),
        Ok(Command::Help(HelpTopic::Transcribe))
    );
    assert_eq!(p("stream -h"), Ok(Command::Help(HelpTopic::Stream)));
    assert!(p("frobnicate").is_err());
}

#[test]
fn build_info_needs_no_model_and_rejects_extra_arguments() {
    assert_eq!(p("build-info"), Ok(Command::BuildInfo));
    assert_eq!(
        p("build-info --help"),
        Ok(Command::Help(HelpTopic::BuildInfo))
    );
    assert!(p("build-info --model /missing").is_err());
    assert!(p("build-info --help extra").is_err());
    assert!(p("build-info extra").is_err());
}

#[test]
fn tui_defaults_and_all_options() {
    let Ok(Command::Tui(a)) = p("tui") else {
        panic!("tui parse")
    };
    assert!(a.file.is_none() && a.device.is_none());
    assert_eq!(a.power, PowerMode::Auto);
    assert_eq!(a.threads, 1);
    assert_eq!(a.sleep, AutoOff::Auto);
    assert_eq!(a.history, AutoOff::Auto);
    assert_eq!(a.voice_control, crate::tui::voice::VoiceMode::Off);
    assert!(a.voice_macros.is_none());
    let Ok(Command::Tui(off)) = p("tui --sleep=off --history off") else {
        panic!("policies")
    };
    assert_eq!(off.sleep, AutoOff::Off);
    assert_eq!(off.history, AutoOff::Off);
    let Ok(Command::Tui(a)) = p("tui --model=/m --power=eco --threads 2 --no-color --output out.txt --diagnostics metrics.json voice.wav") else { panic!("tui flags") };
    assert_eq!(a.file, Some(PathBuf::from("voice.wav")));
    assert_eq!(a.power, PowerMode::Eco);
    assert!(a.no_color);
    assert_eq!(a.threads, 2);
    assert_eq!(p("tui --help"), Ok(Command::Help(HelpTopic::Tui)));
    assert!(p("tui --list-devices").is_ok());
    assert!(p("tui --device coreaudio:mic").is_ok());
    let Ok(Command::Tui(vis)) = p("tui --visuals cinema --theme ember --colormap viridis --sweep --no-ambient --reduced-motion") else {
        panic!("visuals flags");
    };
    assert_eq!(vis.visuals, crate::tui::tiers::VisualTier::V5Cinema);
    assert_eq!(vis.theme, crate::tui::theme::ThemeKind::Ember);
    assert_eq!(vis.colormap, crate::tui::theme::ColormapKind::Viridis);
    assert_eq!(vis.waterfall, crate::tui::tiers::WaterfallMode::Sweep);
    assert!(vis.no_ambient && vis.reduced_motion);
    assert!(p("tui --visuals=bogus").is_err());
    assert!(p("tui --theme=bogus").is_err());
    assert!(p("tui --colormap=bogus").is_err());
    let Ok(Command::Tui(no_l)) = p("tui --no-learn") else {
        panic!("no-learn flag");
    };
    assert!(no_l.no_learn && !no_l.learn);
}

#[test]
fn tui_source_conflicts_and_invalid_flags() {
    for s in [
        "tui a.wav b.wav",
        "tui a.wav --device 1",
        "tui --list-devices a.wav",
        "tui --list-devices --device 1",
        "tui --power turbo",
        "tui --sleep on",
        "tui --sleep",
        "tui --history yes",
        "tui --threads 0",
        "tui --threads -1",
        "tui --model",
        "tui --bogus",
        "tui --no-color=true",
        "tui --output x --diagnostics x",
    ] {
        assert!(p(s).is_err(), "{s}");
    }
    let Ok(Command::Tui(a)) = p("tui -- -odd.wav") else {
        panic!("dashed input")
    };
    assert_eq!(a.file, Some(PathBuf::from("-odd.wav")));
}

#[test]
fn tui_train_and_personal_subcommands_parse() {
    let Ok(Command::Tui(a)) = p(
        "tui --train --voice-control --voice-macros /tmp/m.toml --profile ben--mic --rate turbo --undo-window-ms 5000 --personal-dir /tmp/p",
    ) else {
        panic!("expected tui command")
    };
    assert_eq!(a.voice_macros, Some(PathBuf::from("/tmp/m.toml")));
    assert!(a.train);
    assert_eq!(a.voice_control, crate::tui::voice::VoiceMode::Pilot);
    assert!(matches!(
        p("tui --voice"),
        Ok(Command::Tui(t)) if t.voice_control == crate::tui::voice::VoiceMode::Pilot
    ));
    assert!(matches!(
        p("tui --voice-control=wake"),
        Ok(Command::Tui(t)) if t.voice_control == crate::tui::voice::VoiceMode::Wake
    ));
    assert!(matches!(
        p("tui --voice-control=off"),
        Ok(Command::Tui(t)) if t.voice_control == crate::tui::voice::VoiceMode::Off
    ));
    assert!(p("tui --voice-control=bogus").is_err());
    assert_eq!(a.profile.as_deref(), Some("ben--mic"));
    assert_eq!(a.rate, ultra_personal::RateBucket::Turbo);
    assert_eq!(a.undo_window_ms, Some(5_000));
    assert_eq!(a.personal_dir, Some(PathBuf::from("/tmp/p")));

    assert!(p("tui --undo-window-ms 500").is_err());
    assert!(p("tui --rate invalid").is_err());

    let Ok(Command::Tui(l)) = p(
        "tui --learn --teacher-model musci-qwen3-asr --teacher-models-dir /tmp/models --no-auto-pull --allow-noncommercial",
    ) else {
        panic!("expected tui --learn command")
    };
    assert!(l.learn);
    assert_eq!(l.teacher_model.as_deref(), Some("musci-qwen3-asr"));
    assert_eq!(l.teacher_models_dir, Some(PathBuf::from("/tmp/models")));
    assert!(l.no_auto_pull);
    assert!(l.allow_noncommercial);

    assert!(matches!(
        p("personal profiles --json"),
        Ok(Command::Personal(crate::personal::PersonalCmd::Profiles {
            json: true,
            ..
        }))
    ));
    assert!(matches!(
        p("personal snapshot --profile ben--mic --id s1"),
        Ok(Command::Personal(
            crate::personal::PersonalCmd::Snapshot { .. }
        ))
    ));
    assert!(matches!(
        p("personal bank-import --profile ben--mic notes.md"),
        Ok(Command::Personal(
            crate::personal::PersonalCmd::BankImport { .. }
        ))
    ));
    assert!(p("personal bank-import --profile ben--mic").is_err());
}

#[test]
fn showcase_flags_are_explicit_and_leave_voice_and_training_opt_in() {
    let Ok(Command::Tui(a)) = p("tui --showcase --true-color --no-color --reduced-motion") else {
        panic!("showcase flags")
    };
    assert!(a.showcase && a.true_color && a.no_color && a.reduced_motion);
    assert!(!a.train);
    assert_eq!(a.voice_control, crate::tui::voice::VoiceMode::Off);
    let Ok(Command::Tui(default)) = p("tui") else {
        panic!("defaults")
    };
    assert!(!default.showcase && !default.true_color);
    assert!(p("tui --showcase=true").is_err());
    assert!(p("tui --true-color=off").is_err());
}

#[test]
fn phonemes_flag_defaults_off_for_tui_and_parses_explicit_modes() {
    let Ok(Command::Tui(def)) = p("tui") else {
        panic!("tui defaults")
    };
    assert!(
        !def.phonemes,
        "TUI phonemes must default OFF for lowest power"
    );

    let Ok(Command::Tui(on)) = p("tui --phonemes") else {
        panic!("tui --phonemes")
    };
    assert!(on.phonemes);

    let Ok(Command::Tui(on_val)) = p("tui --phonemes on") else {
        panic!("tui --phonemes on")
    };
    assert!(on_val.phonemes);

    let Ok(Command::Tui(off_val)) = p("tui --phonemes on --phonemes=off") else {
        panic!("tui --phonemes=off")
    };
    assert!(!off_val.phonemes);

    let Ok(Command::Tui(no_ph)) = p("tui --phonemes --no-phonemes") else {
        panic!("tui --no-phonemes")
    };
    assert!(!no_ph.phonemes);

    assert!(p("tui --phonemes=maybe").is_err());

    let Ok(Command::Transcribe(tr_def)) = p("transcribe --mode live a.wav") else {
        panic!("transcribe live defaults")
    };
    assert_eq!(tr_def.phonemes, AutoOff::Auto);

    let Ok(Command::Transcribe(tr_off)) = p("transcribe --mode live --phonemes off a.wav") else {
        panic!("transcribe live --phonemes off")
    };
    assert_eq!(tr_off.phonemes, AutoOff::Off);
}

#[test]
fn transcribe_context_bias_flags_default_off_and_validate() {
    let Ok(Command::Transcribe(def)) = p("transcribe --mode live a.wav") else {
        panic!("default")
    };
    assert!(def.vocab.is_none());
    assert!((def.vocab_bonus - 1.25).abs() < 1e-6);
    assert!(!def.session_bias);
    assert!((def.session_bias_bonus - 0.75).abs() < 1e-6);

    let Ok(Command::Transcribe(on)) = p(
        "transcribe --mode live --vocab domain.txt --vocab-bonus 1.1 --session-bias --session-bias-bonus 0.6 a.wav",
    ) else {
        panic!("context bias on")
    };
    assert_eq!(on.vocab, Some(PathBuf::from("domain.txt")));
    assert!((on.vocab_bonus - 1.1).abs() < 1e-6);
    assert!(on.session_bias);
    assert!((on.session_bias_bonus - 0.6).abs() < 1e-6);

    assert!(p("transcribe --vocab-bonus -0.1 a.wav").is_err());
    assert!(p("transcribe --session-bias-bonus nan a.wav").is_err());
}

#[test]
fn transcribe_blank_penalty_is_opt_in_and_validated() {
    let Ok(Command::Transcribe(def)) = p("transcribe --mode live a.wav") else {
        panic!("default")
    };
    assert_eq!(
        def.blank_penalty, None,
        "absent flag keeps the shipped per-mode constant"
    );

    for mode in ["live", "final"] {
        let Ok(Command::Transcribe(on)) = p(&format!(
            "transcribe --mode {mode} --blank-penalty 0.5 a.wav"
        )) else {
            panic!("blank penalty on ({mode})")
        };
        assert_eq!(on.blank_penalty, Some(0.5));
    }
    assert!(p("transcribe --blank-penalty -0.1 a.wav").is_err());
    assert!(p("transcribe --blank-penalty nan a.wav").is_err());
    assert!(p("transcribe --blank-penalty inf a.wav").is_err());
    assert!(p("transcribe --blank-penalty a.wav").is_err());
}

#[test]
fn transcribe_live_rerank_is_opt_in_and_live_only() {
    let Ok(Command::Transcribe(def)) = p("transcribe --mode live a.wav") else {
        panic!("default")
    };
    assert_eq!(
        def.live_rerank, None,
        "absent flag keeps the shipped live path"
    );
    let Ok(Command::Transcribe(on)) = p("transcribe --mode live --live-rerank fit.json a.wav")
    else {
        panic!("live rerank on")
    };
    assert_eq!(on.live_rerank, Some(PathBuf::from("fit.json")));
    assert!(p("transcribe --mode final --live-rerank fit.json a.wav").is_err());
    assert!(p("transcribe --mode live --live-rerank fit.json --session-bias a.wav").is_err());
    assert!(p("transcribe --mode live --live-rerank").is_err());
}

#[test]
fn transcribe_no_live_rerank_parses_and_excludes_an_explicit_fit() {
    let Ok(Command::Transcribe(off)) = p("transcribe --mode live --no-live-rerank a.wav") else {
        panic!("no-live-rerank")
    };
    assert!(off.no_live_rerank);
    let Ok(Command::Transcribe(def)) = p("transcribe --mode live a.wav") else {
        panic!("default")
    };
    assert!(!def.no_live_rerank, "absent flag leaves the bundle default");
    assert!(p("transcribe --mode live --no-live-rerank --live-rerank f.json a.wav").is_err());
}
