use super::*;
use crate::tui::live_learn::{HfTokenUiStatus, TeacherModelRow};

#[test]
fn low_confidence_snippets_surface_immediately_sorted_lowest_first_and_are_editable() {
    use ultra_engine::WordConfidence;

    let tmp = tempfile::tempdir().unwrap();
    let mut app = App::new(
        "Bose NC 700 HP".into(),
        "16000 Hz · 1ch · f32".into(),
        "v4.2.0".into(),
        "test".into(),
        PowerMode::Auto,
        false,
    );
    app.train_cfg = TrainUiConfig {
        personal_dir: Some(tmp.path().to_path_buf()),
        ..TrainUiConfig::default()
    };
    app.train_device = Some(synthetic_device());
    app.live_learn.cfg.auto_pull = false;
    let enabled = app.live_learn.set_enabled(
        true,
        &app.train_cfg,
        app.train_device.as_ref(),
        &app.source,
        1_000,
    );
    assert!(enabled.contains("Live Learn ON"), "{enabled}");

    let pcm1 = synthetic_pcm(1.9);
    let pcm2 = synthetic_pcm(2.1);
    let w_high = vec![
        WordConfidence {
            word: "OPEN".into(),
            confidence: 0.96,
            acoustic: 0.96,
            beam_posterior: 0.96,
        },
        WordConfidence {
            word: "DASHBOARD".into(),
            confidence: 0.95,
            acoustic: 0.95,
            beam_posterior: 0.95,
        },
    ];
    let w_low = vec![
        WordConfidence {
            word: "RUN".into(),
            confidence: 0.92,
            acoustic: 0.92,
            beam_posterior: 0.92,
        },
        WordConfidence {
            word: "JANKER".into(),
            confidence: 0.44,
            acoustic: 0.44,
            beam_posterior: 0.44,
        },
        WordConfidence {
            word: "AUDIT".into(),
            confidence: 0.91,
            acoustic: 0.91,
            beam_posterior: 0.91,
        },
    ];
    app.apply(UiEvent::Final {
        id: 1,
        text: "OPEN DASHBOARD".into(),
        wall_ms: 25.0,
    });
    app.apply(UiEvent::Final {
        id: 2,
        text: "RUN JANKER AUDIT".into(),
        wall_ms: 28.0,
    });
    app.live_learn.on_live_clip(
        1,
        0,
        pcm1.len() as u64,
        "OPEN DASHBOARD",
        &w_high,
        &pcm1,
        1_100,
    );
    app.live_learn.on_live_clip(
        2,
        35_000,
        35_000 + pcm2.len() as u64,
        "RUN JANKER AUDIT",
        &w_low,
        &pcm2,
        1_200,
    );
    app.live_learn.flush_writer();

    // Without ANY offline teacher score, the 44% low-conf snippet is already flagged!
    assert_eq!(app.live_learn.counts.low_conf, 1);
    assert_eq!(app.live_learn.review_count, 1);
    // Default view is [5] All sorted Highest Quality first: OPEN DASHBOARD (95%) before RUN JANKER AUDIT (44%).
    assert_eq!(app.live_learn.visible_snippets.len(), 2);
    assert_eq!(
        app.live_learn.visible_snippets[0].capture.fast_text,
        "OPEN DASHBOARD"
    );
    assert_eq!(
        app.live_learn.visible_snippets[1].capture.low_conf_words,
        vec!["JANKER"]
    );

    // Cockpit renders inline `⚠ LOW 44%` chip immediately.
    let mut term = Terminal::new(TestBackend::new(120, 32)).unwrap();
    let mut renderer = Renderer::default();
    term.draw(|f| renderer.draw(f, &app)).unwrap();
    assert!(buffer_text(&term).contains("LOW 44%"));

    // Open [d] -> press [s] to switch to Low T-Conf ↑ so the 44% clip moves to the top!
    app.live_learn.open_drawer(2_000);
    app.live_learn
        .handle_drawer_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE), 2_050);
    assert_eq!(app.live_learn.visible_snippets.len(), 2);
    assert_eq!(
        app.live_learn.visible_snippets[0].capture.fast_text,
        "RUN JANKER AUDIT"
    );

    // Press [2] Low Conf -> [e] on the unscored low-conf snippet, fix "JANKER" -> "Jankurai", save!
    app.live_learn
        .handle_drawer_key(KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE), 2_100);
    assert_eq!(app.live_learn.visible_snippets.len(), 1);
    app.live_learn
        .handle_drawer_key(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE), 2_150);
    assert!(app.live_learn.editing);
    app.live_learn.editor.set_text("Run Jankurai audit");
    let saved = app
        .live_learn
        .handle_drawer_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), 2_200);
    assert!(saved.toast.as_deref().is_some_and(|t| t.contains("Added")));
    assert_eq!(app.live_learn.profile_train_count, 1);
    assert_eq!(app.live_learn.counts.low_conf, 0);
}

#[test]
fn models_overlay_plus_toggles_two_family_consensus_and_renders_2_of_2_badge() {
    let tmp = tempfile::tempdir().unwrap();
    let mut app = App::new(
        "Bose NC 700 HP".into(),
        "16000 Hz · 1ch · f32".into(),
        "v4.2.0".into(),
        "test".into(),
        PowerMode::Auto,
        false,
    );
    app.train_cfg = TrainUiConfig {
        personal_dir: Some(tmp.path().to_path_buf()),
        ..TrainUiConfig::default()
    };
    app.train_device = Some(synthetic_device());
    app.live_learn.cfg.auto_pull = false;
    let enabled = app.live_learn.set_enabled(
        true,
        &app.train_cfg,
        app.train_device.as_ref(),
        &app.source,
        1_000,
    );
    assert!(enabled.contains("Live Learn ON"), "{enabled}");
    app.live_learn.models_overlay_open = true;
    app.live_learn.model_rows = vec![
        TeacherModelRow {
            rank: 2,
            alias: "thewhisper-large-v3-turbo".into(),
            wer_pct: 5.65,
            approx_gib: 3.05,
            license: "CC-BY-4.0".into(),
            arch: "whisper".into(),
            native_rust_supported: true,
            status: "ready".into(),
            error: None,
        },
        TeacherModelRow {
            rank: 3,
            alias: "musci-qwen3-asr".into(),
            wer_pct: 5.70,
            approx_gib: 3.85,
            license: "Apache-2.0".into(),
            arch: "qwen3_asr".into(),
            native_rust_supported: true,
            status: "ready".into(),
            error: None,
        },
    ];
    app.live_learn.model_selected = 1;
    app.live_learn
        .handle_models_key(KeyEvent::new(KeyCode::Char('+'), KeyModifiers::NONE));
    assert_eq!(
        app.live_learn.cfg.teacher_model,
        "thewhisper-large-v3-turbo,musci-qwen3-asr"
    );
    assert_eq!(app.live_learn.agreement_cfg.required_teachers, 2);

    // Capture a clip and feed matching scores from both Whisper + Qwen3-ASR -> renders ★2/2!
    let dir = app.live_learn.profile_dir.clone().unwrap();
    let pcm = synthetic_pcm(2.0);
    app.live_learn.on_live_clip(
        1,
        0,
        pcm.len() as u64,
        "I'M TEACHING A CLASS TO DAY",
        &[],
        &pcm,
        1_200,
    );
    app.live_learn.flush_writer();
    let inbox = LiveInboxStore::open(&dir).unwrap();
    let cap = &inbox.captures()[0];
    for (m, rev) in [
        ("thewhisper-large-v3-turbo", "rev_w"),
        ("musci-qwen3-asr", "rev_q"),
    ] {
        let sc = LiveTeacherScore::from_inference(
            cap,
            m,
            rev,
            "int8",
            "I'm teaching a class today.",
            0.96,
            0.90,
            Some(0.01),
            1.0,
            200,
            1_400,
        );
        LiveInboxStore::append_teacher_score(&dir, &sc).unwrap();
    }
    app.live_learn.models_overlay_open = false;
    app.live_learn.tick(false, 3_000);
    assert_eq!(app.live_learn.counts.auto_admitted, 1);
    app.live_learn.open_drawer(3_100);
    let mut term = Terminal::new(TestBackend::new(120, 32)).unwrap();
    let mut renderer = Renderer::default();
    term.draw(|f| renderer.draw(f, &app)).unwrap();
    let screen = buffer_text(&term);
    assert!(screen.contains("★2/2"), "{screen}");
    assert!(
        screen.contains("auto-accepted (teacher consensus)"),
        "{screen}"
    );
}

#[test]
fn audio_bank_ranks_highest_quality_first_and_reedits_auto_admitted_clip_with_cursor_editor() {
    let tmp = tempfile::tempdir().unwrap();
    let mut app = App::new(
        "Bose NC 700 HP".into(),
        "16000 Hz · 1ch · f32".into(),
        "v4.2.0".into(),
        "test".into(),
        PowerMode::Auto,
        false,
    );
    app.train_cfg = TrainUiConfig {
        personal_dir: Some(tmp.path().to_path_buf()),
        ..TrainUiConfig::default()
    };
    app.train_device = Some(synthetic_device());
    app.live_learn.cfg.auto_pull = false;
    let enabled = app.live_learn.set_enabled(
        true,
        &app.train_cfg,
        app.train_device.as_ref(),
        &app.source,
        1_000,
    );
    assert!(enabled.contains("Live Learn ON"), "{enabled}");
    let dir = app.live_learn.profile_dir.clone().unwrap();

    let pcm = synthetic_pcm(2.0);
    // Capture 3 clips: low (68%), mid (84%), high (97% auto-admitted).
    app.live_learn
        .on_live_clip(1, 0, pcm.len() as u64, "LOW CONF CLIP", &[], &pcm, 1_100);
    app.live_learn.on_live_clip(
        2,
        40_000,
        40_000 + pcm.len() as u64,
        "MID CONF CLIP",
        &[],
        &pcm,
        1_200,
    );
    app.live_learn.on_live_clip(
        3,
        80_000,
        80_000 + pcm.len() as u64,
        "I LOVE JANKER TOOLS",
        &[],
        &pcm,
        1_300,
    );
    app.live_learn.flush_writer();

    let inbox = LiveInboxStore::open(&dir).unwrap();
    let specs = [
        (0, "Low conf clip.", 0.68_f32, 0.35_f32),
        (1, "Mid conf clip.", 0.84, 0.48),
        (2, "I love Janker tools.", 0.97, 0.91),
    ];
    for (idx, text, mean, min) in specs {
        let sc = LiveTeacherScore::from_inference(
            &inbox.captures()[idx],
            "thewhisper-large-v3-turbo",
            "rev1",
            "int8",
            text,
            mean,
            min,
            Some(0.01),
            1.0,
            250,
            1_500 + idx as u64 * 100,
        );
        LiveInboxStore::append_teacher_score(&dir, &sc).unwrap();
    }

    app.live_learn.tick(false, 3_000);
    assert_eq!(app.live_learn.counts.auto_admitted, 1);
    assert_eq!(app.live_learn.auto_bank_count, 1);
    assert_eq!(durable_train_count(&dir), 1);

    // Default [d] opens on [5] All sorted Highest Quality first: 97% -> 84% -> 68%.
    app.live_learn.open_drawer(3_100);
    assert_eq!(app.live_learn.visible_snippets.len(), 3);
    assert_eq!(app.live_learn.visible_snippets[0].capture.segment_id, 3);
    assert_eq!(app.live_learn.visible_snippets[1].capture.segment_id, 2);
    assert_eq!(app.live_learn.visible_snippets[2].capture.segment_id, 1);

    // Press [s] -> LowestTeacherConf puts the 68% clip on top for chasing!
    app.live_learn
        .handle_drawer_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE), 3_150);
    assert_eq!(app.live_learn.visible_snippets[0].capture.segment_id, 1);
    assert_eq!(app.live_learn.visible_snippets[2].capture.segment_id, 3);

    // Switch to [3] Auto-Bank -> only the auto-admitted 97% clip appears.
    app.live_learn
        .handle_drawer_key(KeyEvent::new(KeyCode::Char('3'), KeyModifiers::NONE), 3_200);
    assert_eq!(app.live_learn.visible_snippets.len(), 1);
    assert_eq!(app.live_learn.visible_snippets[0].capture.segment_id, 3);

    // Press [e] on the AutoAdmitted clip ("I love Janker tools."), move cursor left over
    // "tools." + space (7 chars), replace "er" with "urai" -> "I love Jankurai tools."!
    app.live_learn
        .handle_drawer_key(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE), 3_250);
    assert!(app.live_learn.editing);
    assert_eq!(app.live_learn.editor.text(), "I love Janker tools.");
    for _ in 0..7 {
        app.live_learn
            .handle_drawer_key(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE), 3_260);
    }
    // Backspace "er"
    app.live_learn
        .handle_drawer_key(KeyEvent::new(KeyCode::Backspace, KeyModifiers::NONE), 3_270);
    app.live_learn
        .handle_drawer_key(KeyEvent::new(KeyCode::Backspace, KeyModifiers::NONE), 3_275);
    for ch in "urai".chars() {
        app.live_learn
            .handle_drawer_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE), 3_280);
    }
    assert_eq!(app.live_learn.editor.text(), "I love Jankurai tools.");

    // Render while editing to verify cursor block + edit keybar render cleanly without panic.
    let mut term = Terminal::new(TestBackend::new(120, 32)).unwrap();
    let mut renderer = Renderer::default();
    term.draw(|f| renderer.draw(f, &app)).unwrap();
    let edit_screen = buffer_text(&term);
    assert!(edit_screen.contains("Jankurai"), "{edit_screen}");

    // Save edit -> tombstones old AutoAdmitted utt_id and commits corrected text!
    let saved = app
        .live_learn
        .handle_drawer_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), 3_300);
    assert!(!app.live_learn.editing);
    assert!(saved.toast.as_deref().is_some_and(|t| t.contains("Added")));
    let mat = ultra_personal::ProfileLedger::open(&dir)
        .unwrap()
        .materialize()
        .unwrap();
    assert_eq!(mat.captures.len(), 1);
    assert_eq!(mat.captures[0].spoken_text, "I love Jankurai tools.");
}

#[test]
fn models_overlay_shows_resolved_dir_and_masks_hf_token_prompt() {
    let mut app = App::new(
        "Bose NC 700 HP".into(),
        "16000 Hz · 1ch · f32".into(),
        "v4.2.0".into(),
        "test".into(),
        PowerMode::Auto,
        false,
    );
    app.live_learn.models_overlay_open = true;
    app.live_learn.hf_auth = Some(HfTokenUiStatus {
        configured: false,
        source: "not set".to_owned(),
        token_path: "/Users/test/.local/share/isosyll/hf_token".to_owned(),
        models_dir: "/Users/test/.local/share/isosyll/teacher-models".to_owned(),
    });
    let mut term = Terminal::new(TestBackend::new(120, 32)).unwrap();
    let mut renderer = Renderer::default();
    term.draw(|f| renderer.draw(f, &app)).unwrap();
    let before = buffer_text(&term);
    assert!(before.contains("/Users/test/.local/share/isosyll/teacher-models"));
    assert!(before.contains("press [h] to paste HF token"));

    let _ = app
        .live_learn
        .handle_models_key(KeyEvent::new(KeyCode::Char('h'), KeyModifiers::NONE));
    assert!(app.live_learn.hf_token_prompt);
    for ch in "hf_super_secret_token".chars() {
        let _ = app
            .live_learn
            .handle_models_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
    }
    term.draw(|f| renderer.draw(f, &app)).unwrap();
    let during = buffer_text(&term);
    assert!(during.contains("••••••"));
    assert!(
        !during.contains("hf_super_secret_token"),
        "HF token plaintext must never be rendered on screen"
    );

    let _ = app
        .live_learn
        .handle_models_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert!(!app.live_learn.hf_token_prompt);
    assert!(app.live_learn.hf_token_buf.is_empty());
}
