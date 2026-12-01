use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use ultra_personal::{DeviceIdentity, LiveInboxStore, LiveTeacherScore};

use super::super::app::{App, TrainUiConfig, UiEvent};
use super::super::render::Renderer;
use super::super::scheduler::PowerMode;

fn synthetic_pcm(secs: f32) -> Vec<i16> {
    let n = (secs * 16_000.0) as usize;
    (0..n)
        .map(|i| (((i % 80) as f32 / 80.0 - 0.5) * 9_000.0) as i16)
        .collect()
}

fn buffer_text(term: &Terminal<TestBackend>) -> String {
    let buf = term.backend().buffer();
    let mut out = String::new();
    for y in 0..buf.area.height {
        for x in 0..buf.area.width {
            out.push_str(buf[(x, y)].symbol());
        }
        out.push('\n');
    }
    out
}

#[test]
fn cockpit_live_learn_auto_admits_agreements_and_renders_diff_drawer() {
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
    app.train_device = Some(DeviceIdentity {
        os: "macos".into(),
        backend: "mic".into(),
        device_id: Some("bose-700".into()),
        device_name: "Bose NC 700 HP".into(),
        sample_rate_hz: 16_000,
        channels: 1,
        sample_format: "f32".into(),
        channel_policy: "mono".into(),
    });
    app.live_learn.cfg.auto_pull = false;

    let msg = app.live_learn.set_enabled(
        true,
        &app.train_cfg,
        app.train_device.as_ref(),
        &app.source,
        1_000,
    );
    assert!(msg.contains("Live Learn ON"));
    let prof_dir = app.live_learn.profile_dir.clone().unwrap();

    // Capture a live Cockpit clip with split-word mistake ("TO DAY" vs "today").
    let pcm = synthetic_pcm(2.2);
    app.apply(UiEvent::Final {
        id: 1,
        text: "I'M TEACHING A CLASS TO DAY".into(),
        wall_ms: 42.0,
    });
    let out = app.live_learn.on_live_clip(
        1,
        0,
        pcm.len() as u64,
        "I'M TEACHING A CLASS TO DAY",
        &[],
        &pcm,
        1_500,
    );
    assert!(out.dirty);
    app.live_learn.flush_writer();

    // Simulate offline teacher scoring the clip with the corrected text.
    let inbox_ro = LiveInboxStore::open(&prof_dir).unwrap();
    let cap = &inbox_ro.captures()[0];
    let score = LiveTeacherScore::from_inference(
        cap,
        "thewhisper-large-v3-turbo",
        "2495b5a00a3bafe2f9320f99ca8913201f6a7b91",
        "int8",
        "I'm teaching a class today.",
        0.96,
        0.91,
        Some(0.01),
        1.0,
        400,
        2_000,
    );
    LiveInboxStore::append_teacher_score(&prof_dir, &score).unwrap();

    let tick_out = app.live_learn.tick(false, 3_000);
    assert!(tick_out.dirty);
    assert_eq!(app.live_learn.pending_diffs.len(), 1);

    // Render Cockpit with inline DIFF chip AND `[d]` Live Diff Review drawer!
    let mut term = Terminal::new(TestBackend::new(120, 32)).unwrap();
    let mut renderer = Renderer::default();
    term.draw(|f| renderer.draw(f, &app)).unwrap();
    let cockpit_screen = buffer_text(&term);
    assert!(cockpit_screen.contains("LEARN"));
    assert!(cockpit_screen.contains("DIFF"));

    app.live_learn.open_drawer(3_100);
    term.draw(|f| renderer.draw(f, &app)).unwrap();
    let drawer_screen = buffer_text(&term);
    assert!(drawer_screen.contains("FAST vs TEACHER REVIEW"));
    assert!(drawer_screen.contains("I'm teaching a class today."));

    // Press `[t]` to accept Teacher transcript into training ledger!
    let admit = app
        .live_learn
        .handle_drawer_key(KeyEvent::new(KeyCode::Char('t'), KeyModifiers::NONE), 3_500);
    assert!(admit.toast.as_deref().is_some_and(|t| t.contains("Added")));
    assert!(app.live_learn.pending_diffs.is_empty());
    assert_eq!(app.live_learn.counts.user_admitted, 1);
}

#[test]
fn live_learn_off_writes_nothing_and_drawer_supports_edit_and_discard() {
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
    let pcm = synthetic_pcm(1.8);
    // While OFF, live clips are ignored and nothing is written to disk.
    let off_out =
        app.live_learn
            .on_live_clip(1, 0, pcm.len() as u64, "hello world test", &[], &pcm, 500);
    assert!(!off_out.dirty);
    assert!(std::fs::read_dir(tmp.path()).unwrap().next().is_none());

    app.live_learn.cfg.auto_pull = false;
    app.live_learn
        .set_enabled(true, &app.train_cfg, None, &app.source, 1_000);
    let dir = app.live_learn.profile_dir.clone().unwrap();
    app.live_learn.on_live_clip(
        2,
        0,
        pcm.len() as u64,
        "SO WHAT'S GOING ON TO DAY",
        &[],
        &pcm,
        1_500,
    );
    app.live_learn.flush_writer();
    let inbox = LiveInboxStore::open(&dir).unwrap();
    let cap = &inbox.captures()[0];
    let score = LiveTeacherScore::from_inference(
        cap,
        "thewhisper-large-v3-turbo",
        "2495b5a00a3bafe2f9320f99ca8913201f6a7b91",
        "int8",
        "So what's going on today?",
        0.95,
        0.89,
        Some(0.02),
        1.0,
        350,
        2_000,
    );
    LiveInboxStore::append_teacher_score(&dir, &score).unwrap();
    app.live_learn.tick(false, 3_000);
    app.live_learn.open_drawer(3_100);
    assert_eq!(app.live_learn.pending_diffs.len(), 1);

    // Press [e] -> appends '!' -> Enter commits edited transcript.
    app.live_learn
        .handle_drawer_key(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE), 3_200);
    assert!(app.live_learn.editing);
    app.live_learn
        .handle_drawer_key(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE), 3_250);
    let saved = app
        .live_learn
        .handle_drawer_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), 3_300);
    assert!(!app.live_learn.editing);
    assert!(saved.toast.as_deref().is_some_and(|t| t.contains("Added")));
    assert_eq!(app.live_learn.counts.user_admitted, 1);
}

#[test]
fn batch_accept_a_admits_high_conf_teacher_and_keeps_borderline_for_review() {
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
    app.live_learn.cfg.auto_pull = false;
    app.live_learn
        .set_enabled(true, &app.train_cfg, None, &app.source, 1_000);
    let dir = app.live_learn.profile_dir.clone().unwrap();

    let pcm1 = synthetic_pcm(2.0);
    let pcm2 = synthetic_pcm(2.1);
    app.live_learn.on_live_clip(
        10,
        0,
        pcm1.len() as u64,
        "I'M TEACHING A CLASS TO DAY",
        &[],
        &pcm1,
        1_100,
    );
    app.live_learn.on_live_clip(
        11,
        35_000,
        35_000 + pcm2.len() as u64,
        "MAYBE MUMBLE WORD HERE",
        &[],
        &pcm2,
        1_200,
    );
    app.live_learn.flush_writer();
    let inbox = LiveInboxStore::open(&dir).unwrap();
    let s1 = LiveTeacherScore::from_inference(
        &inbox.captures()[0],
        "thewhisper-large-v3-turbo",
        "2495b5a00a3bafe2f9320f99ca8913201f6a7b91",
        "int8",
        "I'm teaching a class today.",
        0.96,
        0.91,
        Some(0.01),
        1.0,
        300,
        2_000,
    );
    let s2 = LiveTeacherScore::from_inference(
        &inbox.captures()[1],
        "thewhisper-large-v3-turbo",
        "2495b5a00a3bafe2f9320f99ca8913201f6a7b91",
        "int8",
        "Maybe mumbled words here.",
        0.78,
        0.52,
        Some(0.05),
        1.0,
        310,
        2_100,
    );
    LiveInboxStore::append_teacher_score(&dir, &s1).unwrap();
    LiveInboxStore::append_teacher_score(&dir, &s2).unwrap();

    app.live_learn.tick(false, 3_000);
    app.live_learn.open_drawer(3_100);
    assert_eq!(app.live_learn.pending_diffs.len(), 2);

    // Press [A]: admits only the 96% Teacher clip, keeping the 78% borderline clip for manual review!
    let res = app.live_learn.handle_drawer_key(
        KeyEvent::new(KeyCode::Char('A'), KeyModifiers::SHIFT),
        3_200,
    );
    assert!(res
        .toast
        .as_deref()
        .is_some_and(|t| t.contains("Batch-added 1")));
    assert_eq!(app.live_learn.counts.user_admitted, 1);
    assert_eq!(app.live_learn.pending_diffs.len(), 1);
}

#[test]
fn undo_restores_decision_cross_session_badges_isolated_and_models_overlay_renders() {
    let tmp = tempfile::tempdir().unwrap();
    let mut app1 = App::new(
        "Bose NC 700 HP".into(),
        "16000 Hz · 1ch · f32".into(),
        "v4.2.0".into(),
        "test".into(),
        PowerMode::Auto,
        false,
    );
    app1.train_cfg = TrainUiConfig {
        personal_dir: Some(tmp.path().to_path_buf()),
        ..TrainUiConfig::default()
    };
    app1.live_learn.cfg.auto_pull = false;
    app1.live_learn
        .set_enabled(true, &app1.train_cfg, None, &app1.source, 1_000);
    let dir = app1.live_learn.profile_dir.clone().unwrap();
    let pcm = synthetic_pcm(2.0);
    app1.live_learn.on_live_clip(
        1,
        0,
        pcm.len() as u64,
        "YESTERDAY WAS TO DAY",
        &[],
        &pcm,
        1_200,
    );
    app1.live_learn.flush_writer();
    let inbox = LiveInboxStore::open(&dir).unwrap();
    let score = LiveTeacherScore::from_inference(
        &inbox.captures()[0],
        "thewhisper-large-v3-turbo",
        "2495b5a00a3bafe2f9320f99ca8913201f6a7b91",
        "int8",
        "Yesterday was today.",
        0.95,
        0.88,
        Some(0.01),
        1.0,
        250,
        1_500,
    );
    LiveInboxStore::append_teacher_score(&dir, &score).unwrap();
    app1.live_learn.shutdown();

    // Session 2 starts with Live Learn OFF, presses [d] to lazily inspect pending diffs.
    let mut app2 = App::new(
        "Bose NC 700 HP".into(),
        "16000 Hz · 1ch · f32".into(),
        "v4.2.0".into(),
        "test".into(),
        PowerMode::Auto,
        false,
    );
    app2.train_cfg = TrainUiConfig {
        personal_dir: Some(tmp.path().to_path_buf()),
        ..TrainUiConfig::default()
    };
    app2.now_ms = 5_000;
    let outcome = super::dispatch_live_learn_key(
        KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE),
        &mut app2,
    );
    assert!(outcome.is_some());
    assert!(!app2.live_learn.active, "[d] must not arm live recording");
    assert!(app2.live_learn.drawer_open);
    assert_eq!(app2.live_learn.pending_diffs.len(), 1);
    // Session 2's segment_id=1 must NOT inherit session 1's badge!
    assert!(!app2.live_learn.segment_badges.contains_key(&1));

    // Accept with [t], then undo with [u] -> restored cleanly to pending_diffs!
    app2.live_learn
        .handle_drawer_key(KeyEvent::new(KeyCode::Char('t'), KeyModifiers::NONE), 5_100);
    assert!(app2.live_learn.pending_diffs.is_empty());
    assert_eq!(app2.live_learn.profile_train_count, 1);
    let undo = app2
        .live_learn
        .handle_drawer_key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::NONE), 5_200);
    assert!(undo.toast.as_deref().is_some_and(|t| t.contains("Undid")));
    assert_eq!(app2.live_learn.pending_diffs.len(), 1);
    assert_eq!(app2.live_learn.profile_train_count, 0);

    // Close [d] and render [D] Teacher Model Inventory overlay with synthetic rows.
    app2.live_learn.close_drawer(5_300);
    app2.live_learn.models_overlay_open = true;
    app2.live_learn.model_rows = vec![super::TeacherModelRow {
        rank: 2,
        alias: "thewhisper-large-v3-turbo".into(),
        wer_pct: 5.65,
        approx_gib: 3.05,
        license: "CC-BY-4.0".into(),
        arch: "whisper".into(),
        native_rust_supported: true,
        status: "ready".into(),
        error: None,
    }];
    let mut term = Terminal::new(TestBackend::new(120, 32)).unwrap();
    let mut renderer = Renderer::default();
    term.draw(|f| renderer.draw(f, &app2)).unwrap();
    let screen = buffer_text(&term);
    assert!(screen.contains("OFFLINE TEACHER MODELS"));
    assert!(screen.contains("READY"));
    assert!(screen.contains("thewhisper-large-v3-turbo"));
}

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
    app.live_learn.cfg.auto_pull = false;
    app.live_learn
        .set_enabled(true, &app.train_cfg, None, &app.source, 1_000);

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
    assert_eq!(app.live_learn.visible_snippets.len(), 1);
    assert_eq!(
        app.live_learn.visible_snippets[0].capture.low_conf_words,
        vec!["JANKER"]
    );

    // Cockpit renders inline `⚠ LOW 44%` chip immediately.
    let mut term = Terminal::new(TestBackend::new(120, 32)).unwrap();
    let mut renderer = Renderer::default();
    term.draw(|f| renderer.draw(f, &app)).unwrap();
    assert!(buffer_text(&term).contains("LOW 44%"));

    // Open [d] -> [2] Low Conf shows the 44% clip; [3] All shows both clips sorted lowest conf first!
    app.live_learn.open_drawer(2_000);
    app.live_learn
        .handle_drawer_key(KeyEvent::new(KeyCode::Char('3'), KeyModifiers::NONE), 2_050);
    assert_eq!(app.live_learn.visible_snippets.len(), 2);
    assert_eq!(
        app.live_learn.visible_snippets[0].capture.fast_text,
        "RUN JANKER AUDIT"
    );

    // Press [e] on the unscored low-conf snippet, fix "JANKER" -> "Jankurai", save to ledger!
    app.live_learn
        .handle_drawer_key(KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE), 2_100);
    app.live_learn
        .handle_drawer_key(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE), 2_150);
    assert!(app.live_learn.editing);
    app.live_learn.edit_buf = "Run Jankurai audit".into();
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
    app.live_learn.cfg.auto_pull = false;
    app.live_learn
        .set_enabled(true, &app.train_cfg, None, &app.source, 1_000);
    app.live_learn.models_overlay_open = true;
    app.live_learn.model_rows = vec![
        super::TeacherModelRow {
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
        super::TeacherModelRow {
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
    app.live_learn.open_drawer(3_100);
    let mut term = Terminal::new(TestBackend::new(120, 32)).unwrap();
    let mut renderer = Renderer::default();
    term.draw(|f| renderer.draw(f, &app)).unwrap();
    let screen = buffer_text(&term);
    assert!(screen.contains("★2/2"));
    assert!(screen.contains("2/2 teachers agree"));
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
    app.live_learn.hf_auth = Some(super::HfTokenUiStatus {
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
