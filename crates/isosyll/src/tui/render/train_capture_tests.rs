//! Capture safety and complete-label regressions retained from the Mac implementation.
use crate::tui::{app::App, render::Renderer, scheduler::PowerMode, tiers::ViewMode};
use ratatui::{backend::TestBackend, Terminal};

#[test]
fn bose_bandwidth_advisory_and_partial_match_autoaccept_with_obvious_go_back() {
    use ultra_personal::{
        acceptance_score, align_words, char_similarity, normalise_words, AcousticSignature,
        ProfileStore,
    };
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let device = ultra_personal::DeviceIdentity {
        os: "macos".into(),
        backend: "mic".into(),
        device_id: Some("isolated-bose-fixture".into()),
        device_name: "Bose QuietComfort Ultra Headphones".into(),
        sample_rate_hz: 16_000,
        channels: 1,
        sample_format: "i16".into(),
        channel_policy: "mono".into(),
    };
    let tones = |frequencies: &[f32]| -> Vec<i16> {
        (0..48_000)
            .map(|i| {
                let time = i as f32 / 16_000.0;
                let value: f32 = frequencies
                    .iter()
                    .map(|frequency| (std::f32::consts::TAU * frequency * time).sin())
                    .sum();
                (value / frequencies.len() as f32 * 8_000.0) as i16
            })
            .collect()
    };
    let store = ProfileStore::new(&root);
    let mut profile = store
        .open_or_create_for_device("fixture", device.clone(), 1)
        .unwrap();
    let mut signature = AcousticSignature::measure_pcm16k(&tones(&[400.0, 1200.0, 3900.0, 7000.0]));
    signature.sample_count = 5;
    profile.acoustic = Some(signature);
    store.save_profile(&profile).unwrap();
    let mut app = App::new(
        device.device_name.clone(),
        "16000 Hz mono".into(),
        "fixture".into(),
        "fixture".into(),
        PowerMode::Auto,
        true,
    );
    app.train_cfg.personal_dir = Some(root);
    app.train_cfg.profile = Some(profile.profile_id);
    app.train_device = Some(device);
    app.ensure_train_session(0);
    app.set_view(ViewMode::Train);
    let train = app.train.as_mut().unwrap();
    train.mark_presented();
    train.mark_source_ready(1);
    let context = train.capture_context(1).unwrap();
    let original = context.prompts[0].clone();
    let words: Vec<_> = original.spoken_text.split_whitespace().collect();
    let hypothesis = words[..(words.len() * 3 / 4).max(1)].join(" ");
    train.on_live_partial(&hypothesis);
    let alignment = align_words(
        &normalise_words(&original.spoken_text),
        &normalise_words(&hypothesis),
    );
    let score = acceptance_score(
        alignment.edits.similarity(),
        char_similarity(&original.spoken_text, &hypothesis),
    );
    assert_eq!(train.live_similarity(), score);
    assert!(score > 0.30 && score < 0.90);
    let mut terminal = Terminal::new(TestBackend::new(120, 32)).unwrap();
    let mut renderer = Renderer::default();
    terminal.draw(|frame| renderer.draw(frame, &app)).unwrap();
    let text: String = terminal
        .backend()
        .buffer()
        .content()
        .iter()
        .map(|cell| cell.symbol())
        .collect();
    assert!(text.contains(&format!("Match: {:.1}%", score * 100.0)));
    assert!(text.contains(">30% auto-accept"));
    assert!(text.contains("u/Backspace undo/go back"));
    assert!(text.contains("READ 1/2"));
    let train = app.train.as_mut().unwrap();
    train
        .on_context_segment_complete(
            &context,
            1,
            48_001,
            0,
            false,
            false,
            &hypothesis,
            tones(&[400.0, 1200.0]),
            100,
        )
        .unwrap();
    assert!(matches!(
        train.match_state(),
        ultra_personal::ProfileMatchState::AcousticAdvisory { .. }
    ));
    assert_eq!(train.pending_saves().len(), 1);
    assert_eq!(train.top_prompt().unwrap().id, original.id);
    assert_eq!(train.current_read_number(), 2);
    terminal.draw(|frame| renderer.draw(frame, &app)).unwrap();
    let text: String = terminal
        .backend()
        .buffer()
        .content()
        .iter()
        .map(|cell| cell.symbol())
        .collect();
    assert!(text.contains("READ 2/2"));
    let train = app.train.as_mut().unwrap();
    assert!(train.undo_latest(101).unwrap());
    assert!(train.pending_saves().is_empty());
    assert_eq!(train.top_prompt().unwrap().id, original.id);
    assert_eq!(train.current_read_number(), 1);
    assert_eq!(train.session_saved(), 0);
}

#[test]
fn prompt_draw_ack_rejects_overlays_tiny_terminal_and_clipped_labels() {
    let tmp = tempfile::tempdir().unwrap();
    let mut app = App::new(
        "fixture".into(),
        "fixture".into(),
        "fixture".into(),
        "fixture".into(),
        PowerMode::Auto,
        true,
    );
    app.train_cfg.personal_dir = Some(tmp.path().canonicalize().unwrap());
    app.train_device = Some(ultra_personal::DeviceIdentity {
        os: "macos".into(),
        backend: "fixture".into(),
        device_id: Some("render-ack-fixture".into()),
        device_name: "fixture".into(),
        sample_rate_hz: 16_000,
        channels: 1,
        sample_format: "i16".into(),
        channel_policy: "mono".into(),
    });
    app.ensure_train_session(0);
    app.set_view(ViewMode::Train);
    let mut renderer = Renderer::default();
    let mut large = Terminal::new(TestBackend::new(160, 40)).unwrap();
    large.draw(|frame| renderer.draw(frame, &app)).unwrap();
    assert!(renderer.train_prompt_drawn);
    let mut standard = Terminal::new(TestBackend::new(80, 24)).unwrap();
    standard.draw(|frame| renderer.draw(frame, &app)).unwrap();
    assert!(
        renderer.train_prompt_drawn,
        "starter labels must fit the standard terminal: {:?}",
        standard.backend().buffer()
    );
    app.help = true;
    large.draw(|frame| renderer.draw(frame, &app)).unwrap();
    assert!(!renderer.train_prompt_drawn);
    app.help = false;
    app.visual_drawer = true;
    large.draw(|frame| renderer.draw(frame, &app)).unwrap();
    assert!(!renderer.train_prompt_drawn);
    app.visual_drawer = false;
    app.train_profile_overlay = true;
    large.draw(|frame| renderer.draw(frame, &app)).unwrap();
    assert!(!renderer.train_prompt_drawn);
    app.train_profile_overlay = false;
    let mut tiny = Terminal::new(TestBackend::new(40, 10)).unwrap();
    tiny.draw(|frame| renderer.draw(frame, &app)).unwrap();
    assert!(!renderer.train_prompt_drawn);
    let mut clipped = Terminal::new(TestBackend::new(50, 14)).unwrap();
    clipped.draw(|frame| renderer.draw(frame, &app)).unwrap();
    assert!(!renderer.train_prompt_drawn);
}

#[test]
fn exhausted_starter_bank_refills_and_generated_labels_fit_standard_terminal_sizes() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let device = ultra_personal::DeviceIdentity {
        os: "macos".into(),
        backend: "synthetic".into(),
        device_id: Some("continuous-render-fixture".into()),
        device_name: "Fixture microphone".into(),
        sample_rate_hz: 16_000,
        channels: 1,
        sample_format: "i16".into(),
        channel_policy: "mono".into(),
    };
    let store = ultra_personal::ProfileStore::new(&root);
    let profile = store
        .open_or_create_for_device("fixture", device.clone(), 1)
        .unwrap();
    let mut ledger =
        ultra_personal::ProfileLedger::open(store.profile_dir(&profile.profile_id).unwrap())
            .unwrap();
    for prompt in ultra_personal::builtin_starter_prompts() {
        ledger.append_skip(&prompt.id, 1).unwrap();
    }
    drop(ledger);
    let mut app = App::new(
        "fixture".into(),
        "fixture".into(),
        "fixture".into(),
        "fixture".into(),
        PowerMode::Auto,
        true,
    );
    app.train_cfg.personal_dir = Some(root);
    app.train_cfg.profile = Some(profile.profile_id);
    app.train_device = Some(device);
    app.ensure_train_session(0);
    app.set_view(ViewMode::Train);
    for _ in 0..12 {
        let train = app.train.as_ref().unwrap();
        assert!(
            train.top_prompt().unwrap().source.starts_with("gen_")
                || train
                    .top_prompt()
                    .unwrap()
                    .source
                    .starts_with("generated_reading_v1:")
        );
        assert_eq!(train.lookahead_prompts().count(), 2);
        for (width, height) in [(80, 24), (120, 34), (160, 48)] {
            let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
            let mut renderer = Renderer::default();
            terminal.draw(|frame| renderer.draw(frame, &app)).unwrap();
            assert!(
                renderer.train_prompt_drawn,
                "generated labels clipped at {width}x{height}"
            );
            let text: String = terminal
                .backend()
                .buffer()
                .content()
                .iter()
                .map(|cell| cell.symbol())
                .collect();
            assert!(text.contains("AUTO-REFILL"));
            assert!(text.contains("On disk: 0"));
            assert!(text.contains("Session: 0"));
            assert!(!text.contains("QUEUE COMPLETE"));
        }
        app.train.as_mut().unwrap().skip_top(1).unwrap();
    }
}

#[test]
fn nested_lookahead_text_cannot_acknowledge_its_clipped_reading() {
    let app = App::new(
        "fixture".into(),
        "fixture".into(),
        "fixture".into(),
        "fixture".into(),
        PowerMode::Auto,
        true,
    );
    let palette = crate::tui::theme::Palette::for_app(&app);
    let prompt = |text: &str| {
        ultra_personal::PromptItem::new(
            ultra_personal::PromptTier::PersonalDomain,
            "fixture",
            text,
            text,
            None,
        )
    };
    let first = prompt("Our engineering department should thoroughly consider the upcoming migration strategy using internationalization interoperability characterization documentation practices.");
    let second =
        prompt("internationalization interoperability characterization documentation practices.");
    assert!(first.display_text.contains(&second.display_text));
    for (width, expected) in [(80, false), (160, true)] {
        let mut terminal = Terminal::new(TestBackend::new(width, 6)).unwrap();
        let mut acknowledged = false;
        terminal
            .draw(|frame| {
                let area = frame.area();
                acknowledged = super::super::prompts::draw_lookahead_items(
                    frame,
                    area,
                    palette,
                    &[&first, &second],
                );
            })
            .unwrap();
        assert_eq!(
            acknowledged, expected,
            "per-prompt visibility at {width} columns"
        );
    }
}
