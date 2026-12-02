use ratatui::backend::TestBackend;
use ratatui::buffer::Buffer;
use ratatui::style::Color;
use ratatui::Terminal;
use ultra_personal::RateBucket;

use crate::tui::app::App;
use crate::tui::render::Renderer;
use crate::tui::scheduler::PowerMode;
use crate::tui::tiers::{ViewMode, VisualTier};
use crate::tui::timeline::{AudioBin, MelColumn};

fn device() -> ultra_personal::DeviceIdentity {
    ultra_personal::DeviceIdentity {
        os: "macos".into(),
        backend: "fixture".into(),
        device_id: Some("isolated-render-fixture".into()),
        device_name: "Shure MV7".into(),
        sample_rate_hz: 48000,
        channels: 1,
        sample_format: "i16".into(),
        channel_policy: "mono".into(),
    }
}

fn accept_top(app: &mut App, now_ms: u64) {
    let train = app.train.as_mut().unwrap();
    let text = train.top_prompt().unwrap().spoken_text.clone();
    let count = (text.split_whitespace().count() * 16_000 / 3).max(28_800);
    let pcm = (0..count)
        .map(|i| ((i as f32 * std::f32::consts::TAU * 260.0 / 16_000.0).sin() * 8_000.0) as i16)
        .collect();
    train.mark_presented();
    let fence = now_ms * 16 + 1;
    train.mark_source_ready(fence);
    let context = train.capture_context(fence).unwrap();
    let before = train.pending_saves().len();
    train
        .on_context_segment_complete(
            &context,
            fence,
            fence + count as u64,
            0,
            false,
            false,
            &text,
            pcm,
            now_ms,
        )
        .unwrap();
    assert_eq!(
        train.pending_saves().len(),
        before + 1,
        "{:?}",
        train.last_notice()
    );
}

#[test]
fn train_pane_renders_prompt_rate_and_undo_strip_cleanly() {
    let tmp = tempfile::tempdir().unwrap();
    let mut app = App::new(
        "Shure MV7".into(),
        "48000 Hz · 1ch · i16".into(),
        "v4.2.0".into(),
        "test".into(),
        PowerMode::Auto,
        false,
    );
    app.train_cfg.personal_dir = Some(tmp.path().canonicalize().unwrap());
    app.train_cfg.rate = RateBucket::Turbo;
    app.train_device = Some(device());
    app.ensure_train_session(1_000);
    app.set_view(ViewMode::Train);

    accept_top(&mut app, 2_000);
    app.now_ms = 3_200;

    let backend = TestBackend::new(120, 32);
    let mut term = Terminal::new(backend).unwrap();
    let mut renderer = Renderer::default();
    term.draw(|f| renderer.draw(f, &app)).unwrap();

    let buf = term.backend().buffer();
    let text: String = buf.content().iter().map(|c| c.symbol()).collect();
    assert!(text.contains("F7 SELF-TRAIN"), "missing train header");
    assert!(text.contains("TURBO"), "missing rate bucket badge");
    assert!(text.contains("UNDO"), "missing pending auto-save undo bar");
}

fn fixture(no_color: bool) -> (tempfile::TempDir, App) {
    let tmp = tempfile::tempdir().unwrap();
    let mut app = App::new(
        "Shure MV7".into(),
        "48000 Hz · 1ch · i16".into(),
        "v4.2.0".into(),
        "deterministic training fixture".into(),
        PowerMode::Auto,
        no_color,
    );
    app.train_cfg.personal_dir = Some(tmp.path().canonicalize().unwrap());
    app.train_cfg.rate = RateBucket::All;
    app.train_device = Some(device());
    app.ensure_train_session(1_000);
    app.set_view(ViewMode::Train);
    app.governor.set_requested(VisualTier::V5Cinema);
    app.true_color = !no_color;
    accept_top(&mut app, 2_000);
    let train = app.train.as_mut().unwrap();
    assert_eq!(train.flush_pending(8_000).unwrap(), 1);
    let partial = train
        .top_prompt()
        .unwrap()
        .spoken_text
        .split_whitespace()
        .take(4)
        .collect::<Vec<_>>()
        .join(" ");
    train.on_live_partial(&partial);
    app.now_ms = 8_000;
    app.metrics.audio_samples = 128_000;
    app.signal.peak = 0.62;
    app.signal.rms = 0.15;
    app.timeline.end_sample = 128_000;
    for i in 0..800_u64 {
        let time = i as f32 / 100.0;
        let speech = !(1.2..1.8).contains(&time) && !(4.5..5.2).contains(&time);
        let envelope = if speech {
            0.18 + 0.42 * (time * 3.8).sin().abs()
        } else {
            0.0
        };
        let start_sample = i * 160;
        let end_sample = start_sample + 160;
        app.timeline.audio.push_back(AudioBin {
            start_sample,
            end_sample,
            min: -envelope * 0.85,
            max: envelope,
            rms: envelope * 0.5,
            gate_open: speech,
        });
        let bins = (0..80)
            .map(|bin| {
                let f = bin as f32;
                let center = 17.0 + 8.0 * (time * 2.7).sin();
                let low = (-((f - center) / 4.0).powi(2)).exp();
                let mid = (-((f - 36.0 - time.sin() * 5.0) / 6.0).powi(2)).exp() * 0.7;
                let high = (-((f - 61.0) / 5.0).powi(2)).exp() * 0.35;
                (low + mid + high).min(1.0) * envelope
            })
            .collect();
        app.timeline.mel.push_back(MelColumn {
            start_sample,
            end_sample,
            bins,
        });
    }
    (tmp, app)
}

fn snapshot(app: &App, width: u16, height: u16) -> Buffer {
    let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
    let mut renderer = Renderer::default();
    terminal.draw(|frame| renderer.draw(frame, app)).unwrap();
    terminal.backend().buffer().clone()
}

fn plain(buffer: &Buffer) -> String {
    let mut text = String::new();
    for y in 0..buffer.area.height {
        for x in 0..buffer.area.width {
            text.push_str(buffer[(x, y)].symbol());
        }
        text.push('\n');
    }
    text
}

fn export_fixture(name: &str, buffer: &Buffer) {
    let Some(path) = std::env::var_os("ISOSYLL_RENDER_ARTIFACTS") else {
        return;
    };
    let directory = std::path::Path::new(&path);
    std::fs::create_dir_all(directory).unwrap();
    let stem = format!("{name}-{}x{}", buffer.area.width, buffer.area.height);
    std::fs::write(
        directory.join(format!("{stem}.svg")),
        crate::tui::export::buffer_to_svg(buffer),
    )
    .unwrap();
    std::fs::write(directory.join(format!("{stem}.txt")), plain(buffer)).unwrap();
    std::fs::write(
        directory.join(format!("{stem}.json")),
        serde_json::json!({
            "kind": "deterministic-ratatui-training-fixture",
            "columns": buffer.area.width, "rows": buffer.area.height,
            "source": "TestBackend rendered buffer; synthetic source-time acoustic measurements",
            "live_session_capture": false, "gui_terminal_screenshot": false,
            "model_training_or_accuracy_claim": false,
        })
        .to_string(),
    )
    .unwrap();
}

#[test]
fn rich_train_band_contains_measured_audio_mel_and_profile_rate_mix() {
    let (_tmp, app) = fixture(false);
    let before = app.train.as_ref().unwrap().session_saved();
    for (width, height) in [(120, 40), (160, 48)] {
        let buffer = snapshot(&app, width, height);
        let text = plain(&buffer);
        assert!(text.contains("READ 2/2"));
        assert!(text.contains("INPUT / 8.0s"));
        assert!(text.contains("80 MEL"));
        assert!(text.contains("RMS"));
        assert!(text.contains("PROFILE / RATE MIX"));
        assert!(text.contains("NORMAL"));
        assert!(
            buffer
                .content()
                .iter()
                .filter(|cell| matches!(cell.symbol(), "▀" | "▄"))
                .count()
                > 15,
            "measured MEL must render heatmap pixels, not only labels"
        );
        assert!(
            buffer.content().iter().any(|cell| cell
                .symbol()
                .chars()
                .any(|ch| ('\u{2801}'..='\u{28ff}').contains(&ch))),
            "actual source waveform missing"
        );
        export_fixture("train-rich", &buffer);
    }
    assert_eq!(app.train.as_ref().unwrap().session_saved(), before);
    assert_eq!(app.timeline.end_sample, 128_000);
}

#[test]
fn compact_and_stealth_train_preserve_prompt_and_controls_without_instrument_band() {
    let (_tmp, mut app) = fixture(false);
    for (width, height) in [(80, 24), (104, 32)] {
        let buffer = snapshot(&app, width, height);
        let text = plain(&buffer);
        assert!(text.contains("READ 2/2"));
        assert!(text.contains("Keep"), "compact controls hidden");
        assert!(!text.contains("INPUT /"));
        assert!(!text.contains("PROFILE / RATE MIX"));
        export_fixture("train-compact", &buffer);
    }
    app.governor.set_requested(VisualTier::V0Stealth);
    let text = plain(&snapshot(&app, 160, 48));
    assert!(text.contains("READ 2/2"));
    assert!(!text.contains("INPUT /"), "V0 should remain calm");
}

#[test]
fn monochrome_train_keeps_measured_shapes_and_resets_every_color() {
    let (_tmp, app) = fixture(true);
    let buffer = snapshot(&app, 160, 48);
    let text = plain(&buffer);
    assert!(text.contains("80 MEL"));
    assert!(buffer
        .content()
        .iter()
        .any(|cell| matches!(cell.symbol(), "▀" | "▄" | "█")));
    assert!(buffer
        .content()
        .iter()
        .all(|cell| cell.fg == Color::Reset && cell.bg == Color::Reset));
    export_fixture("train-mono", &buffer);
}

#[test]
fn absent_mel_and_failed_training_initialization_remain_informative() {
    let (_tmp, mut app) = fixture(false);
    app.timeline.mel.clear();
    let text = plain(&snapshot(&app, 120, 40));
    assert!(text.contains("Awaiting measured"));
    assert!(!text.contains("80 MEL"));
    app.train = None;
    app.train_error = Some("fixture permission denied".into());
    app.now_ms = 10_000; // Error detail must survive its temporary toast.
    let buffer = snapshot(&app, 120, 32);
    let text = plain(&buffer);
    assert!(text.contains("TRAINING PAUSED"));
    assert!(text.contains("fixture permission denied"));
    assert!(text.contains("Existing recordings remain retained"));
    assert!(!text.contains("INITIALIZING"));
    export_fixture("train-init-error", &buffer);
}

#[test]
fn probe_error_series_names_accepted_clip_scope_instead_of_learning_accuracy() {
    let (_tmp, mut app) = fixture(false);
    for i in 0..8 {
        let train = app.train.as_mut().unwrap();
        if !train.probe_wer_history().is_empty() {
            break;
        }
        accept_top(&mut app, 10_000 + i * 10_000);
        let train = app.train.as_mut().unwrap();
        assert_eq!(
            train.flush_pending(16_000 + i * 10_000).unwrap(),
            1,
            "fixture take was not accepted: {:?}",
            train.last_notice()
        );
    }
    assert!(!app.train.as_ref().unwrap().probe_wer_history().is_empty());
    let text = plain(&snapshot(&app, 160, 48));
    assert!(text.contains("Observed probe error"));
    assert!(text.contains("accepted clips"));
    assert!(!text.contains("Probe WER"));
}

#[test]
fn train_pane_shows_endless_bank_badge_and_bank_cycle_key() {
    let (_tmp, mut app) = fixture(false);
    let text = plain(&snapshot(&app, 140, 32));
    assert!(
        text.contains("BANK [Auto Mix]"),
        "missing endless bank badge"
    );
    assert!(text.contains("Left: ∞"), "missing endless left indicator");
    assert!(text.contains("[e] Bank"), "missing [e] Bank control hint");

    let next = app.train.as_mut().unwrap().cycle_prompt_category();
    assert_eq!(next, ultra_personal::PromptCategory::Questions);
    let text2 = plain(&snapshot(&app, 140, 32));
    assert!(
        text2.contains("BANK [Questions]"),
        "missing cycled Questions badge"
    );
}

#[path = "train_issue_review_tests.rs"]
mod issue_review_tests;

#[path = "train_capture_tests.rs"]
mod capture_tests;
