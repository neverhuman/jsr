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
    app.train_cfg.personal_dir = Some(tmp.path().to_path_buf());
    app.train_cfg.rate = RateBucket::Turbo;
    app.ensure_train_session(1_000);
    app.set_view(ViewMode::Train);

    // Simulate a fast speech capture entering the default-save Undo countdown!
    let top_text = app
        .train
        .as_ref()
        .unwrap()
        .top_prompt()
        .unwrap()
        .spoken_text
        .clone();
    let pcm: Vec<i16> = (0..28_800)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            ((2.0 * std::f32::consts::PI * 260.0 * t).sin() * 8_000.0) as i16
        })
        .collect();
    app.train
        .as_mut()
        .unwrap()
        .on_segment_complete(&top_text, pcm, 2_000)
        .unwrap();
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
    app.train_cfg.personal_dir = Some(tmp.path().to_path_buf());
    app.train_cfg.rate = RateBucket::All;
    app.ensure_train_session(1_000);
    app.set_view(ViewMode::Train);
    app.governor.set_requested(VisualTier::V5Cinema);
    app.true_color = !no_color;
    let top = app
        .train
        .as_ref()
        .unwrap()
        .top_prompt()
        .unwrap()
        .spoken_text
        .clone();
    let pcm = (0..28_800)
        .map(|i| ((i as f32 * std::f32::consts::TAU * 260.0 / 16_000.0).sin() * 8_000.0) as i16)
        .collect();
    let train = app.train.as_mut().unwrap();
    train.on_segment_complete(&top, pcm, 2_000).unwrap();
    train.flush_pending(3_000).unwrap();
    let partial = train
        .top_prompt()
        .unwrap()
        .spoken_text
        .split_whitespace()
        .take(4)
        .collect::<Vec<_>>()
        .join(" ");
    train.on_live_partial(&partial);
    app.now_ms = 4_000;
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
    for (width, height) in [(120, 32), (160, 48)] {
        let buffer = snapshot(&app, width, height);
        let text = plain(&buffer);
        assert!(text.contains("READ TOP PROMPT"));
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
        assert!(text.contains("READ TOP PROMPT"));
        assert!(text.contains("Keep"), "compact controls hidden");
        assert!(!text.contains("INPUT /"));
        assert!(!text.contains("PROFILE / RATE MIX"));
        export_fixture("train-compact", &buffer);
    }
    app.governor.set_requested(VisualTier::V0Stealth);
    let text = plain(&snapshot(&app, 160, 48));
    assert!(text.contains("READ TOP PROMPT"));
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
    let text = plain(&snapshot(&app, 120, 32));
    assert!(text.contains("Awaiting measured"));
    assert!(!text.contains("80 MEL"));
    app.train = None;
    app.toast = Some((
        "Self-Train init failed: fixture permission denied".into(),
        0,
    ));
    app.now_ms = 10_000; // Error detail must survive its temporary toast.
    let buffer = snapshot(&app, 120, 32);
    let text = plain(&buffer);
    assert!(text.contains("UNAVAILABLE"));
    assert!(text.contains("fixture permission denied"));
    assert!(text.contains("retry"));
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
        let top = train.top_prompt().unwrap().spoken_text.clone();
        // Match the fixture's enrolled acoustic signature; unrelated tones trigger profile drift.
        let sample_count = (top.split_whitespace().count() * 16_000 / 3).max(32_000);
        let pcm = (0..sample_count)
            .map(|sample| {
                ((sample as f32 * std::f32::consts::TAU * 260.0 / 16_000.0).sin() * 8_000.0) as i16
            })
            .collect();
        train.mark_presented();
        train
            .on_segment_complete(&top, pcm, 5_000 + i * 1_000)
            .unwrap();
        assert_eq!(
            train.flush_pending(5_500 + i * 1_000).unwrap(),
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

#[test]
fn train_scores_view_ranks_issues_first_shows_unscored_and_rerecords_to_top() {
    use crossterm::event::{KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
    use ultra_personal::{TeacherCheckCache, TeacherCheckRecord};

    let (_tmp, mut app) = fixture(false);
    let base_text = plain(&snapshot(&app, 140, 32));
    assert!(base_text.contains("[s] Scores"), "missing [s] Scores hint");

    // Capture 2 clips and commit them to the profile ledger.
    let mut recorded_prompts = Vec::new();
    for i in 0..2u64 {
        let train = app.train.as_mut().unwrap();
        let top = train.top_prompt().unwrap().spoken_text.clone();
        recorded_prompts.push(top.clone());
        let sample_count = (top.split_whitespace().count() * 16_000 / 3).max(32_000);
        let pcm = (0..sample_count)
            .map(|s| ((s as f32 * std::f32::consts::TAU * 260.0 / 16_000.0).sin() * 8_000.0) as i16)
            .collect();
        train.mark_presented();
        train
            .on_segment_complete(&top, pcm, 6_000 + i * 2_000)
            .unwrap();
        assert_eq!(train.flush_pending(7_000 + i * 2_000).unwrap(), 1);
    }

    // Score only clip #2 with a severe misread; leave clip #1 unscored (in queue).
    let (dir, active) = {
        let train = app.train.as_ref().unwrap();
        (
            train.profile_dir().to_path_buf(),
            train.active_captures().unwrap(),
        )
    };
    assert!(active.len() >= 2);
    let bad = active.last().unwrap();
    let mut cache = TeacherCheckCache::open(&dir).unwrap();
    cache
        .append(TeacherCheckRecord::from_inference(
            bad.utt_id.clone(),
            bad.audio_sha256.clone(),
            "thewhisper-large-v3-turbo",
            "rev1",
            "exact",
            bad.spoken_text.clone(),
            "completely wrong words spoken here",
            false,
            0.91,
            0.80,
            -0.09,
            Some(0.02),
            1.0,
            Vec::new(),
            45,
            9_000,
        ))
        .unwrap();

    // Open `[s]` Review and verify worst issue ranks #0, unscored ranks #1.
    let train = app.train.as_ref().unwrap();
    let _ = app.train_scores.open_view(train, 10_000);
    assert!(app.train_scores.open);
    assert_eq!(app.train_scores.rows[0].utt_id, bad.utt_id);
    assert!(app.train_scores.rows[0].verdict.needs_spot_check());
    assert!(!app.train_scores.rows[1].is_scored);

    let buf = snapshot(&app, 140, 32);
    let rendered = plain(&buf);
    assert!(rendered.contains("RECORDINGS & TEACHER SCORES"));
    assert!(rendered.contains("MISREAD/CORR"));
    assert!(rendered.contains("UNSCORED (Q)"));

    // Mouse-click row #1 hitbox selects row #1 cleanly.
    let row1_rect = app
        .train_scores
        .hitboxes
        .borrow()
        .rows
        .iter()
        .find(|(idx, _)| *idx == 1)
        .unwrap()
        .1;
    let click = MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: row1_rect.x + 2,
        row: row1_rect.y,
        modifiers: KeyModifiers::NONE,
    };
    let _ = crate::tui::train_scores::dispatch_mouse(&mut app, click);
    assert_eq!(app.train_scores.selected, 1);

    // Select row #0 (the bad clip) and trigger Re-Record -> restores exact prompt to top & closes review!
    app.train_scores.selected = 0;
    let bad_prompt = bad.display_text.clone();
    let action = app
        .train_scores
        .trigger_rerecord(app.train.as_mut().unwrap(), 11_000);
    let _ = crate::tui::train_scores::apply_score_action(&mut app, action);
    assert!(!app.train_scores.open);
    assert_eq!(
        app.train
            .as_ref()
            .unwrap()
            .top_prompt()
            .unwrap()
            .display_text,
        bad_prompt
    );
}
