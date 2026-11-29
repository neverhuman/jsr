//! Deterministic renderer snapshots and Unicode/compact-layout witnesses.

use super::transcript::wrap_spans;
use super::*;
use crate::tui::app::{UiEvent, MAX_SEGMENTS};
use crate::tui::scheduler::PowerMode;
use ratatui::backend::TestBackend;
use ratatui::text::Span;
use ratatui::Terminal;
use sha2::{Digest, Sha256};
use unicode_segmentation::UnicodeSegmentation;

fn fixture(no_color: bool) -> App {
    let mut app = App::new(
        "Built-in microphone".into(),
        "48,000 Hz / 2ch / f32".into(),
        "v4.2.0 / c4 + c16 B16".into(),
        "aarch64 NEON / fixture".into(),
        PowerMode::Auto,
        no_color,
    );
    app.true_color = true;
    app.apply(UiEvent::Partial {
        id: 0,
        text: "HELLO CAT".into(),
    });
    app.apply(UiEvent::Endpoint {
        id: 0,
        start_sample: 0,
        end_sample: 48_000,
        provisional: "HELLO CAT".into(),
        truncated: false,
    });
    app.apply(UiEvent::Final {
        id: 0,
        text: "HELLO WORLD".into(),
        wall_ms: 23.0,
    });
    app.apply(UiEvent::Partial {
        id: 1,
        text: "cafe\u{301} 猫 👩‍💻 is listening".into(),
    });
    app.apply(UiEvent::Endpoint {
        id: 1,
        start_sample: 48_000,
        end_sample: 96_000,
        provisional: "cafe\u{301} 猫 👩‍💻 is listening".into(),
        truncated: false,
    });
    app.apply(UiEvent::Warning(
        "Audio gap: input stopped; prior finals preserved".into(),
    ));
    app.metrics.process_cpu_percent = Some(17.5);
    app.metrics.rss_bytes = Some(128 * 1_024 * 1_024);
    app.metrics.chunk_p50_ms = 4.1;
    app.metrics.chunk_p95_ms = 7.2;
    app.signal.waveform = (0..160).map(|i| (i as f32 * 0.19).sin() * 0.6).collect();
    app.signal.peak = 0.6;
    app.signal.rms = 0.42;
    app
}

fn snapshot(width: u16, height: u16, app: &App) -> (String, ratatui::buffer::Buffer) {
    let mut terminal = Terminal::new(TestBackend::new(width, height)).expect("test backend");
    terminal.draw(|frame| draw(frame, app)).expect("render");
    let buffer = terminal.backend().buffer().clone();
    let mut text = String::new();
    for y in 0..height {
        for x in 0..width {
            text.push_str(buffer[(x, y)].symbol());
        }
        text.push('\n');
    }
    (text, buffer)
}

#[test]
fn responsive_snapshots_are_deterministic_and_monochrome_resets_all_cells() {
    for (width, height) in [(160, 48), (120, 34), (80, 24), (30, 8)] {
        let app = fixture(false);
        let (text, _) = snapshot(width, height, &app);
        let (repeat, _) = snapshot(width, height, &app);
        assert_eq!(text, repeat);
        assert!(text.contains("ISOSYLL"));
        assert!(text.contains("TRANSCRIPT"));
        assert!(text.contains("FINAL") || width < 50);
        assert!(text.contains("gap") || width < 50);
        assert!(!text.contains("confidence 9"));
        if width >= 80 {
            assert!(text.contains("cafe\u{301}"));
            assert!(text.contains("REFINING"));
        }
        let (mono_text, buffer) = snapshot(width, height, &fixture(true));
        assert_eq!(mono_text, text);
        assert!(buffer
            .content
            .iter()
            .all(|cell| cell.fg == Color::Reset && cell.bg == Color::Reset));
        let digest = format!("{:x}", Sha256::digest(text.as_bytes()));
        if let Some(directory) = std::env::var_os("ISOSYLL_RENDER_ARTIFACTS") {
            std::fs::create_dir_all(&directory).expect("snapshot directory");
            let path =
                std::path::Path::new(&directory).join(format!("render-{width}x{height}.txt"));
            std::fs::write(path, format!("sha256 {digest}\n{text}")).expect("snapshot artifact");
        }
    }
}

#[test]
fn unicode_wrap_stays_on_graphemes_and_display_columns() {
    let lines = wrap_spans(vec![Span::raw("a 猫 cafe\u{301} 👩‍💻")], 6);
    assert!(lines.iter().all(|line| line.width() <= 6));
    let joined: String = lines
        .iter()
        .flat_map(|line| line.spans.iter())
        .map(|span| span.content.as_ref())
        .collect();
    assert_eq!(joined, "a 猫 cafe\u{301} 👩‍💻");
    assert!(lines.iter().flat_map(|line| &line.spans).any(|span| span
        .content
        .graphemes(true)
        .any(|grapheme| grapheme == "e\u{301}")));
}

#[test]
fn scroll_reveals_older_segments_and_help_fits_small_terminals() {
    let mut app = fixture(false);
    for id in 2..50 {
        app.apply(UiEvent::Final {
            id,
            text: format!("FINAL SEGMENT {id}"),
            wall_ms: 1.0,
        });
    }
    let (latest, _) = snapshot(80, 24, &app);
    assert!(latest.contains("SEGMENT 49"));
    app.scroll_page(1, 100_000);
    let (older, _) = snapshot(80, 24, &app);
    assert!(older.contains("HELLO WORLD"));
    assert!(older.contains("SCROLLED"));
    app.help = true;
    for (width, height) in [(160, 48), (80, 24), (30, 8), (1, 1)] {
        snapshot(width, height, &app);
    }
    assert!(app.history.len() < MAX_SEGMENTS);
}

#[test]
fn spectrum_toggle_is_visible_at_eighty_columns() {
    let mut app = fixture(false);
    app.spectrum = true;
    app.push_spectrum(&[0.5; 64]);
    let (text, _) = snapshot(80, 24, &app);
    assert!(text.contains("SPECTRUM"));
    assert!(text.contains("TRANSCRIPT"));
}
