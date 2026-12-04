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
    (plain_buffer(&buffer), buffer)
}

fn plain_buffer(buffer: &ratatui::buffer::Buffer) -> String {
    use unicode_width::UnicodeWidthStr;
    let mut text = String::new();
    for y in buffer.area.y..buffer.area.bottom() {
        let mut line = String::new();
        let mut x = buffer.area.x;
        while x < buffer.area.right() {
            let symbol = buffer[(x, y)].symbol();
            line.push_str(symbol);
            // Buffer continuation cells occupy screen columns already covered by this symbol.
            x = x.saturating_add(UnicodeWidthStr::width(symbol).max(1) as u16);
        }
        assert_eq!(
            UnicodeWidthStr::width(line.as_str()),
            usize::from(buffer.area.width),
            "plain preview row changed terminal display width"
        );
        text.push_str(&line);
        text.push('\n');
    }
    text
}

fn ansi_buffer(buffer: &ratatui::buffer::Buffer) -> Vec<u8> {
    use ratatui::backend::{Backend, CrosstermBackend};
    // Opt-in test artifacts preserve the buffer's colors even when CI stdout is redirected.
    // Monochrome fixtures already contain only Reset colors, so they remain monochrome.
    crossterm::style::force_color_output(true);
    let mut ansi = b"\x1b[?1049h\x1b[H".to_vec();
    {
        let empty = ratatui::buffer::Buffer::empty(buffer.area);
        let mut backend = CrosstermBackend::new(&mut ansi);
        backend
            .draw(empty.diff(buffer).into_iter())
            .expect("ANSI preview from terminal buffer diff");
        Backend::flush(&mut backend).expect("ANSI preview flush");
    }
    ansi.extend_from_slice(b"\x1b[?25l");
    ansi
}

fn export_preview(
    name: &str,
    width: u16,
    height: u16,
    text: &str,
    buffer: &ratatui::buffer::Buffer,
) {
    let Some(directory) = std::env::var_os("ISOSYLL_RENDER_ARTIFACTS") else {
        return;
    };
    let directory = std::path::Path::new(&directory);
    std::fs::create_dir_all(directory).expect("preview directory");
    let stem = format!("{name}-{width}x{height}");
    std::fs::write(directory.join(format!("{stem}.txt")), text).expect("plain preview");
    let ansi = ansi_buffer(buffer);
    std::fs::write(directory.join(format!("{stem}.ansi")), ansi).expect("ANSI preview");
    std::fs::write(
        directory.join(format!("{stem}.json")),
        serde_json::json!({
            "kind":"deterministic-ratatui-preview", "columns":width, "rows":height,
            "text_sha256":format!("{:x}",Sha256::digest(text.as_bytes())),
            "source":"actual TestBackend terminal Buffer::diff serialized with color-preserving CrosstermBackend",
            "gui_terminal_screenshot":false, "live_session_capture":false,
        })
        .to_string(),
    )
    .expect("preview provenance");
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
    app.scroll_page(-1, 100_000);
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

fn resource_fixture(no_color: bool) -> App {
    use crate::monitor::{RawCounters, ResourceSnapshot};
    let mut app = fixture(no_color);
    app.warning.clear();
    app.configured_workers = 4;
    app.resources.totals.joules = Some(26.125);
    app.resources.totals.gaps = 2;
    app.resources.totals.peak_rss_bytes = Some(128 * 1_024 * 1_024);
    app.resources.samples.push_back(ResourceSnapshot {
        elapsed_ns: 3_000_000_000,
        raw: Some(RawCounters {
            cpu_ns: 300_000_000,
            energy_nj: Some(26_125_000_000),
            rss_bytes: Some(128 * 1_024 * 1_024),
            logical_cpus: Some(16),
            source: "test process counter".into(),
            ..Default::default()
        }),
        cpu_percent: Some(175.0),
        core_equivalents: Some(1.75),
        watts: Some(1.25),
        interval_s: Some(3.0),
        age_s: 5.7,
        energy_age_s: 5.7,
        energy_available: true,
        ..Default::default()
    });
    app
}

#[test]
fn app_cpu_energy_and_resources_stay_visible_at_all_supported_sizes() {
    for (width, height) in [(160, 48), (120, 34), (80, 24)] {
        let (text, buffer) = snapshot(width, height, &resource_fixture(false));
        export_preview("resources-stale-color", width, height, &text, &buffer);
        let (mono, mono_buffer) = snapshot(width, height, &resource_fixture(true));
        export_preview("resources-stale-mono", width, height, &mono, &mono_buffer);
        for expected in [
            "App CPU energy · OS estimate",
            "W 1.250",
            "J 26.125",
            "CPU 175.0%",
            "cores 1.75",
            "RSS 128 MiB",
            "CPUs 16",
            "workers 4",
            "STALE 5.7s",
            "gaps 2",
            "ASR",
        ] {
            assert!(
                text.contains(expected),
                "missing {expected} at {width}x{height}:\n{text}"
            );
        }
        let mut missing = resource_fixture(false);
        missing.resources = Default::default();
        let (text, buffer) = snapshot(width, height, &missing);
        export_preview("resources-missing", width, height, &text, &buffer);
        assert!(text.contains("W —"));
        assert!(text.contains("J —"));
        assert!(text.contains("measurement age unavailable"));
    }
}

#[test]
fn history_navigation_and_charts_fit_and_preserve_monochrome() {
    use crate::monitor::SavedSession;
    let mut app = resource_fixture(false);
    app.toggle_resources();
    app.set_saved_sessions(vec![SavedSession {
        id: "saved-fixture".into(),
        path: "fixture.jsonl".into(),
        ..Default::default()
    }]);
    for (width, height) in [(160, 48), (120, 34), (80, 24)] {
        let (text, buffer) = snapshot(width, height, &app);
        export_preview("history-color", width, height, &text, &buffer);
        for expected in [
            "RESOURCE HISTORY",
            "POWER / W",
            "CPU / %",
            "MEMORY / RSS",
            "interval 3.00s",
            "wakes",
            "pending",
        ] {
            assert!(
                text.contains(expected),
                "missing {expected} at {width}x{height}:\n{text}"
            );
        }
        app.no_color = true;
        let (mono_text, buffer) = snapshot(width, height, &app);
        export_preview("history-mono", width, height, &mono_text, &buffer);
        assert_eq!(text, mono_text);
        assert!(buffer
            .content
            .iter()
            .all(|cell| cell.fg == Color::Reset && cell.bg == Color::Reset));
        app.no_color = false;
    }
    assert_eq!(app.select_resource_session(1), Some("fixture.jsonl".into()));
    assert!(app.history_loading);
    let (loading, _) = snapshot(80, 24, &app);
    assert!(loading.contains("saved-fixture"));
    assert!(loading.contains("Loading saved metrics"));
    assert!(!loading.contains("POWER / W"));
    app.saved_resources = Some(Default::default());
    app.history_loading = false;
    let (saved, _) = snapshot(80, 24, &app);
    assert!(saved.contains("POWER / W · unavailable"));
    assert!(saved.contains("W 1.250")); // Live monitor remains visible above saved charts.
    assert_eq!(app.select_resource_session(-1), None);
    assert!(!app.history_loading);
    assert_eq!(app.saved_selected, 0);
}

#[test]
fn energy_age_and_unconfirmed_zero_are_independent_of_fresh_cpu_counters() {
    let mut app = resource_fixture(false);
    let sample = app.resources.samples.back_mut().expect("sample");
    sample.age_s = 0.0;
    sample.energy_age_s = 9.2;
    let (text, _) = snapshot(80, 24, &app);
    assert!(text.contains("measurement age 0.0s / energy STALE 9.2s"));
    let sample = app.resources.samples.back_mut().expect("sample");
    sample.energy_available = false;
    sample.raw.as_mut().expect("raw").energy_nj = Some(0);
    sample.watts = Some(0.0);
    app.resources.totals.joules = None;
    let (text, _) = snapshot(80, 24, &app);
    assert!(text.contains("W — · J — · unavailable"));
    assert!(!text.contains("W 0.000"));
}

#[test]
fn preview_export_preserves_wide_symbols_display_columns_and_true_color() {
    use ratatui::buffer::Buffer;
    use ratatui::layout::Rect;
    use ratatui::style::Style;
    use unicode_width::UnicodeWidthStr;
    let mut buffer = Buffer::empty(Rect::new(0, 0, 10, 1));
    buffer.set_string(0, 0, "猫a 👩‍💻", Style::default().fg(Color::Rgb(12, 34, 56)));
    let plain = plain_buffer(&buffer);
    assert_eq!(UnicodeWidthStr::width(plain.trim_end_matches('\n')), 10);
    assert!(plain.starts_with("猫a 👩‍💻"));
    let empty = Buffer::empty(buffer.area);
    let updates = empty.diff(&buffer);
    assert!(
        !updates.iter().any(|(x, _, _)| *x == 1 || *x == 5),
        "wide-symbol continuation placeholders must not be emitted"
    );
    let ansi = String::from_utf8(ansi_buffer(&buffer)).expect("UTF8 ANSI preview");
    assert!(
        ansi.contains("38;2;12;34;56"),
        "redirected preview lost its true-color foreground"
    );
    assert!(ansi.contains("猫"));
    assert!(ansi.contains("👩‍💻"));
}

#[test]
fn all_visual_tiers_views_and_sizes_render_deterministically_without_panics() {
    use crate::tui::theme::{ColormapKind, ThemeKind};
    use crate::tui::tiers::{ViewMode, VisualTier, WaterfallMode, WaveGlyph};
    use ultra_engine::telemetry::{
        ArchSummary, AttentionHeadView, AttentionSnapshot, BeamCandidateView, BeamSnapshot,
        CommitTrace, KvOccupancy, LayerStat, PhaseProfile,
    };

    let mut app = resource_fixture(false);
    app.arch = ArchSummary {
        n_blocks: 16,
        lower: 4,
        mid: 8,
        fin: 4,
        d: 384,
        heads: 6,
        left: 128,
        chunk: 4,
        isa: "AVX2+FMA".into(),
        precision: "int8".into(),
    };
    app.kv = KvOccupancy {
        kv_len: 96,
        capacity: 128,
        kv_int8: true,
        encoder_frame: 240,
        mid_kv_len: 48,
        mid_capacity: 64,
    };
    app.beam = BeamSnapshot {
        shared_prefix: "HELLO".into(),
        candidates: vec![
            BeamCandidateView {
                token_ids: vec![1, 2],
                text: "HELLO WORLD".into(),
                score: -1.2,
                relative_mass: 0.78,
            },
            BeamCandidateView {
                token_ids: vec![1, 3],
                text: "HELLO WORD".into(),
                score: -2.4,
                relative_mass: 0.22,
            },
        ],
        top2_margin: Some(1.2),
        configured_width: 12,
        active_width: 2,
        non_blank_step: true,
    };
    app.layer_stats = (0..18)
        .map(|stage_id| LayerStat {
            stage_id,
            rate_div: if (5..=12).contains(&stage_id) { 2 } else { 1 },
            rms: 0.85,
            peak_abs: 2.1,
            update_ratio: 0.42,
            novelty: 0.31,
            sparsity: 0.14,
            bands: [0.5; 16],
            block_ns: 280_000,
        })
        .collect();
    app.phase_delta = PhaseProfile {
        ns: [
            100_000, 50_000, 80_000, 420_000, 40_000, 30_000, 150_000, 60_000, 70_000,
        ],
    };
    app.last_commit = Some(CommitTrace {
        provisional: "HELLO CAT".into(),
        committed: "HELLO WORLD".into(),
        revised: true,
        first_width: 16,
        final_width: 48,
        selected_hyp: 0,
        wall_ms: 21.4,
        cpu_ms: 19.8,
    });
    app.push_attention(AttentionSnapshot {
        layer: 3,
        rate_div: 1,
        nk: 64,
        heads: (0..6)
            .map(|head| AttentionHeadView {
                head,
                weights: vec![1.0 / 64.0; 64],
                entropy_bits: 4.0,
                peak_lag_ms: head as f32 * 80.0,
            })
            .collect(),
    });
    for _ in 0..16 {
        app.push_spectrum(&[0.65; 80]);
    }

    for tier in VisualTier::ALL {
        app.set_tier(tier);
        for view in ViewMode::ALL {
            app.set_view(view);
            for &(w, h) in &[(40, 12), (80, 24), (120, 36), (160, 50)] {
                let (text, _) = snapshot(w, h, &app);
                assert!(!text.is_empty());
            }
        }
    }
    // Exercise Drawer, Sweep, Blocks, all Themes & Colormaps, and monochrome parity.
    app.set_view(ViewMode::Cockpit);
    app.set_tier(VisualTier::V5Cinema);
    app.waterfall_mode = WaterfallMode::Sweep;
    app.wave_glyph = WaveGlyph::Blocks;
    app.visual_drawer = true;
    for theme in ThemeKind::ALL {
        app.theme = theme;
        for cmap in ColormapKind::ALL {
            app.colormap = cmap;
            let (text, _) = snapshot(120, 36, &app);
            assert!(text.contains("VISUAL SETTINGS"));
        }
    }
    app.no_color = true;
    let (_, mono_buf) = snapshot(120, 36, &app);
    assert!(mono_buf
        .content
        .iter()
        .all(|cell| cell.fg == Color::Reset && cell.bg == Color::Reset));
}

#[test]
fn live_phonemes_render_under_text_and_toggle() {
    let mut app = fixture(false);
    app.apply(UiEvent::Phones {
        id: 0,
        phones: "HH EH1 L OW0 W ER1 L D".into(),
    });
    app.apply(UiEvent::Phones {
        id: 1,
        phones: "K AE0 F EY1".into(),
    });
    // Low-power default: phonemes stay OFF until explicitly enabled.
    assert!(!app.show_phonemes);
    let (default_off, _) = snapshot(100, 28, &app);
    assert!(!default_off.contains("/HH EH1 L OW0 W ER1 L D/"));
    assert!(!default_off.contains("/K AE0 F EY1/"));

    app.toggle_phonemes();
    assert!(app.show_phonemes);

    let (with_phones, _) = snapshot(100, 28, &app);
    assert!(
        with_phones.contains("/HH EH1 L OW0 W ER1 L D/"),
        "expected committed segment phonemes in transcript:\n{with_phones}"
    );
    assert!(
        with_phones.contains("/K AE0 F EY1/"),
        "expected live segment phonemes in transcript:\n{with_phones}"
    );

    app.set_view(ViewMode::Night);
    let (voice_with_phones, _) = snapshot(100, 28, &app);
    assert!(
        voice_with_phones.contains("/K AE0 F EY1/"),
        "expected live segment phonemes in voice/night view:\n{voice_with_phones}"
    );

    app.toggle_phonemes();
    assert!(!app.show_phonemes);
    app.set_view(ViewMode::Cockpit);
    let (hidden, _) = snapshot(100, 28, &app);
    assert!(!hidden.contains("/HH EH1 L OW0 W ER1 L D/"));
    assert!(!hidden.contains("/K AE0 F EY1/"));
}

#[path = "tests/order.rs"]
mod order;
