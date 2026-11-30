//! Deterministic, explicitly synthetic visual fixtures with source-time gaps.
use super::*;
use crate::tui::app::UiEvent;
use crate::tui::scheduler::PowerMode;
use crate::tui::theme::ColormapKind;
use crate::tui::tiers::{VisualTier, WaveGlyph};
use crate::tui::timeline::{AudioBin, LayerColumn, MelColumn, TimedAttention, WordMark};
use ratatui::backend::TestBackend;
use ratatui::buffer::Buffer;
use ratatui::style::Color;
use ratatui::Terminal;
use ultra_engine::telemetry::{AttentionHeadView, AttentionSnapshot, BeamCandidateView, LayerStat};

fn fixture(no_color: bool) -> App {
    let mut app = App::new(
        "FIXTURE DEMO — simulated observations".into(),
        "16 kHz mono".into(),
        "synthetic model".into(),
        "fixture".into(),
        PowerMode::Auto,
        no_color,
    );
    app.true_color = true;
    app.governor.set_requested(VisualTier::V5Cinema);
    app.colormap = ColormapKind::Ocean;
    app.arch.n_blocks = 16;
    app.arch.d = 384;
    app.arch.heads = 6;
    app.arch.precision = "INT8 fixture".into();
    app.arch.isa = "fixture".into();
    app.mel_source_is_engine = true;
    app.timeline.end_sample = 80_000;
    app.metrics.process_cpu_percent = Some(4.0);
    app.metrics.rss_bytes = Some(112 * 1_048_576);
    app.metrics.chunk_p50_ms = 5.1;
    for i in 0..500 {
        let speech = !(200..300).contains(&i);
        let amplitude = if speech {
            0.2 + 0.55 * ((i as f32 * 0.12).sin().abs())
        } else {
            0.0
        };
        app.timeline.audio.push_back(AudioBin {
            start_sample: i * 160,
            end_sample: (i + 1) * 160,
            min: -amplitude,
            max: amplitude * 0.93,
            rms: amplitude * 0.5,
            gate_open: speech,
        });
        let bins = (0..80)
            .map(|b| {
                if !speech {
                    return 0.0;
                }
                let b = b as f32;
                let shift = (i as f32 * 0.02).sin() * 4.0;
                let formants = (-((b - 12.0 - shift) / 5.0).powi(2)).exp() * 0.92
                    + (-((b - 34.0 + shift) / 6.0).powi(2)).exp() * 0.65
                    + (-((b - 59.0) / 8.0).powi(2)).exp() * 0.45;
                (formants * (0.55 + amplitude * 0.5)).clamp(0.0, 1.0)
            })
            .collect();
        app.timeline.mel.push_back(MelColumn {
            start_sample: i * 160,
            end_sample: (i + 1) * 160,
            bins,
        });
    }
    for i in 0..32u64 {
        let start = i * 2560;
        if (32_000..48_000).contains(&start) {
            continue;
        }
        let stats = (1..=16)
            .map(|layer| {
                let activity = 0.2 + 0.75 * ((i as f32 * 0.6 + layer as f32 * 0.2).sin().abs());
                LayerStat {
                    stage_id: layer,
                    rate_div: 1,
                    rms: activity * 3.0,
                    peak_abs: activity * 4.0,
                    update_ratio: activity * 1.5,
                    novelty: activity,
                    sparsity: 0.1,
                    bands: [activity; 16],
                    block_ns: 10_000,
                }
            })
            .collect();
        app.timeline.layers.push_back(LayerColumn {
            start_sample: start,
            end_sample: (start + 2560).min(80_000),
            stats,
        });
    }
    let raw: Vec<f32> = (0..64)
        .map(|i| (-((i as f32 - 48.0) / 12.0).powi(2)).exp())
        .collect();
    let sum: f32 = raw.iter().sum();
    app.timeline.attention = Some(TimedAttention {
        end_sample: 80_000,
        snapshot: AttentionSnapshot {
            layer: 15,
            rate_div: 1,
            nk: 64,
            heads: vec![AttentionHeadView {
                head: 0,
                weights: raw.iter().map(|v| v / sum).collect(),
                entropy_bits: 4.0,
                peak_lag_ms: 600.0,
            }],
        },
    });
    for (i, word) in ["THE", "QUICK", "BROWN", "FOX", "AND", "KEEPS", "RUNNING"]
        .iter()
        .enumerate()
    {
        let time = [3200, 11_200, 19_200, 27_200, 51_200, 62_400, 73_600][i];
        app.timeline.words.push_back(WordMark {
            segment_id: if i < 4 { 0 } else { 1 },
            source_sample: time,
            text: (*word).into(),
        });
    }
    app.apply(UiEvent::Partial {
        id: 0,
        text: "THE QUICK BROWN FOX".into(),
    });
    app.apply(UiEvent::Endpoint {
        id: 0,
        start_sample: 0,
        end_sample: 32_000,
        provisional: "THE QUICK BROWN FOX".into(),
        truncated: false,
    });
    app.apply(UiEvent::Final {
        id: 0,
        text: "THE QUICK BROWN FOX".into(),
        wall_ms: 25.0,
    });
    app.apply(UiEvent::Partial {
        id: 1,
        text: "AND KEEPS RUNNING".into(),
    });
    app.beam.active_width = 12;
    app.beam.configured_width = 12;
    app.beam.candidates = [
        ("AND KEEPS RUNNING", 0.71),
        ("AND KEEPS RUNNIN", 0.18),
        ("AND KEEP RUNNING", 0.11),
    ]
    .into_iter()
    .map(|(text, mass)| BeamCandidateView {
        token_ids: vec![],
        text: text.into(),
        score: mass,
        relative_mass: mass,
    })
    .collect();
    app
}

fn render(app: &App, width: u16, height: u16) -> Buffer {
    let mut terminal = Terminal::new(TestBackend::new(width, height)).expect("fixture backend");
    let mut cache = TranscriptViewportCache::default();
    let lut = app.colormap.build_lut();
    terminal
        .draw(|frame| {
            let area = frame.area();
            frame.render_widget(
                ratatui::widgets::Block::default().style(Palette::for_app(app).text()),
                area,
            );
            draw_flow(frame, area, app, Palette::for_app(app), &lut, &mut cache);
        })
        .expect("FLOW fixture");
    terminal.backend().buffer().clone()
}

fn plain(buffer: &Buffer) -> String {
    let mut text = String::new();
    for y in buffer.area.y..buffer.area.bottom() {
        for x in buffer.area.x..buffer.area.right() {
            text.push_str(buffer[(x, y)].symbol());
        }
        text.push('\n');
    }
    text
}

fn label_row(buffer: &Buffer, label: &str) -> u16 {
    (0..buffer.area.height)
        .find(|&y| {
            let text: String = (0..GUTTER).map(|x| buffer[(x, y)].symbol()).collect();
            text.trim() == label
        })
        .expect("lane label")
}

fn export(name: &str, buffer: &Buffer) {
    let Some(directory) = std::env::var_os("ISOSYLL_RENDER_ARTIFACTS") else {
        return;
    };
    let directory = std::path::Path::new(&directory);
    std::fs::create_dir_all(directory).expect("visual proof directory");
    let stem = format!("flow-{name}-{}x{}", buffer.area.width, buffer.area.height);
    std::fs::write(
        directory.join(format!("{stem}.svg")),
        crate::tui::export::buffer_to_svg(buffer),
    )
    .expect("SVG proof");
    std::fs::write(directory.join(format!("{stem}.txt")), plain(buffer)).expect("text proof");
    std::fs::write(directory.join(format!("{stem}.json")),serde_json::json!({"source":"deterministic synthetic source-time fixture rendered through draw_flow","live_session_capture":false,"terminal_screenshot":false,"columns":buffer.area.width,"rows":buffer.area.height}).to_string()).expect("proof provenance");
}

#[test]
fn flow_composition_preserves_measured_gaps_and_blank_future() {
    for (width, height) in [(120, 40), (160, 50), (80, 24)] {
        let app = fixture(false);
        let buffer = render(&app, width, height);
        assert_eq!(buffer, render(&app, width, height));
        let text = plain(&buffer);
        assert!(text.contains("ISOSYLL"));
        assert!(text.contains("WORDS"));
        assert!(text.contains("seen"));
        assert!(text.contains("TRANSCRIPT"));
        assert!(text.contains("RUNNING"));
        assert!(text.contains("q quit"));
        let mel_y = label_row(&buffer, "MEL");
        let attention_y = label_row(&buffer, "ATTN");
        assert!(
            attention_y - mel_y >= 4,
            "dominant feature field needs vertical detail"
        );
        let lane_width = width - GUTTER - 1;
        let silent_x = GUTTER + lane_width * 5 / 16;
        let future_x = GUTTER + lane_width * 3 / 4;
        for y in mel_y..attention_y {
            assert_eq!(
                buffer[(silent_x, y)].symbol(),
                " ",
                "quiet interval retained at 2.5s"
            );
            assert_eq!(
                buffer[(future_x, y)].symbol(),
                " ",
                "unobserved 6s remains blank"
            );
        }
        let colorful = buffer
            .content
            .iter()
            .filter(|cell| matches!(cell.fg, Color::Rgb(..)))
            .count();
        assert!(colorful > 100);
        export("speech-silence-speech", &buffer);
    }
}

#[test]
fn flow_monochrome_and_256_color_preserve_lane_geometry() {
    let color = render(&fixture(false), 160, 50);
    let mono = render(&fixture(true), 160, 50);
    assert_eq!(plain(&mono), plain(&color));
    assert!(mono
        .content
        .iter()
        .all(|cell| cell.fg == Color::Reset && cell.bg == Color::Reset));
    let mut limited = fixture(false);
    limited.true_color = false;
    let limited = render(&limited, 160, 50);
    assert_eq!(plain(&limited), plain(&color));
    assert!(!limited
        .content
        .iter()
        .any(|cell| matches!(cell.fg, Color::Rgb(..)) || matches!(cell.bg, Color::Rgb(..))));
    export("mono", &mono);
    export("256-color", &limited);
}

#[test]
fn flow_missing_observations_do_not_fabricate_model_fields() {
    let mut app = fixture(false);
    app.timeline.layers.clear();
    app.timeline.attention = None;
    app.timeline.mel.clear();
    let buffer = render(&app, 120, 40);
    let text = plain(&buffer);
    assert!(text.contains("No layer observations"));
    assert!(text.contains("No captured attention"));
    assert!(text.contains("Waiting for observed feature"));
    assert!(text.contains("RUNNING"));
    export("unavailable", &buffer);
}

#[test]
fn flow_small_height_keeps_transcript_and_exit_visible() {
    let buffer = render(&fixture(false), 60, 18);
    let text = plain(&buffer);
    assert!(text.contains("TRANSCRIPT"));
    assert!(text.contains("q quit"));
    assert!(!text.contains("ENCODER"));
}

#[test]
fn flow_lower_tiers_hide_retained_diagnostic_observations() {
    let mut app = fixture(false);
    app.governor.set_requested(VisualTier::V0Stealth);
    let text = plain(&render(&app, 120, 40));
    assert!(text.contains("TRANSCRIPT"));
    assert!(!text.contains("ENCODER"));
    assert!(!text.contains("WAVE"));
    assert!(text.contains("FIXTURE DEMO"));
    app.governor.set_requested(VisualTier::V1Crisp);
    let text = plain(&render(&app, 120, 40));
    assert!(text.contains("Raise Visuals to V2"));
    assert!(text.contains("V4+ for captured attention"));
    assert!(!text.contains("ENCODER"));
}

#[test]
fn flow_eof_word_at_window_end_and_source_cursor_remain_visible() {
    let mut app = fixture(false);
    app.timeline.end_sample = 160_000;
    app.timeline.words.clear();
    app.timeline.words.push_back(WordMark {
        segment_id: 99,
        source_sample: 160_000,
        text: "EOFWORD".into(),
    });
    let buffer = render(&app, 160, 50);
    let words_y = label_row(&buffer, "WORDS");
    let row: String = (GUTTER..159)
        .map(|x| buffer[(x, words_y + 1)].symbol())
        .collect();
    assert!(
        row.contains("EOFWORD"),
        "word observed exactly at EOF must survive without a later packet"
    );
    let ruler_y = words_y + 2;
    let ruler: String = (GUTTER..159)
        .map(|x| buffer[(x, ruler_y)].symbol())
        .collect();
    assert!(ruler.contains("now 10.0s"));
    assert_eq!(buffer[(158, ruler_y)].symbol(), "▲");
    let initial = render(&fixture(false), 160, 50);
    let y = label_row(&initial, "WORDS") + 2;
    let text: String = (GUTTER..159).map(|x| initial[(x, y)].symbol()).collect();
    assert!(text.contains("now 5.0s"));
    let cursor = GUTTER + (150 * 5 / 8);
    assert_eq!(initial[(cursor, y)].symbol(), "▲");
}

#[test]
fn flow_block_font_fallback_keeps_history_gaps_and_monochrome_geometry() {
    let mut app = fixture(false);
    // A genuinely missing interval, separate from the fixture's measured quiet samples.
    app.timeline
        .audio
        .retain(|bin| bin.end_sample <= 32_000 || bin.start_sample >= 48_000);
    let braille = render(&app, 160, 50);
    app.wave_glyph = WaveGlyph::Blocks;
    let blocks = render(&app, 160, 50);
    let wave_y = label_row(&blocks, "WAVE");
    let wave_end = label_row(&blocks, "GATE");
    let symbols = |buffer: &Buffer| -> String {
        (wave_y..wave_end)
            .flat_map(|y| (GUTTER..159).map(move |x| buffer[(x, y)].symbol()))
            .collect()
    };
    assert!(symbols(&braille)
        .chars()
        .any(|ch| (0x2800..=0x28ff).contains(&(ch as u32))));
    assert!(!symbols(&blocks)
        .chars()
        .any(|ch| (0x2800..=0x28ff).contains(&(ch as u32))));
    assert_ne!(symbols(&blocks), symbols(&braille));
    let coverage = |buffer: &Buffer| -> Vec<bool> {
        (GUTTER..159)
            .map(|x| (wave_y + 1..wave_end).any(|y| buffer[(x, y)].symbol() != " "))
            .collect()
    };
    assert_eq!(
        coverage(&blocks),
        coverage(&braille),
        "glyph choice preserves source intervals"
    );
    for x in [GUTTER + 150 * 5 / 16, GUTTER + 150 * 3 / 4] {
        assert!(
            (wave_y + 1..wave_end).all(|y| blocks[(x, y)].symbol() == " "),
            "missing interval and future stay blank"
        );
    }
    app.no_color = true;
    let mono = render(&app, 160, 50);
    assert_eq!(plain(&mono), plain(&blocks));
    assert!(mono
        .content
        .iter()
        .all(|cell| cell.fg == Color::Reset && cell.bg == Color::Reset));
    export("blocks", &blocks);
}
