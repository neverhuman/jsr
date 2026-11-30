use ratatui::style::{Color, Modifier, Style};
use ultra_engine::WordConfidence;

use super::{build_confidence_spans, confidence_style, split_sentences_newest_first, HeatMapMode};
use crate::tui::theme::{ColormapKind, Palette, ThemeKind};

#[test]
fn confidence_style_monochrome_emits_zero_color_codes() {
    let mono = Palette::resolve(ThemeKind::Obsidian, true, false);
    for conf in [0.1, 0.5, 0.95] {
        for mode in [
            HeatMapMode::Thermal,
            HeatMapMode::Colormap,
            HeatMapMode::Off,
        ] {
            let st = confidence_style(
                conf,
                mode,
                ThemeKind::Obsidian,
                ColormapKind::Inferno,
                mono,
                false,
            );
            assert_eq!(st.fg, None);
            assert_eq!(st.bg, None);
        }
    }
}

#[test]
fn low_confidence_words_are_crimson_and_underlined_while_high_are_cool_emerald_cyan() {
    let p = Palette::resolve(ThemeKind::Obsidian, false, true);
    let low = confidence_style(
        0.20,
        HeatMapMode::Thermal,
        ThemeKind::Obsidian,
        ColormapKind::Inferno,
        p,
        false,
    );
    let high = confidence_style(
        0.98,
        HeatMapMode::Thermal,
        ThemeKind::Obsidian,
        ColormapKind::Inferno,
        p,
        false,
    );
    assert!(low.add_modifier.contains(Modifier::UNDERLINED));
    assert!(!high.add_modifier.contains(Modifier::UNDERLINED));
    match (low.fg, high.fg) {
        (Some(Color::Rgb(lr, lg, _)), Some(Color::Rgb(hr, hg, hb))) => {
            assert!(lr > lg, "low confidence should be warm crimson/red");
            assert!(
                hg > hr && hb > hr,
                "high confidence should be cool emerald/cyan"
            );
        }
        other => panic!("expected truecolor Rgb spans, got {other:?}"),
    }
}

#[test]
fn paper_theme_uses_dark_wcag_readable_inks() {
    let p = Palette::resolve(ThemeKind::Paper, false, true);
    for conf in [0.15, 0.55, 0.85, 0.98] {
        let st = confidence_style(
            conf,
            HeatMapMode::Thermal,
            ThemeKind::Paper,
            ColormapKind::Inferno,
            p,
            false,
        );
        if let Some(Color::Rgb(r, g, b)) = st.fg {
            let luma = 0.2126 * f32::from(r) + 0.7152 * f32::from(g) + 0.0722 * f32::from(b);
            assert!(
                luma < 125.0,
                "Paper ink must stay dark for contrast (conf={conf}, luma={luma})"
            );
        } else {
            panic!("expected Rgb color");
        }
    }
}

#[test]
fn split_sentences_orders_newest_sentence_first_and_preserves_abbreviations() {
    let parts = split_sentences_newest_first("Dr. Smith arrived. The beam locked in! Ready now?");
    assert_eq!(parts.len(), 3);
    assert_eq!(parts[0].1, "Ready now?");
    assert_eq!(parts[1].1, "The beam locked in!");
    assert_eq!(parts[2].1, "Dr. Smith arrived.");
    assert_eq!(parts[2].0, 0);
    assert_eq!(parts[1].0, 3);
    assert_eq!(parts[0].0, 7);
}

#[test]
fn build_confidence_spans_colors_each_word_distinctly() {
    let p = Palette::resolve(ThemeKind::Obsidian, false, true);
    let words = vec![
        WordConfidence {
            word: "mumbled".into(),
            confidence: 0.22,
            acoustic: 0.30,
            beam_posterior: 0.73,
        },
        WordConfidence {
            word: "crystal".into(),
            confidence: 0.97,
            acoustic: 0.97,
            beam_posterior: 1.0,
        },
    ];
    let spans = build_confidence_spans(
        "mumbled crystal",
        &words,
        0,
        HeatMapMode::Thermal,
        ThemeKind::Obsidian,
        ColormapKind::Inferno,
        p,
        Style::default().fg(p.foreground),
        false,
    );
    assert_eq!(spans.len(), 3);
    assert_eq!(spans[0].content, "mumbled");
    assert_eq!(spans[1].content, " ");
    assert_eq!(spans[2].content, "crystal");
    assert_ne!(spans[0].style.fg, spans[2].style.fg);
    assert!(spans[0].style.add_modifier.contains(Modifier::UNDERLINED));
}

#[test]
fn rendered_transcript_pins_latest_sentence_at_top_and_preserves_monochrome() {
    use crate::tui::app::{App, UiEvent};
    use crate::tui::render::Renderer;
    use crate::tui::scheduler::PowerMode;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    let make_app = |no_color: bool| {
        let mut app = App::new(
            "mic".into(),
            "16kHz".into(),
            "v4.2".into(),
            "test".into(),
            PowerMode::Auto,
            no_color,
        );
        app.true_color = true;
        app.apply(UiEvent::WordConfidences {
            id: 0,
            words: vec![
                WordConfidence {
                    word: "Older".into(),
                    confidence: 0.95,
                    acoustic: 0.95,
                    beam_posterior: 1.0,
                },
                WordConfidence {
                    word: "sentence.".into(),
                    confidence: 0.96,
                    acoustic: 0.96,
                    beam_posterior: 1.0,
                },
                WordConfidence {
                    word: "Latest".into(),
                    confidence: 0.20,
                    acoustic: 0.25,
                    beam_posterior: 0.80,
                },
                WordConfidence {
                    word: "sentence!".into(),
                    confidence: 0.98,
                    acoustic: 0.98,
                    beam_posterior: 1.0,
                },
            ],
        });
        app.apply(UiEvent::Final {
            id: 0,
            text: "Older sentence. Latest sentence!".into(),
            wall_ms: 12.0,
        });
        app
    };

    let render_buf = |app: &App| {
        let mut renderer = Renderer::default();
        let mut term = Terminal::new(TestBackend::new(100, 28)).expect("term");
        term.draw(|f| renderer.draw(f, app)).expect("draw");
        term.backend().buffer().clone()
    };

    let color_buf = render_buf(&make_app(false));
    let mut rows = Vec::new();
    for y in 0..color_buf.area.height {
        let row: String = (0..color_buf.area.width)
            .map(|x| color_buf[(x, y)].symbol())
            .collect();
        rows.push(row);
    }
    let latest_y = rows
        .iter()
        .position(|r| r.contains("Latest sentence!"))
        .expect("latest sentence visible");
    let older_y = rows
        .iter()
        .position(|r| r.contains("Older sentence."))
        .expect("older sentence visible");
    assert!(
        latest_y < older_y,
        "latest sentence must appear ABOVE older sentence ({latest_y} vs {older_y})"
    );

    let mono_buf = render_buf(&make_app(true));
    assert!(mono_buf
        .content
        .iter()
        .all(|c| c.fg == Color::Reset && c.bg == Color::Reset));
}
