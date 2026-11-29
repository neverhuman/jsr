//! Responsive transcript-first rendering with Unicode-aware display wrapping.

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::symbols::Marker;
use ratatui::text::{Line, Span};
use ratatui::widgets::canvas::{Canvas, Line as CanvasLine};
use ratatui::widgets::{Block, Borders, Clear, Gauge, Paragraph, Wrap};
use ratatui::Frame;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use super::app::{App, Phase, SourceState};
use super::telemetry::dbfs;

#[derive(Clone, Copy)]
struct Palette {
    background: Color,
    foreground: Color,
    muted: Color,
    cyan: Color,
    magenta: Color,
    green: Color,
    yellow: Color,
    red: Color,
    border: Color,
}

impl Palette {
    fn for_app(app: &App) -> Self {
        if app.no_color {
            return Self {
                background: Color::Reset,
                foreground: Color::Reset,
                muted: Color::Reset,
                cyan: Color::Reset,
                magenta: Color::Reset,
                green: Color::Reset,
                yellow: Color::Reset,
                red: Color::Reset,
                border: Color::Reset,
            };
        }
        if app.true_color {
            Self {
                background: Color::Rgb(9, 15, 26),
                foreground: Color::Rgb(227, 237, 246),
                muted: Color::Rgb(119, 143, 166),
                cyan: Color::Rgb(68, 224, 244),
                magenta: Color::Rgb(218, 134, 255),
                green: Color::Rgb(139, 230, 180),
                yellow: Color::Rgb(249, 206, 115),
                red: Color::Rgb(255, 121, 143),
                border: Color::Rgb(37, 56, 78),
            }
        } else {
            Self {
                background: Color::Indexed(233),
                foreground: Color::Indexed(255),
                muted: Color::Indexed(245),
                cyan: Color::Indexed(51),
                magenta: Color::Indexed(177),
                green: Color::Indexed(120),
                yellow: Color::Indexed(222),
                red: Color::Indexed(210),
                border: Color::Indexed(238),
            }
        }
    }

    fn text(self) -> Style {
        Style::default().fg(self.foreground).bg(self.background)
    }

    fn block(self, title: &str) -> Block<'_> {
        Block::default()
            .title(title)
            .borders(Borders::ALL)
            .border_style(Style::default().fg(self.border))
            .style(self.text())
    }
}

pub fn draw(frame: &mut Frame<'_>, app: &App) {
    let p = Palette::for_app(app);
    let area = frame.area();
    frame.render_widget(Block::default().style(p.text()), area);
    if area.width == 0 || area.height == 0 {
        return;
    }
    if area.width < 50 || area.height < 14 {
        draw_tiny(frame, area, app, p);
    } else {
        let waveform_height = if area.height >= 34 { 9 } else { 6 };
        let parts = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(3),
                Constraint::Length(waveform_height),
                Constraint::Min(5),
                Constraint::Length(3),
            ])
            .split(area);
        draw_header(frame, parts[0], app, p);
        draw_signal(frame, parts[1], app, p);
        if area.width >= 105 {
            let body = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([
                    Constraint::Min(40),
                    Constraint::Length(if area.width >= 150 { 35 } else { 30 }),
                ])
                .split(parts[2]);
            draw_transcript(frame, body[0], app, p);
            draw_rail(frame, body[1], app, p);
        } else {
            if app.spectrum {
                let body = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([Constraint::Min(5), Constraint::Length(5)])
                    .split(parts[2]);
                draw_transcript(frame, body[0], app, p);
                draw_waterfall(frame, body[1], app, p);
            } else {
                draw_transcript(frame, parts[2], app, p);
            }
        }
        draw_footer(frame, parts[3], app, p);
    }
    if app.help {
        draw_help(frame, area, app, p);
    }
    // Reset every cell, including blank canvas cells, for a complete monochrome fallback.
    if app.no_color {
        for cell in &mut frame.buffer_mut().content {
            cell.set_fg(Color::Reset).set_bg(Color::Reset);
        }
    }
}

fn state_color(app: &App, p: Palette) -> Color {
    match app.state {
        SourceState::Listening => p.green,
        SourceState::Paused | SourceState::Draining => p.yellow,
        SourceState::Finished => p.cyan,
        SourceState::Cancelled | SourceState::Failed => p.red,
    }
}

fn draw_header(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let line = Line::from(vec![
        Span::styled(
            " ISOSYLL ",
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" / LIVE TRANSCRIPTION  ", Style::default().fg(p.muted)),
        Span::styled(
            app.state.label(),
            Style::default()
                .fg(state_color(app, p))
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            if app.frozen {
                "  • DISPLAY FROZEN"
            } else {
                ""
            },
            Style::default().fg(p.magenta),
        ),
    ]);
    let source = Line::from(vec![
        Span::styled("  ", p.text()),
        Span::styled(app.source.as_str(), p.text()),
        Span::styled(
            format!("   {}", app.input_format),
            Style::default().fg(p.muted),
        ),
    ]);
    frame.render_widget(Paragraph::new(vec![line, source]).style(p.text()), area);
}

fn draw_signal(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let parts = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(20), Constraint::Length(22)])
        .split(area);
    let waveform = &app.signal.waveform;
    let canvas = Canvas::default()
        .block(p.block(" WAVEFORM / 16 kHz MONO "))
        .marker(Marker::Braille)
        .x_bounds([0.0, waveform.len().max(2) as f64 - 1.0])
        .y_bounds([-1.05, 1.05])
        .background_color(p.background)
        .paint(|ctx| {
            ctx.draw(&CanvasLine {
                x1: 0.0,
                y1: 0.0,
                x2: waveform.len() as f64,
                y2: 0.0,
                color: p.border,
            });
            for (i, pair) in waveform.windows(2).enumerate() {
                ctx.draw(&CanvasLine {
                    x1: i as f64,
                    y1: f64::from(pair[0]),
                    x2: (i + 1) as f64,
                    y2: f64::from(pair[1]),
                    color: if pair[1] >= 0.0 { p.cyan } else { p.magenta },
                });
            }
        });
    frame.render_widget(canvas, parts[0]);
    let meter_block = p.block(" NATIVE LEVEL / dBFS ");
    let inner = meter_block.inner(parts[1]);
    frame.render_widget(meter_block, parts[1]);
    if inner.height == 0 {
        return;
    }
    let meter_parts = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(2),
            Constraint::Length(2),
            Constraint::Min(0),
        ])
        .split(inner);
    let peak = app.signal.peak.clamp(0.0, 1.0);
    let rms = app.signal.rms.clamp(0.0, 1.0);
    frame.render_widget(
        Gauge::default()
            .ratio(f64::from(peak))
            .gauge_style(Style::default().fg(p.cyan).bg(p.background))
            .label(format!("PEAK {}", dbfs(peak))),
        meter_parts[0],
    );
    frame.render_widget(
        Gauge::default()
            .ratio(f64::from(rms))
            .gauge_style(Style::default().fg(p.magenta).bg(p.background))
            .label(format!("RMS  {}", dbfs(rms))),
        meter_parts[1],
    );
    frame.render_widget(
        Paragraph::new(if app.signal.clipped {
            "● CLIPPING"
        } else {
            "○ no clipping"
        })
        .style(Style::default().fg(if app.signal.clipped { p.red } else { p.muted })),
        meter_parts[2],
    );
}

fn sample_time(samples: u64) -> String {
    let tenths = samples / 1_600;
    format!(
        "{:02}:{:02}.{}",
        tenths / 600,
        (tenths / 10) % 60,
        tenths % 10
    )
}

/// Wrap styled spans at grapheme boundaries and terminal display columns.
fn wrap_spans(spans: Vec<Span<'static>>, width: usize) -> Vec<Line<'static>> {
    let width = width.max(1);
    let mut lines = Vec::new();
    let mut current = Vec::new();
    let mut columns = 0;
    for span in spans {
        for grapheme in span.content.graphemes(true) {
            if grapheme == "\n" {
                lines.push(Line::from(std::mem::take(&mut current)));
                columns = 0;
                continue;
            }
            let grapheme_width = UnicodeWidthStr::width(grapheme);
            if columns > 0 && columns + grapheme_width > width {
                lines.push(Line::from(std::mem::take(&mut current)));
                columns = 0;
            }
            if grapheme_width <= width {
                current.push(Span::styled(grapheme.to_owned(), span.style));
                columns += grapheme_width;
            }
        }
    }
    if !current.is_empty() || lines.is_empty() {
        lines.push(Line::from(current));
    }
    lines
}

fn transcript_lines(app: &App, width: usize, p: Palette) -> Vec<Line<'static>> {
    if app.history.is_empty() {
        return vec![
            Line::from(""),
            Line::styled("  Ready. Speak naturally.", Style::default().fg(p.cyan)),
            Line::styled(
                "  Committed text appears after a pause.",
                Style::default().fg(p.muted),
            ),
            Line::styled(
                "  Live text is provisional while refinement runs.",
                Style::default().fg(p.muted),
            ),
        ];
    }
    let mut lines = Vec::new();
    for row in &app.history {
        let (status, color) = match row.phase {
            Phase::Provisional => ("LIVE", p.magenta),
            Phase::Pending => ("REFINING", p.yellow),
            Phase::Final => ("FINAL", p.green),
            Phase::Incomplete => ("INCOMPLETE", p.red),
        };
        let stable = row.stable_prefix_bytes.min(row.text.len());
        let stable_percent = if row.text.is_empty() {
            0
        } else {
            stable * 100 / row.text.len()
        };
        let time = format!(
            " {}–{}",
            sample_time(row.start_sample),
            sample_time(row.end_sample)
        );
        lines.extend(wrap_spans(
            vec![
                Span::styled(
                    format!(" {status} "),
                    Style::default().fg(color).add_modifier(Modifier::BOLD),
                ),
                Span::styled(time, Style::default().fg(p.muted)),
                Span::styled(
                    format!("  ↺ {}", row.revisions),
                    Style::default().fg(p.muted),
                ),
                Span::styled(
                    if row.phase == Phase::Provisional {
                        format!("  stability {stable_percent}%")
                    } else {
                        String::new()
                    },
                    Style::default().fg(p.muted),
                ),
            ],
            width,
        ));
        let text_style = Style::default().fg(if row.phase == Phase::Final {
            p.foreground
        } else {
            p.muted
        });
        let revision_style = Style::default().fg(if row.phase == Phase::Incomplete {
            p.red
        } else {
            p.magenta
        });
        let text = if row.text.is_empty() {
            "(no words)"
        } else {
            &row.text
        };
        let split = if row.text.is_empty() {
            text.len()
        } else {
            stable
        };
        lines.extend(wrap_spans(
            vec![
                Span::raw(" "),
                Span::styled(text[..split].to_owned(), text_style),
                Span::styled(
                    text[split..].to_owned(),
                    if row.revisions > 0 || row.phase != Phase::Final {
                        revision_style
                    } else {
                        text_style
                    },
                ),
            ],
            width,
        ));
        if !row.note.is_empty() {
            lines.extend(wrap_spans(
                vec![Span::styled(
                    format!(" ! {}", row.note),
                    Style::default().fg(p.red),
                )],
                width,
            ));
        }
        lines.push(Line::from(""));
    }
    lines
}

fn draw_transcript(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let title = format!(
        " TRANSCRIPT  /  {}{} ",
        if app.follow { "FOLLOW" } else { "SCROLLED" },
        if app.evicted > 0 {
            format!("  /  {} older segments evicted", app.evicted)
        } else {
            String::new()
        }
    );
    let block = p.block(&title);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 || inner.width == 0 {
        return;
    }
    let lines = transcript_lines(app, usize::from(inner.width), p);
    let bottom = lines.len().saturating_sub(usize::from(inner.height));
    let start = if app.follow {
        bottom
    } else {
        bottom.saturating_sub(app.scroll)
    };
    let visible: Vec<_> = lines
        .into_iter()
        .skip(start)
        .take(usize::from(inner.height))
        .collect();
    frame.render_widget(Paragraph::new(visible).style(p.text()), inner);
}

fn optional_ms(value: f64) -> String {
    if value > 0.0 && value.is_finite() {
        format!("{value:.1} ms")
    } else {
        "unavailable".into()
    }
}

fn draw_rail(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let block = p.block(" SESSION / TELEMETRY ");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let m = &app.metrics;
    let label = Style::default().fg(p.muted);
    let mut lines = vec![
        Line::styled(
            " DECODER",
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
        ),
        Line::from(app.model.clone()),
        Line::from(app.build.clone()),
        Line::from(""),
        Line::styled(
            " PROCESS",
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
        ),
        Line::from(format!(
            " process CPU  {}",
            m.process_cpu_percent
                .map_or_else(|| "unavailable".into(), |v| format!("{v:.1}%"))
        )),
        Line::from(format!(
            " RSS          {}",
            m.rss_bytes.map_or_else(
                || "unavailable".into(),
                |v| format!("{:.1} MiB", v as f64 / 1_048_576.0)
            )
        )),
        Line::from(format!(
            " idle wakeups {}",
            m.package_idle_wakeups
                .map_or_else(|| "unavailable".into(), |v| v.to_string())
        )),
        Line::from(format!(
            " IRQ wakeups  {}",
            m.interrupt_wakeups
                .map_or_else(|| "unavailable".into(), |v| v.to_string())
        )),
        Line::from(""),
        Line::styled(
            " PIPELINE",
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
        ),
        Line::from(format!(" backlog      {} frames", m.backlog)),
        Line::from(format!(" refinement   {} accepted", m.queued_refinements)),
        Line::from(format!(" chunk p50    {}", optional_ms(m.chunk_p50_ms))),
        Line::from(format!(" chunk p95    {}", optional_ms(m.chunk_p95_ms))),
        Line::from(format!(" final pass   {}", optional_ms(m.refinement_ms))),
        Line::from(format!(
            " endpoint     {}",
            m.endpoint_remaining_ms
                .map_or_else(|| "waiting for speech".into(), |v| format!("{v} ms"))
        )),
    ];
    for line in &mut lines {
        line.style = label;
    }
    if app.spectrum && inner.height >= 12 {
        let top_height = (lines.len() as u16).min(inner.height.saturating_sub(6));
        let parts = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(top_height), Constraint::Min(5)])
            .split(inner);
        frame.render_widget(
            Paragraph::new(lines)
                .style(p.text())
                .wrap(Wrap { trim: false }),
            parts[0],
        );
        draw_waterfall(frame, parts[1], app, p);
    } else {
        frame.render_widget(
            Paragraph::new(lines)
                .style(p.text())
                .wrap(Wrap { trim: false }),
            inner,
        );
    }
}

fn draw_waterfall(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let block = p.block(" SPECTRUM / 16 kHz / RELATIVE dBFS ");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let shades = [' ', '░', '▒', '▓', '█'];
    let lines: Vec<_> = app
        .spectrum_rows
        .iter()
        .rev()
        .take(usize::from(inner.height))
        .rev()
        .map(|row| {
            let spans = (0..usize::from(inner.width))
                .map(|column| {
                    let value = if row.is_empty() {
                        0.0
                    } else {
                        row[column * row.len() / usize::from(inner.width).max(1)].clamp(0.0, 1.0)
                    };
                    let color = if value > 0.75 {
                        p.magenta
                    } else if value > 0.3 {
                        p.cyan
                    } else {
                        p.border
                    };
                    Span::styled(
                        shades[(value * 4.0).round() as usize].to_string(),
                        Style::default().fg(color),
                    )
                })
                .collect::<Vec<_>>();
            Line::from(spans)
        })
        .collect();
    frame.render_widget(Paragraph::new(lines).style(p.text()), inner);
}

fn draw_footer(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let first = if app.warning.is_empty() {
        Line::from(vec![
            Span::styled(
                format!(" {} ", app.state.label()),
                Style::default().fg(state_color(app, p)),
            ),
            Span::styled(
                format!(
                    "· {} · ≤{} FPS · {} redraws",
                    app.power, app.refresh_fps, app.metrics.draws
                ),
                Style::default().fg(p.muted),
            ),
            Span::styled(
                if app.spectrum {
                    " · spectrum on"
                } else {
                    " · spectrum off"
                },
                Style::default().fg(p.cyan),
            ),
        ])
    } else {
        Line::styled(format!(" ! {}", app.warning), Style::default().fg(p.red))
    };
    let controls = if area.width >= 110 {
        " ? help   s spectrum   Space freeze   p pause   PgUp/PgDn scroll   g follow   q finish   Ctrl-C cancel"
    } else {
        " ? help · s FFT · Space freeze · p pause · g follow · q finish"
    };
    frame.render_widget(
        Paragraph::new(vec![
            first,
            Line::styled(controls, Style::default().fg(p.muted)),
        ])
        .style(p.text()),
        area,
    );
}

fn draw_tiny(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let parts = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(1),
            Constraint::Length(2),
        ])
        .split(area);
    frame.render_widget(
        Paragraph::new(format!(" ISOSYLL · {}", app.state.label()))
            .style(Style::default().fg(p.cyan).add_modifier(Modifier::BOLD)),
        parts[0],
    );
    draw_transcript(frame, parts[1], app, p);
    let warning = if app.warning.is_empty() {
        format!(" {} · {} FPS", app.power, app.refresh_fps)
    } else {
        format!(" ! {}", app.warning)
    };
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(warning),
            Line::from(" ? help · p pause · q finish"),
        ])
        .style(Style::default().fg(p.muted)),
        parts[2],
    );
}

fn draw_help(frame: &mut Frame<'_>, area: Rect, _app: &App, p: Palette) {
    let width = area.width.min(76);
    let height = area.height.min(21);
    let popup = Rect::new(
        area.x + area.width.saturating_sub(width) / 2,
        area.y + area.height.saturating_sub(height) / 2,
        width,
        height,
    );
    frame.render_widget(Clear, popup);
    let help = vec![
        Line::styled(
            " Controls",
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
        ),
        Line::from(""),
        Line::from(" ?                Toggle help"),
        Line::from(" s                Toggle spectral waterfall"),
        Line::from(" Space            Freeze / unfreeze the visual display"),
        Line::from(" p                Pause / resume capture or file replay"),
        Line::from(" PageUp/PageDown  Scroll transcript"),
        Line::from(" g                Follow latest text"),
        Line::from(" q                Stop source and drain accepted refinement (5 s)"),
        Line::from(" Ctrl-C           Cancel; unfinished segments stay incomplete"),
        Line::from(""),
        Line::from(" LIVE is provisional. FINAL has completed the stream commit pass."),
        Line::from(" Highlighted words changed in the latest lexical revision."),
        Line::from(" Stability compares text revisions; it is not confidence."),
        Line::from(" CPU is this process. Wakeups are actual OS counters when available."),
        Line::from(" No recording or transcript is saved unless --output is supplied."),
    ];
    frame.render_widget(
        Paragraph::new(help)
            .block(p.block(" ISOSYLL / HELP "))
            .style(p.text())
            .wrap(Wrap { trim: false }),
        popup,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::app::{UiEvent, MAX_SEGMENTS};
    use crate::tui::scheduler::PowerMode;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;
    use sha2::{Digest, Sha256};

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
                std::fs::write(path, format!("sha256 {digest}\n{text}"))
                    .expect("snapshot artifact");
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
        assert!(lines
            .iter()
            .flat_map(|line| &line.spans)
            .any(|span| span.content == "e\u{301}"));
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
}
