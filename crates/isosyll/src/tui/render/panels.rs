//! Signal, telemetry, compact-state, and help panels.

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::symbols::Marker;
use ratatui::text::{Line, Span};
use ratatui::widgets::canvas::{Canvas, Line as CanvasLine};
use ratatui::widgets::{Clear, Gauge, Paragraph, Wrap};
use ratatui::Frame;

use super::transcript::{draw_transcript, TranscriptViewportCache};
use super::{state_color, Palette};
use crate::tui::app::App;
use crate::tui::telemetry::dbfs;
use crate::tui::visual::source_time;

pub(super) fn draw_header(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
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

pub(super) fn draw_signal(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let parts = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(20), Constraint::Length(22)])
        .split(area);
    let waveform = &app.signal.waveform;
    let title = format!(
        " WAVE / 16 kHz · {} · view age {} ",
        source_time(app.metrics.audio_samples),
        app.metrics
            .source_age_ms
            .map_or_else(|| "—".into(), |age| format!("{age:.0} ms"))
    );
    let canvas = Canvas::default()
        .block(p.block(&title))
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

fn optional_ms(value: f64) -> String {
    if value > 0.0 && value.is_finite() {
        format!("{value:.1} ms")
    } else {
        "unavailable".into()
    }
}

fn short_ms(value: Option<f64>) -> String {
    value.map_or_else(|| "—".into(), |value| format!("{value:.1}"))
}

pub(super) fn draw_rail(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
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
        Line::from(format!(
            " UI p50/p95   {} / {} ms",
            short_ms(m.ui_timing.frame_p50_ms),
            short_ms(m.ui_timing.frame_p95_ms)
        )),
        Line::from(format!(
            " render p95   {} ms",
            short_ms(m.ui_timing.render_p95_ms)
        )),
        Line::from(format!(" missed ticks {}", m.ui_timing.missed_ticks)),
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

pub(super) fn draw_waterfall(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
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

pub(super) fn draw_footer(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let warning = if !app.warning.is_empty() {
        Some(app.warning.as_str())
    } else {
        app.resources
            .warning
            .as_deref()
            .or(app.sleep.warning.as_deref())
    };
    let first = if warning.is_none() {
        Line::from(vec![
            Span::styled(
                format!(" {} ", app.state.label()),
                Style::default().fg(state_color(app, p)),
            ),
            Span::styled(
                if area.width >= 110 {
                    format!(
                        "· {} · {} · target {} Hz · UI {} ms · render {} ms · {} draws",
                        source_time(app.metrics.audio_samples),
                        app.power,
                        app.refresh_fps,
                        short_ms(app.metrics.ui_timing.frame_p50_ms),
                        short_ms(app.metrics.ui_timing.render_p95_ms),
                        app.metrics.draws
                    )
                } else {
                    format!(
                        "· {} · {} {} Hz · UI {} ms",
                        source_time(app.metrics.audio_samples),
                        app.power,
                        app.refresh_fps,
                        short_ms(app.metrics.ui_timing.frame_p50_ms)
                    )
                },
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
        Line::styled(
            format!(" ! {}", warning.unwrap_or_default()),
            Style::default().fg(p.red),
        )
    };
    let controls = if app.resource_history {
        " ←/→ sessions · m transcript · Space freeze · p pause · q finish"
    } else if area.width >= 110 {
        " PgDn older · PgUp newer · g newest · ? help · m resources · s spectrum · Space freeze · p pause · q finish"
    } else {
        " PgDn older · PgUp newer · g newest · ? help · m resources · q finish"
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

pub(super) fn draw_tiny(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
    cache: &mut TranscriptViewportCache,
) {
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
    draw_transcript(frame, parts[1], app, p, cache);
    let warning = if app.warning.is_empty() {
        format!(
            " {} · {} · {} Hz",
            app.power,
            source_time(app.metrics.audio_samples),
            app.refresh_fps
        )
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

pub(super) fn draw_help(frame: &mut Frame<'_>, area: Rect, _app: &App, p: Palette) {
    let width = area.width.min(76);
    let height = area.height.min(23);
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
        Line::from(" m                Toggle resource history"),
        Line::from(" Left/Right       Select live or saved resource session"),
        Line::from(" s                Toggle spectral waterfall"),
        Line::from(" Space            Freeze / unfreeze the visual display"),
        Line::from(" p                Pause / resume capture or file replay"),
        Line::from(" PageDown         Scroll toward older transcripts"),
        Line::from(" PageUp           Return toward newer transcripts"),
        Line::from(" g                Put the newest transcript at the top"),
        Line::from(" q                Stop source and drain accepted refinement (5 s)"),
        Line::from(" Ctrl-C           Cancel; unfinished segments stay incomplete"),
        Line::from(""),
        Line::from(" LIVE is provisional. FINAL has completed the stream commit pass."),
        Line::from(" Highlighted words changed in the latest lexical revision."),
        Line::from(" Stability compares text revisions; it is not confidence."),
        Line::from(" CPU energy is an OS estimate for this app; unavailable on Linux."),
        Line::from(" Metrics save automatically; --history off disables saving."),
        Line::from(" No audio is saved; transcript requires --output."),
    ];
    frame.render_widget(
        Paragraph::new(help)
            .block(p.block(" ISOSYLL / HELP "))
            .style(p.text())
            .wrap(Wrap { trim: false }),
        popup,
    );
}
