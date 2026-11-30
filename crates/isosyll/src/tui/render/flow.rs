//! Time-aligned FLOW overview: observed signal, model activity, words, and transcript.
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;

use super::transcript::{draw_transcript, TranscriptViewportCache};
use super::{state_color, Palette};
use crate::tui::app::App;
use crate::tui::sanitize::sanitize_display;

#[path = "flow_paint.rs"]
mod paint;

const GUTTER: u16 = 9;

/// Render each measured lane on the same sample-time grid, with blank future/gap regions.
pub(super) fn draw_flow(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
    lut: &[[u8; 3]; 256],
    cache: &mut TranscriptViewportCache,
) {
    if area.width < 20 || area.height < 14 {
        return;
    }
    let tier = app.effective_tier();
    if area.height < 24 || !tier.wants_waveform() {
        draw_header(frame, Rect::new(area.x, area.y, area.width, 1), app, p);
        draw_status(frame, Rect::new(area.x, area.y + 1, area.width, 1), app, p);
        draw_transcript(
            frame,
            Rect::new(area.x, area.y + 2, area.width, area.height - 3),
            app,
            p,
            cache,
        );
        draw_footer(
            frame,
            Rect::new(area.x, area.bottom() - 1, area.width, 1),
            app,
            p,
        );
        return;
    }
    draw_header(frame, Rect::new(area.x, area.y, area.width, 1), app, p);
    draw_status(frame, Rect::new(area.x, area.y + 1, area.width, 1), app, p);
    let wave_h = if area.height >= 42 {
        5
    } else if area.height >= 30 {
        4
    } else {
        2
    };
    let bottom_h = if area.height >= 42 {
        8
    } else if area.height >= 30 {
        7
    } else {
        6
    };
    let layers_h = if tier.wants_layers() && area.height >= 30 {
        (app.arch.n_blocks.max(4).div_ceil(2) as u16)
            .min(8)
            .min(area.height.saturating_sub(20) / 3)
    } else {
        0
    };
    // Header, status, top gap, gate, attention, words, ruler, footer, and lane gaps.
    let fixed = if layers_h > 0 { 12 } else { 11 } + wave_h + layers_h + bottom_h;
    let mel_h = area.height.saturating_sub(fixed).max(1);
    let mut y = area.y + 3;
    let wave = lane(area, y, wave_h);
    label(frame, area.x, y, "WAVE", p.foreground, p);
    paint::waveform(frame, wave, app, p, lut);
    y += wave_h;
    label(frame, area.x, y, "GATE", p.muted, p);
    paint::gate(frame, lane(area, y, 1), app, p);
    y += 2;
    label(
        frame,
        area.x,
        y,
        if app.mel_source_is_engine {
            "MEL"
        } else {
            "INPUT"
        },
        p.foreground,
        p,
    );
    label(
        frame,
        area.x,
        y + 1,
        if app.mel_source_is_engine {
            "80 bins"
        } else {
            "spectrum"
        },
        p.muted,
        p,
    );
    if tier.wants_mel() {
        paint::mel(frame, lane(area, y, mel_h), app, p, lut);
    } else {
        hint(
            frame,
            lane(area, y, mel_h),
            "Raise Visuals to V2 for spectrum",
            p,
        );
    }
    y += mel_h;
    label(frame, area.x, y, "ATTN", p.lavender, p);
    if tier.wants_attention() {
        paint::attention(frame, lane(area, y, 1), app, p);
    } else {
        hint(frame, lane(area, y, 1), "V4+ for captured attention", p);
    }
    y += 2;
    if layers_h > 0 {
        label(frame, area.x, y, "ENCODER", p.foreground, p);
        label(frame, area.x, y + 1, app.encoder_metric.label(), p.muted, p);
        paint::layers(frame, lane(area, y, layers_h), app, p, lut);
        y += layers_h + 1;
    }
    label(frame, area.x, y, "WORDS", p.yellow, p);
    label(frame, area.x, y + 1, "seen", p.muted, p);
    let omitted = if tier.wants_beam() {
        paint::words(frame, lane(area, y, 2), app, p)
    } else {
        hint(
            frame,
            lane(area, y, 2),
            "V2+ for first-observed word markers",
            p,
        );
        0
    };
    y += 2;
    paint::ruler(frame, lane(area, y, 1), app, p, omitted);
    let bottom_y = area.bottom().saturating_sub(bottom_h + 1);
    let bottom = Rect::new(area.x, bottom_y, area.width, bottom_h);
    if area.width >= 110 && tier.wants_beam() {
        let beam_w = (area.width / 3).min(48);
        let text_w = area.width.saturating_sub(beam_w + 1);
        draw_transcript(
            frame,
            Rect::new(bottom.x, bottom.y, text_w, bottom.height),
            app,
            p,
            cache,
        );
        draw_beam(
            frame,
            Rect::new(bottom.x + text_w + 1, bottom.y, beam_w, bottom.height),
            app,
            p,
        );
    } else {
        draw_transcript(frame, bottom, app, p, cache);
    }
    draw_footer(
        frame,
        Rect::new(area.x, area.bottom() - 1, area.width, 1),
        app,
        p,
    );
}

fn lane(area: Rect, y: u16, height: u16) -> Rect {
    Rect::new(
        area.x + GUTTER,
        y,
        area.width.saturating_sub(GUTTER + 1),
        height,
    )
}

fn label(
    frame: &mut Frame<'_>,
    x: u16,
    y: u16,
    text: &str,
    color: ratatui::style::Color,
    p: Palette,
) {
    let bounds = frame.area();
    if y < bounds.bottom() && x < bounds.right() {
        frame.render_widget(
            Paragraph::new(text).style(p.text().fg(color)),
            Rect::new(x, y, GUTTER.min(bounds.right() - x), 1),
        );
    }
}

fn hint(frame: &mut Frame<'_>, area: Rect, text: &str, p: Palette) {
    if area.height > 0 && area.width > 0 {
        frame.render_widget(Paragraph::new(text).style(p.text().fg(p.muted)), area);
    }
}

fn draw_header(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let architecture = if app.arch.n_blocks == 0 {
        "model observations pending".to_owned()
    } else {
        format!(
            "{} · {}×{} · {}",
            app.arch.precision, app.arch.n_blocks, app.arch.d, app.arch.isa
        )
    };
    let mut spans = vec![
        Span::styled("ISOSYLL ", p.text().add_modifier(Modifier::BOLD)),
        Span::styled(app.state.label(), Style::default().fg(state_color(app, p))),
        Span::styled(format!("  {architecture}"), Style::default().fg(p.muted)),
    ];
    if area.width >= 100 {
        spans.push(Span::styled(
            format!("  {} · cap {}Hz", app.governor.badge(), app.refresh_fps),
            Style::default().fg(p.cyan),
        ));
    }
    if app.frozen {
        spans.push(Span::styled(
            "  FROZEN VIEW",
            Style::default().fg(p.yellow).add_modifier(Modifier::BOLD),
        ));
    }
    frame.render_widget(
        Paragraph::new(Line::from(spans)).style(p.text().bg(p.surface)),
        area,
    );
}

fn draw_status(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let m = &app.metrics;
    let cpu = m
        .process_cpu_percent
        .map_or_else(|| "—".into(), |n| format!("{n:.1}%"));
    let rss = m.rss_bytes.map_or_else(
        || "—".into(),
        |n| format!("{:.0} MiB", n as f64 / 1_048_576.0),
    );
    let chunk = if m.chunk_p50_ms > 0.0 {
        format!("{:.1} ms", m.chunk_p50_ms)
    } else {
        "—".into()
    };
    let (start, end) = app.timeline.window();
    let source: String = sanitize_display(&app.source).chars().take(38).collect();
    let text = if !app.warning.is_empty() {
        format!("{source} · {}", sanitize_display(&app.warning))
    } else if area.width < 100 {
        format!(
            "{source} · encoder chunks/{} · CPU {cpu}",
            app.encoder_metric.label()
        )
    } else {
        format!("{source} · encoder: {} chunk summaries · process CPU {cpu} · RSS {rss} · chunk p50 {chunk} · {:.1}s window", app.encoder_metric.label(), (end - start) as f64 / 16_000.0)
    };
    frame.render_widget(
        Paragraph::new(text).style(p.text().fg(if app.warning.is_empty() {
            p.muted
        } else {
            p.yellow
        })),
        area,
    );
}

fn draw_beam(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let title = format!("BEAM {} · relative displayed mass", app.beam.active_width);
    frame.render_widget(
        Paragraph::new(title).style(p.text().fg(p.muted)),
        Rect::new(area.x, area.y, area.width, 1),
    );
    if app.beam.candidates.is_empty() {
        hint(
            frame,
            Rect::new(
                area.x,
                area.y + 1,
                area.width,
                area.height.saturating_sub(1),
            ),
            "No beam observations",
            p,
        );
        return;
    }
    for (i, candidate) in app
        .beam
        .candidates
        .iter()
        .take(usize::from(area.height.saturating_sub(1)).min(5))
        .enumerate()
    {
        let y = area.y + 1 + i as u16;
        let mass = candidate.relative_mass.clamp(0.0, 1.0);
        let width = ((area.width / 4).min(10)) as usize;
        let fill = (mass * width as f32).round() as usize;
        let bar = format!(
            "{}{}",
            "█".repeat(fill),
            "─".repeat(width.saturating_sub(fill))
        );
        let spans = vec![
            Span::styled(
                bar,
                Style::default().fg(if i == 0 { p.yellow } else { p.muted }),
            ),
            Span::styled(format!(" {mass:.2}  "), Style::default().fg(p.muted)),
            Span::styled(
                sanitize_display(&candidate.text).into_owned(),
                Style::default().fg(if i == 0 { p.foreground } else { p.muted }),
            ),
        ];
        frame.render_widget(
            Paragraph::new(Line::from(spans)).style(p.text()),
            Rect::new(area.x, y, area.width, 1),
        );
    }
}

fn draw_footer(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let text = if let Some((toast, until)) = &app.toast {
        if app.now_ms <= *until {
            sanitize_display(toast).into_owned()
        } else {
            footer_text(area.width)
        }
    } else {
        footer_text(area.width)
    };
    frame.render_widget(
        Paragraph::new(text).style(p.text().fg(p.muted).bg(p.surface)),
        area,
    );
}

fn footer_text(width: u16) -> String {
    if width < 100 {
        "F9 FLOW  F1 cockpit  [] visuals  +/- zoom  ? help  q quit".into()
    } else {
        "F9 FLOW  F1 cockpit  F2 x-ray  F3 lens  F4 beam   [] visuals   +/- zoom   space freeze   S snapshot   ? help   q quit".into()
    }
}

#[cfg(test)]
#[path = "flow_tests.rs"]
mod tests;
