//! Interactive Visual Settings Drawer (`v`) and calm Night Ambient view (`F6` / `n`).
#![forbid(unsafe_code)]

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Gauge, Paragraph, Wrap};
use ratatui::Frame;

use super::transcript::{draw_transcript, TranscriptViewportCache};
use super::waveform::draw_waveform_panel;
use super::Palette;
use crate::tui::app::App;
use crate::tui::tiers::VisualTier;

/// Draw the interactive Visual Settings Drawer (`v` key).
pub(super) fn draw_visual_drawer(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let width = area.width.min(76);
    let height = area.height.min(21);
    if width < 24 || height < 10 {
        return;
    }
    let popup = Rect::new(
        area.x + area.width.saturating_sub(width) / 2,
        area.y + area.height.saturating_sub(height) / 2,
        width,
        height,
    );
    frame.render_widget(Clear, popup);

    let req = app.governor.requested;
    let eff = app.effective_tier();
    let mut lines = vec![
        Line::from(vec![
            Span::styled(
                " Visual Intensity ",
                Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "(keys 0-5 or [/] · active: {}{})",
                    app.governor.badge(),
                    if app.governor.reason().is_empty() {
                        String::new()
                    } else {
                        format!(" · {}", app.governor.reason())
                    }
                ),
                Style::default().fg(p.muted),
            ),
        ]),
        Line::from(""),
    ];

    for tier in VisualTier::ALL {
        let marker = if tier == req && tier == eff {
            "●"
        } else if tier == req {
            "◉"
        } else if tier == eff {
            "▸"
        } else {
            "○"
        };
        let style = if tier == req {
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD)
        } else if tier == eff {
            Style::default().fg(p.yellow)
        } else {
            Style::default().fg(p.foreground)
        };
        lines.push(Line::from(vec![
            Span::styled(
                format!(" {marker} {} {:<8} ", tier.code(), tier.name()),
                style,
            ),
            Span::styled(
                format!("{:>2}fps  {}", tier.active_fps(), tier.summary()),
                Style::default().fg(p.muted),
            ),
        ]));
    }

    lines.push(Line::from(""));
    lines.push(Line::from(vec![
        Span::styled(
            " Live Controls ",
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" (instant, zero ASR impact)", Style::default().fg(p.muted)),
    ]));
    lines.push(Line::from(format!(
        "  [a] Governor: {:<8}   [w] Waterfall: {:<6} ({})",
        app.governor.mode.label(),
        app.waterfall_mode.label(),
        if app.effective_sweep() {
            "sweep"
        } else {
            "scroll"
        }
    )));
    lines.push(Line::from(format!(
        "  [T] Theme:    {:<10} [C] Colormap:  {}",
        app.theme.label(),
        app.colormap.label()
    )));
    lines.push(Line::from(format!(
        "  [b] Wave:     {:<10} [M] Motion:    {}",
        app.wave_glyph.label(),
        if app.reduced_motion {
            "reduced"
        } else {
            "full"
        }
    )));
    lines.push(Line::from(format!(
        "  [P] Phonemes: {}",
        if app.show_phonemes {
            "ON (live acoustic)"
        } else {
            "OFF (low-power)"
        }
    )));
    lines.push(Line::from(format!(
        "  UI cost: {:.1}% CPU · {:.1} KiB/s TTY · render p95 {} ms",
        app.ui_cpu_pct,
        app.tty_kibs,
        app.metrics
            .ui_timing
            .render_p95_ms
            .map_or_else(|| "—".into(), |v| format!("{v:.1}"))
    )));
    lines.push(Line::styled(
        "  Esc / v to close",
        Style::default().fg(p.muted),
    ));

    frame.render_widget(
        Paragraph::new(lines)
            .block(p.block(" ISOSYLL / VISUAL SETTINGS "))
            .style(Style::default().fg(p.foreground).bg(p.surface))
            .wrap(Wrap { trim: false }),
        popup,
    );
}

/// Calm low-CPU Night Ambient view (`F6` / `n`), also auto-entered during extended silence.
pub(super) fn draw_night_view(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
    cache: &mut TranscriptViewportCache,
) {
    let parts = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(7.min(area.height / 3).max(3)),
            Constraint::Length(5),
            Constraint::Min(4),
        ])
        .split(area);

    draw_waveform_panel(frame, parts[0], app, p);

    let s = &app.sleep;
    let journal_ratio = if s.journal_capacity == 0 {
        0.0
    } else {
        (s.journal_samples as f64 / s.journal_capacity as f64).clamp(0.0, 1.0)
    };
    let breathing = app.governor.fx_allowed(app.reduced_motion)
        && crate::tui::fx::night_breath(app.now_ms) > 0.5;
    let gate_block = p
        .block(" NIGHT AMBIENT · SMART SLEEP & 30 s ZERO-LOSS JOURNAL ")
        .border_style(Style::default().fg(if breathing { p.lavender } else { p.border }));
    let gate_inner = gate_block.inner(parts[1]);
    frame.render_widget(gate_block, parts[1]);
    if gate_inner.height >= 2 {
        let gparts = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(1), Constraint::Min(1)])
            .split(gate_inner);
        frame.render_widget(
            Gauge::default()
                .ratio(journal_ratio)
                .gauge_style(Style::default().fg(p.lavender).bg(p.background))
                .label(format!(
                    "JOURNAL {:.1}s / {:.0}s · wakes {} · duty {:.1}%",
                    s.journal_samples as f64 / 16_000.0,
                    s.journal_capacity as f64 / 16_000.0,
                    s.wake_count,
                    s.duty_cycle * 100.0
                )),
            gparts[0],
        );
        frame.render_widget(
            Paragraph::new(format!(
                " State {} · Earshot {} frames · Sentinel {} hops · skipped {:.1}s · n/F1 cockpit",
                s.state.label(),
                s.earshot_frames,
                s.sentinel_hops,
                s.skipped_samples as f64 / 16_000.0
            ))
            .style(Style::default().fg(p.muted)),
            gparts[1],
        );
    }

    draw_transcript(frame, parts[2], app, p, cache);
}
