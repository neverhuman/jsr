//! Header, telemetry rail, footer, compact-state, and help panels.

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph, Wrap};
use ratatui::Frame;

use super::live_diff::live_learn_header_badge;
use super::transcript::{draw_transcript, TranscriptViewportCache};
use super::waterfall::draw_waterfall;
use super::{state_color, Palette};
use crate::tui::app::App;
use crate::tui::sanitize::sanitize_display;
use crate::tui::tiers::ViewMode;
use crate::tui::visual::source_time;

pub(super) fn draw_header(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let badge_color = if app.governor.is_degraded() {
        p.yellow
    } else {
        p.cyan
    };
    let mut line_spans = vec![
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
        Span::styled("  [", Style::default().fg(p.border)),
        Span::styled(
            app.governor.badge(),
            Style::default()
                .fg(badge_color)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled("]", Style::default().fg(p.border)),
        Span::styled(
            if app.voice.is_enabled() {
                if app.voice.held_in_train {
                    "  [◎ WAKE·TR]"
                } else if app.voice.effective_wake_only() {
                    "  [◎ WAKE]"
                } else {
                    "  [◉ PILOT]"
                }
            } else {
                ""
            },
            Style::default()
                .fg(if app.voice.effective_wake_only() {
                    p.yellow
                } else {
                    p.green
                })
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
    ];
    if let Some(learn_badge) = live_learn_header_badge(app) {
        let color = if app.live_learn.counts.flagged > 0 || app.live_learn.counts.low_conf > 0 {
            p.yellow
        } else {
            p.green
        };
        line_spans.push(Span::styled(
            learn_badge,
            Style::default().fg(color).add_modifier(Modifier::BOLD),
        ));
    }
    if area.width >= 120 {
        line_spans.push(Span::styled("   ", p.text()));
        for mode in ViewMode::ALL {
            let active = mode == app.view;
            line_spans.push(Span::styled(
                format!(" {} ", mode.short_label()),
                if active {
                    Style::default()
                        .fg(p.cyan)
                        .add_modifier(Modifier::BOLD | Modifier::UNDERLINED)
                } else {
                    Style::default().fg(p.muted)
                },
            ));
        }
    }
    let source = Line::from(vec![
        Span::styled("  ", p.text()),
        Span::styled(sanitize_display(&app.source).into_owned(), p.text()),
        Span::styled(
            format!("   {}", sanitize_display(&app.input_format)),
            Style::default().fg(p.muted),
        ),
        Span::styled(
            if app.governor.reason().is_empty() {
                String::new()
            } else {
                format!("   · gov: {}", app.governor.reason())
            },
            Style::default().fg(p.yellow),
        ),
    ]);
    frame.render_widget(
        Paragraph::new(vec![Line::from(line_spans), source]).style(p.text()),
        area,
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

pub(super) fn draw_rail(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
    lut: &[[u8; 3]; 256],
    allow_rail_waterfall: bool,
) {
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
            " visuals      {} ({})",
            app.governor.badge(),
            app.theme.label()
        )),
        Line::from(format!(
            " UI p50/p95   {} / {} ms",
            short_ms(m.ui_timing.frame_p50_ms),
            short_ms(m.ui_timing.frame_p95_ms)
        )),
        Line::from(format!(
            " render p95   {} ms · {:.1} KiB/s",
            short_ms(m.ui_timing.render_p95_ms),
            app.tty_kibs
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
        if line.style == Style::default() {
            line.style = label;
        }
    }
    if allow_rail_waterfall && app.spectrum && inner.height >= 12 {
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
        draw_waterfall(frame, parts[1], app, p, lut);
    } else {
        frame.render_widget(
            Paragraph::new(lines)
                .style(p.text())
                .wrap(Wrap { trim: false }),
            inner,
        );
    }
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
    let first = if app.train_error.is_some() {
        Line::styled(
            format!(
                " Training paused · {} unsaved · F7 details · dictation continues",
                app.training_pending_count()
            ),
            Style::default().fg(p.red).add_modifier(Modifier::BOLD),
        )
    } else if let Some(toast) = app.active_toast() {
        Line::styled(
            format!(" ★ {toast}"),
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
        )
    } else if warning.is_none() {
        Line::from(vec![
            Span::styled(
                format!(" {} ", app.state.label()),
                Style::default().fg(state_color(app, p)),
            ),
            Span::styled(
                if area.width >= 110 {
                    format!(
                        "· {} · {} · {} Hz · UI {} ms · render {} ms · {:.1} KiB/s · {} draws",
                        source_time(app.metrics.audio_samples),
                        app.governor.badge(),
                        app.refresh_fps,
                        short_ms(app.metrics.ui_timing.frame_p50_ms),
                        short_ms(app.metrics.ui_timing.render_p95_ms),
                        app.tty_kibs,
                        app.metrics.draws
                    )
                } else {
                    format!(
                        "· {} · {} · {} Hz · UI {} ms",
                        source_time(app.metrics.audio_samples),
                        app.governor.badge(),
                        app.refresh_fps,
                        short_ms(app.metrics.ui_timing.frame_p50_ms)
                    )
                },
                Style::default().fg(p.muted),
            ),
            Span::styled(
                if app.spectrum || app.effective_tier().wants_mel() {
                    if app.effective_sweep() {
                        " · sweep"
                    } else {
                        " · scroll"
                    }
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
    let controls = if app.view == ViewMode::Train {
        if area.width >= 110 {
            " Read twice · >30% auto-accept · u/Backspace undo/go back · F7 exit · j skip · f rate · q finish"
        } else {
            " Read twice · >30% auto-accept · u/Backspace undo/go back · q finish"
        }
    } else if app.resource_history || app.view == ViewMode::Resources {
        " ←/→ sessions · m cockpit · [/] visuals · v settings · Space freeze · p pause · q finish"
    } else if area.width >= 110 {
        if app.live_learn.counts.flagged > 0 || app.live_learn.counts.low_conf > 0 {
            " L learn · d REVIEW SNIPPETS · [/] visuals · v settings · F1-F7 views · y copy · ? help · q finish"
        } else {
            " L learn · d snippets · [/] 0-5 visuals · v settings · F9 FLOW · F1-F7 views · t Train · T theme · C map · w sweep · m resources · n night · y copy · ? help · q finish"
        }
    } else {
        " L learn · d snippets · [/] visuals · ? help · q finish"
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
        Paragraph::new(format!(
            " ISOSYLL · {} · {}",
            app.state.label(),
            app.governor.badge()
        ))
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
            Line::from(" [/] visuals · ? help · p pause · q finish"),
        ])
        .style(Style::default().fg(p.muted)),
        parts[2],
    );
}

pub(super) fn draw_help(frame: &mut Frame<'_>, area: Rect, _app: &App, p: Palette) {
    let width = area.width.min(78);
    let height = area.height.min(25);
    let popup = Rect::new(
        area.x + area.width.saturating_sub(width) / 2,
        area.y + area.height.saturating_sub(height) / 2,
        width,
        height,
    );
    frame.render_widget(Clear, popup);
    let help = vec![
        Line::styled(
            " Isosyll Observatory Controls",
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
        ),
        Line::from(""),
        Line::from(" [/] or 0-5       Step or jump Visual Tier (V0 Stealth .. V5 Cinema)"),
        Line::from(" v / V / /        Visual Settings Drawer / Voice Pilot (Off→Pilot→Wake) / Voice Palette"),
        Line::from(" L / d / D        Toggle Live Learn / Diff Review / Offline Teacher Models"),
        Line::from(" F1-F7 / Tab      Switch view (Cockpit/X-Ray/Lens/Beam/Resources/Night/Train)"),
        Line::from(" F9              FLOW showcase (V5/Ocean); +/- zoom 2–20s, F1 cockpit"),
        Line::from(" ↑/↓ in X-Ray    Scroll encoder stages; inspectors enable required visual tier"),
        Line::from(" v                Open Visual Settings Drawer (tier, theme, governor)"),
        Line::from(" F7 / t           Arm Train; leaving Train cancels unsaved takes"),
        Line::from(" Train >30%       Auto-accept at utterance end; u/Backspace undo/go back"),
        Line::from(" Train read twice Each prompt needs two separate accepted readings"),
        Line::from(" Train k/r/j/f    Keep / Redo / Skip / Rate; d mic, +/- hangover"),
        Line::from(" Saved Undo       Withdraw from future datasets; durable files retained"),
        Line::from(" T / C            Cycle OKLab Theme / Cycle 256-entry Mel Colormap"),
        Line::from(" w / b / a        Scroll↔Sweep / Braille↔Blocks / Auto-Governor"),
        Line::from(" s / m / n        Toggle spectrum / Resource history / Night ambient"),
        Line::from(" y                Copy retained transcript to clipboard (OSC-52)"),
        Line::from(" Space / p        Freeze visual display / Pause capture or replay"),
        Line::from(" PgDn / PgUp / g  Scroll older / newer / newest at top"),
        Line::from(" ? / Esc          Toggle help / Close overlay"),
        Line::from(" q / Ctrl-C       Stop & drain (5s) / Cancel & restore TTY"),
        Line::from(""),
        Line::from(" Visual levels never alter ASR accuracy or transcript output."),
        Line::from(" LIVE is provisional; FINAL completed the stream commit pass."),
        Line::from(" Highlighted words changed in the latest lexical revision."),
        Line::from(" CPU energy is an OS estimate for this app; unavailable on Linux."),
        Line::from(" Metrics save automatically; --history off disables saving."),
    ];
    frame.render_widget(
        Paragraph::new(help)
            .block(p.block(" ISOSYLL / HELP "))
            .style(p.text())
            .wrap(Wrap { trim: false }),
        popup,
    );
}
