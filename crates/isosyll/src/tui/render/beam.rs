//! Beam Canopy Prefix Trie, Trailing-Blank Endpoint Fuse, and Commit Surgery Theater (`F4`).
#![forbid(unsafe_code)]

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Gauge, Paragraph, Wrap};
use ratatui::Frame;

use super::Palette;
use crate::tui::app::App;

const WIDE_GATE_MARGIN: f32 = 0.6467;
const RESCORE_SKIP_MARGIN: f32 = 3.75;
const HANGOVER_MS: f64 = 600.0;

/// Full Beam Canopy & Commit Surgery view (`F4`).
pub(super) fn draw_beam_view(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(9),
            Constraint::Length(3),
            Constraint::Length(7.min(area.height / 3).max(4)),
        ])
        .split(area);

    draw_beam_canopy(frame, rows[0], app, p, 8);
    draw_endpoint_fuse(frame, rows[1], app, p);
    draw_commit_surgery(frame, rows[2], app, p);
}

/// Compact Beam Top-4 widget embedded in the Cockpit right rail at `V2+`.
pub(super) fn draw_beam_compact(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    draw_beam_canopy(frame, area, app, p, 4);
}

fn draw_beam_canopy(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette, max_rows: usize) {
    let b = &app.beam;
    let margin_str = b
        .top2_margin
        .map_or_else(|| "—".into(), |m| format!("Δ {m:.2}"));
    let title = format!(
        " BEAM CANOPY / B{}/{} · {} ",
        b.active_width, b.configured_width, margin_str
    );
    let block = p.block(&title);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 || inner.width < 12 {
        return;
    }

    if b.candidates.is_empty() {
        frame.render_widget(
            Paragraph::new("  Waiting for active speech hypotheses…")
                .style(Style::default().fg(p.muted)),
            inner,
        );
        return;
    }

    let mut lines = Vec::new();
    let prefix = b.shared_prefix.trim();
    if !prefix.is_empty() {
        lines.push(Line::from(vec![
            Span::styled(
                " locked ",
                Style::default().fg(p.green).add_modifier(Modifier::BOLD),
            ),
            Span::styled(prefix.to_owned(), Style::default().fg(p.foreground)),
        ]));
    }
    if let Some(m) = b.top2_margin {
        let gate_note = if m < WIDE_GATE_MARGIN {
            ("WIDE-ELIGIBLE", p.yellow)
        } else if m >= RESCORE_SKIP_MARGIN {
            ("HIGH-MARGIN", p.green)
        } else {
            ("NOMINAL", p.cyan)
        };
        lines.push(Line::from(vec![
            Span::styled(format!(" margin Δ {m:.2} "), Style::default().fg(p.muted)),
            Span::styled(
                format!("[{}]", gate_note.0),
                Style::default()
                    .fg(gate_note.1)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("  (relative mass over shown)", Style::default().fg(p.muted)),
        ]));
    }

    let prefix_len = prefix.len();
    let shown = b.candidates.len().min(max_rows);
    for (idx, cand) in b.candidates.iter().take(shown).enumerate() {
        let branch = if idx + 1 == shown { "└─" } else { "├─" };
        let bar = subcell_bar(cand.relative_mass, 8);
        let tail = cand
            .text
            .trim()
            .get(prefix_len..)
            .unwrap_or(cand.text.trim())
            .trim_start();
        let display_tail = if tail.is_empty() {
            cand.text.trim()
        } else {
            tail
        };
        let rank_color = if idx == 0 { p.cyan } else { p.muted };
        lines.push(Line::from(vec![
            Span::styled(format!(" {branch} "), Style::default().fg(p.border)),
            Span::styled(
                format!("#{} ", idx + 1),
                Style::default().fg(rank_color).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                bar,
                Style::default().fg(if idx == 0 { p.green } else { p.lavender }),
            ),
            Span::styled(
                format!(" {:3.0}% ", cand.relative_mass * 100.0),
                Style::default().fg(p.muted),
            ),
            Span::styled(
                display_tail.to_owned(),
                Style::default().fg(if idx == 0 { p.foreground } else { p.muted }),
            ),
        ]));
    }

    frame.render_widget(
        Paragraph::new(lines)
            .style(p.text())
            .wrap(Wrap { trim: false }),
        inner,
    );
}

fn draw_endpoint_fuse(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let block = p.block(" TRAILING-BLANK HANGOVER FUSE (600 ms) ");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 {
        return;
    }
    let (ratio, label, color) = match app.metrics.endpoint_remaining_ms {
        Some(rem) => {
            let elapsed = (HANGOVER_MS - rem as f64).clamp(0.0, HANGOVER_MS);
            (
                (elapsed / HANGOVER_MS).clamp(0.0, 1.0),
                format!(
                    "blank hangover {:.0} / 600 ms (commit in {rem} ms)",
                    elapsed
                ),
                if rem <= 160 { p.yellow } else { p.cyan },
            )
        }
        None => (0.0, "waiting for active speech".into(), p.muted),
    };
    frame.render_widget(
        Gauge::default()
            .ratio(ratio)
            .gauge_style(Style::default().fg(color).bg(p.background))
            .label(label),
        inner,
    );
}

fn draw_commit_surgery(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let block = p.block(" COMMIT SURGERY THEATER (stream c16/B16 pass) ");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 {
        return;
    }
    let Some(tr) = app.last_commit.as_ref() else {
        frame.render_widget(
            Paragraph::new("  Waiting for first endpoint commit pass…")
                .style(Style::default().fg(p.muted)),
            inner,
        );
        return;
    };
    let badge = if tr.revised {
        Span::styled(
            " ✦ REVISED ",
            Style::default().fg(p.yellow).add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled(
            " ✓ CONFIRMED ",
            Style::default().fg(p.green).add_modifier(Modifier::BOLD),
        )
    };
    let lines = vec![
        Line::from(vec![
            badge,
            Span::styled(
                format!(
                    " B{}→B{} · hyp #{} · wall {:.1} ms · cpu {:.1} ms",
                    tr.first_width,
                    tr.final_width,
                    tr.selected_hyp + 1,
                    tr.wall_ms,
                    tr.cpu_ms
                ),
                Style::default().fg(p.muted),
            ),
        ]),
        Line::from(vec![
            Span::styled(" live  ", Style::default().fg(p.muted)),
            Span::styled(tr.provisional.clone(), Style::default().fg(p.muted)),
        ]),
        Line::from(vec![
            Span::styled(
                " final ",
                Style::default().fg(p.green).add_modifier(Modifier::BOLD),
            ),
            Span::styled(tr.committed.clone(), Style::default().fg(p.foreground)),
        ]),
    ];
    frame.render_widget(
        Paragraph::new(lines)
            .style(p.text())
            .wrap(Wrap { trim: false }),
        inner,
    );
}

fn subcell_bar(fraction: f32, width: usize) -> String {
    const EIGHTHS: [char; 9] = [' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉', '█'];
    let total = (fraction.clamp(0.0, 1.0) * (width * 8) as f32).round() as usize;
    let mut out = String::with_capacity(width * 3);
    for i in 0..width {
        let cell = total.saturating_sub(i * 8).min(8);
        out.push(EIGHTHS[cell]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subcell_bar_respects_cell_width_at_extremes() {
        assert_eq!(subcell_bar(0.0, 8).chars().count(), 8);
        assert_eq!(subcell_bar(0.5, 8).chars().count(), 8);
        assert_eq!(subcell_bar(1.0, 8), "████████");
    }
}
