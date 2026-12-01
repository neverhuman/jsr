//! Renderer for the `F1 Cockpit` `[D]` Teacher Model Inventory & Manual Pull modal.
#![forbid(unsafe_code)]

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph};
use ratatui::Frame;
use ultra_personal::LiveClipState;

use super::Palette;
use crate::tui::app::App;
use crate::tui::sanitize::sanitize_display;

/// Format a compact header status pill when Live Learn is active or snippets need attention.
pub(super) fn live_learn_header_badge(app: &App) -> Option<String> {
    let ll = &app.live_learn;
    if !ll.active && ll.counts.flagged == 0 && ll.counts.low_conf == 0 {
        return None;
    }
    if let Some(st) = &ll.worker_status {
        if st.state == "downloading" {
            let msg = st.download_status.as_deref().unwrap_or("pulling teacher…");
            return Some(format!("  [↓ {}]", truncate(msg, 28)));
        }
        if st.state == "checking_model" {
            return Some("  [◌ CHECK MODEL]".to_owned());
        }
    }
    let prefix = if ll.active { "● LEARN" } else { "○ LEARN" };
    let low_part = if ll.counts.low_conf > 0 {
        format!(" ⚠{}", ll.counts.low_conf)
    } else {
        String::new()
    };
    Some(format!(
        "  [{prefix} Q:{} ✓{} ⚡{}{low_part}]",
        ll.counts.queued,
        ll.counts.auto_admitted + ll.counts.user_admitted,
        ll.counts.flagged
    ))
}

/// Format an inline transcript chip for a finalized Cockpit segment if tracked by Live Learn.
pub(super) fn segment_live_badge(app: &App, segment_id: u64, p: Palette) -> Option<Span<'static>> {
    let state = app.live_learn.segment_badges.get(&segment_id)?;
    let (label, color) = match state {
        LiveClipState::Queued => match app.live_learn.segment_low_conf.get(&segment_id) {
            Some(&conf) => (format!("  ⚠ LOW {:.0}%", conf * 100.0), p.yellow),
            None => ("  ◌ Q".to_owned(), p.muted),
        },
        LiveClipState::AutoAdmitted { .. } => ("  ✓ AUTO-TRAINED".to_owned(), p.green),
        LiveClipState::UserAdmitted { .. } => ("  ★ TRAINED".to_owned(), p.cyan),
        LiveClipState::FlaggedDiff { teacher_text, .. } => (
            format!(
                "  ⚡ DIFF → \"{}\"",
                truncate(&sanitize_display(teacher_text), 44)
            ),
            p.yellow,
        ),
        LiveClipState::Discarded { .. } => ("  · skipped".to_owned(), p.border),
    };
    Some(Span::styled(
        label,
        Style::default().fg(color).add_modifier(Modifier::BOLD),
    ))
}

pub(super) fn truncate(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i + 1 >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

/// Render the centered `[D]` Teacher Models status & selection modal over `F1 Cockpit`.
pub(super) fn draw_live_models_overlay(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let w = area.width.saturating_sub(6).clamp(52, 108).min(area.width);
    let h = area.height.saturating_sub(4).clamp(12, 20).min(area.height);
    let rect = Rect {
        x: area.x + area.width.saturating_sub(w) / 2,
        y: area.y + area.height.saturating_sub(h) / 2,
        width: w,
        height: h,
    };
    frame.render_widget(Clear, rect);
    let outer = p.block(" LIVE LEARN · [D] OFFLINE TEACHER MODELS (SAFETENSORS) ");
    let inner = outer.inner(rect);
    frame.render_widget(outer, rect);
    if inner.width < 24 || inner.height < 6 {
        return;
    }

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(4),
            Constraint::Length(1),
        ])
        .split(inner);

    let ll = &app.live_learn;
    let dir_txt = if let Some(d) = ll.cfg.teacher_models_dir.as_ref() {
        d.display().to_string()
    } else if let Some(auth) = ll.hf_auth.as_ref() {
        auth.models_dir.clone()
    } else {
        "~/.local/share/isosyll/teacher-models".to_owned()
    };
    let token_line = if ll.hf_token_prompt {
        let masked = "•".repeat(ll.hf_token_buf.chars().count().min(36));
        Line::from(vec![
            Span::styled(
                " HF Token      : ",
                Style::default().fg(p.yellow).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("{masked}▌"),
                Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                "  [Enter] Save (0600)  [Esc] Cancel",
                Style::default().fg(p.muted),
            ),
        ])
    } else if let Some(auth) = ll.hf_auth.as_ref().filter(|a| a.configured) {
        Line::from(vec![
            Span::styled(" HF Token      : ", Style::default().fg(p.muted)),
            Span::styled(
                format!("✓ {}", sanitize_display(&auth.source)),
                Style::default().fg(p.green).add_modifier(Modifier::BOLD),
            ),
            Span::styled("  ([h] update)", Style::default().fg(p.muted)),
        ])
    } else {
        Line::from(vec![
            Span::styled(" HF Token      : ", Style::default().fg(p.muted)),
            Span::styled(
                "○ not set — press [h] to paste HF token",
                Style::default().fg(p.yellow).add_modifier(Modifier::BOLD),
            ),
        ])
    };
    let header = vec![
        Line::from(vec![
            Span::styled(" Active Teacher: ", Style::default().fg(p.muted)),
            Span::styled(
                sanitize_display(&ll.cfg.teacher_model).into_owned(),
                Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "   Auto-Pull: {}",
                    if ll.cfg.auto_pull { "ON" } else { "OFF" }
                ),
                Style::default().fg(if ll.cfg.auto_pull { p.green } else { p.yellow }),
            ),
        ]),
        Line::from(vec![
            Span::styled(" Weights Root  : ", Style::default().fg(p.muted)),
            Span::styled(sanitize_display(&dir_txt).into_owned(), p.text()),
        ]),
        token_line,
    ];
    frame.render_widget(Paragraph::new(header).style(p.text()), rows[0]);

    let list_block = p.block(" REGISTERED LEADERBOARD MODELS ");
    let list_inner = list_block.inner(rows[1]);
    frame.render_widget(list_block, rows[1]);
    if let Some(err) = &ll.model_inventory_err {
        frame.render_widget(
            Paragraph::new(format!("  ! {}", sanitize_display(err)))
                .style(Style::default().fg(p.yellow)),
            list_inner,
        );
    } else if ll.model_rows.is_empty() {
        frame.render_widget(
            Paragraph::new("  Press [r] to refresh local teacher inventory.")
                .style(Style::default().fg(p.muted)),
            list_inner,
        );
    } else {
        let vis = usize::from(list_inner.height.max(1));
        let start = ll.model_selected.saturating_sub(vis.saturating_sub(1));
        let mut lines = Vec::new();
        let active_list: Vec<&str> = ll
            .cfg
            .teacher_model
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        for (idx, row) in ll.model_rows.iter().enumerate().skip(start).take(vis) {
            let sel = idx == ll.model_selected;
            let active_pos = active_list.iter().position(|&m| m == row.alias);
            let (badge, badge_color) = if !row.native_rust_supported {
                ("PHASE 3", p.muted)
            } else {
                match row.status.as_str() {
                    "ready" => ("READY ✓", p.green),
                    "corrupt" => ("CORRUPT!", p.red),
                    _ => ("MISSING", p.yellow),
                }
            };
            let style = if sel {
                Style::default().fg(p.cyan).add_modifier(Modifier::BOLD)
            } else {
                p.text()
            };
            lines.push(Line::from(vec![
                Span::styled(if sel { "▶ " } else { "  " }, style),
                Span::styled(
                    format!("{:<8} ", badge),
                    Style::default()
                        .fg(badge_color)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(format!("#{:<2} {:<26} ", row.rank, row.alias), style),
                Span::styled(
                    format!(
                        "{:>4.2}% WER  {:>5.2} GiB  {}",
                        row.wer_pct, row.approx_gib, row.license
                    ),
                    Style::default().fg(p.muted),
                ),
                Span::styled(
                    if let Some(pos) = active_pos {
                        if active_list.len() >= 2 {
                            format!("  [ACTIVE {}/{}]", pos + 1, active_list.len())
                        } else {
                            "  [ACTIVE]".to_owned()
                        }
                    } else if let Some(err) = &row.error {
                        format!("  ! {}", sanitize_display(err))
                    } else {
                        String::new()
                    },
                    Style::default()
                        .fg(if row.error.is_some() { p.red } else { p.green })
                        .add_modifier(Modifier::BOLD),
                ),
            ]));
        }
        frame.render_widget(Paragraph::new(lines).style(p.text()), list_inner);
    }

    let footer = Line::from(vec![
        Span::styled(
            " [Enter]",
            Style::default().fg(p.green).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" Solo  ", Style::default().fg(p.muted)),
        Span::styled(
            "[+]",
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" 2-Family Consensus  ", Style::default().fg(p.muted)),
        Span::styled(
            "[h]",
            Style::default().fg(p.yellow).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" HF Token  ", Style::default().fg(p.muted)),
        Span::styled(
            "[r]",
            Style::default().fg(p.yellow).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" Refresh  ", Style::default().fg(p.muted)),
        Span::styled(
            "[Esc/D]",
            Style::default().fg(p.muted).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" Close", Style::default().fg(p.muted)),
    ]);
    frame.render_widget(Paragraph::new(footer).style(p.text()), rows[2]);
}
