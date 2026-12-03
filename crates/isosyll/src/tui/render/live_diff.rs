//! Renderer for `F1 Cockpit` `[d]` Snippets, Low-Confidence & Diff Review drawer:
//! surfaces low-confidence recordings and Fast-vs-Teacher diffs with 1-key listen & inline edit.
#![forbid(unsafe_code)]

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph, Wrap};
use ratatui::Frame;
use ultra_personal::{
    align_words, normalise_words, representative_teacher_score, DecidedBy, LiveClipState,
    WordMatchState,
};

pub(super) use super::live_models::{live_learn_header_badge, segment_live_badge, truncate};
use super::Palette;
use crate::tui::app::App;
use crate::tui::live_learn::SnippetFilter;
use crate::tui::sanitize::sanitize_display;

/// Render the centered `[d]` Audio Bank, Confidence Rank & Text Editor drawer over `F1 Cockpit`.
pub(super) fn draw_live_diff_overlay(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let w = area.width.saturating_sub(4).clamp(52, 124).min(area.width);
    let h = area.height.saturating_sub(2).clamp(16, 29).min(area.height);
    let rect = Rect {
        x: area.x + area.width.saturating_sub(w) / 2,
        y: area.y + area.height.saturating_sub(h) / 2,
        width: w,
        height: h,
    };
    frame.render_widget(Clear, rect);
    let outer = p.block(" LIVE LEARN · [d] AUDIO BANK, CONFIDENCE RANK & TEXT EDITOR ");
    let inner = outer.inner(rect);
    frame.render_widget(outer, rect);
    if inner.width < 24 || inner.height < 11 {
        return;
    }

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(4),
            Constraint::Length(9),
            Constraint::Length(2),
        ])
        .split(inner);

    draw_summary(frame, rows[0], app, p);
    draw_snippet_list(frame, rows[1], app, p);
    draw_selected_detail(frame, rows[2], app, p);
    draw_controls(frame, rows[3], app, p);
}

fn draw_summary(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let ll = &app.live_learn;
    let prof = ll.profile_id.as_deref().unwrap_or("(press [L] to arm)");
    let worker = match &ll.worker_status {
        Some(st) if st.state == "downloading" => {
            st.download_status.as_deref().unwrap_or("downloading…")
        }
        Some(st) if st.state == "scoring" => "scoring…",
        Some(st) if st.state == "paused_for_asr" => "yielding to live speech",
        Some(st) if st.state == "error" => st.last_error.as_deref().unwrap_or("worker error"),
        Some(_) => "idle",
        None => "ready",
    };
    let tab_style = |active: bool| {
        if active {
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(p.muted)
        }
    };
    let sort_label = ll.snippet_sort.label();
    let lines = vec![
        Line::from(vec![
            Span::styled(" Profile: ", Style::default().fg(p.muted)),
            Span::styled(
                sanitize_display(prof).into_owned(),
                Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("   Train: {}  ", ll.profile_train_count),
                Style::default().fg(p.green).add_modifier(Modifier::BOLD),
            ),
            Span::styled("Teacher: ", Style::default().fg(p.muted)),
            Span::styled(
                format!("{} ({worker})", sanitize_display(&ll.cfg.teacher_model)),
                Style::default().fg(p.foreground),
            ),
            Span::styled(
                format!("  Q:{}", ll.counts.queued),
                Style::default().fg(p.muted),
            ),
        ]),
        Line::from(vec![
            Span::styled(
                format!(" [1] Review ({}) ", ll.review_count),
                tab_style(ll.snippet_filter == SnippetFilter::NeedsReview),
            ),
            Span::styled(
                format!("[2] Low ({}) ", ll.low_conf_total),
                tab_style(ll.snippet_filter == SnippetFilter::LowConfidence),
            ),
            Span::styled(
                format!("[3] Auto ({}) ", ll.auto_bank_count),
                tab_style(ll.snippet_filter == SnippetFilter::AutoBank),
            ),
            Span::styled(
                format!("[4] Trained ({}) ", ll.trained_count),
                tab_style(ll.snippet_filter == SnippetFilter::Trained),
            ),
            Span::styled(
                format!("[5] All ({}) ", ll.all_snippet_count),
                tab_style(ll.snippet_filter == SnippetFilter::All),
            ),
            Span::styled("· [s] ", Style::default().fg(p.muted)),
            Span::styled(
                sort_label,
                Style::default().fg(p.yellow).add_modifier(Modifier::BOLD),
            ),
        ]),
    ];
    frame.render_widget(Paragraph::new(lines).style(p.text()), area);
}

fn draw_snippet_list(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let ll = &app.live_learn;
    let tab_name = match ll.snippet_filter {
        SnippetFilter::NeedsReview => "NEEDS REVIEW (DIFFS + LOW CONF)",
        SnippetFilter::LowConfidence => "LOW TEACHER CONFIDENCE (CHASE)",
        SnippetFilter::AutoBank => "AUTO-ACCEPTED AUDIO BANK (HIGH TEACHER CONF)",
        SnippetFilter::Trained => "TRAINED AUDIO BANK (AUTO + EDITED)",
        SnippetFilter::All => "FULL AUDIO BANK",
    };
    let title = if ll.visible_snippets.is_empty() {
        format!(" {tab_name} ")
    } else {
        format!(
            " {tab_name} ({}/{}) ",
            ll.selected.min(ll.visible_snippets.len().saturating_sub(1)) + 1,
            ll.visible_snippets.len()
        )
    };
    let block = p.block(&title);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if ll.visible_snippets.is_empty() {
        let msg = if let Some(st) = &ll.worker_status {
            if st.state == "downloading" {
                format!(
                    "  ↓ {}",
                    st.download_status
                        .as_deref()
                        .unwrap_or("Downloading teacher SafeTensors weights…")
                )
            } else if st.state == "error" {
                format!(
                    "  ! Teacher worker error: {}",
                    st.last_error.as_deref().unwrap_or("unknown")
                )
            } else {
                "  No clips in this tab. Press [5] for Full Audio Bank or speak naturally.".into()
            }
        } else if ll.active {
            "  No clips in this tab yet — speak naturally or press [5] for Full Audio Bank.".into()
        } else {
            "  Press [L] in Cockpit to arm Live Learn, or [5] to browse saved clips.".into()
        };
        frame.render_widget(
            Paragraph::new(msg).style(Style::default().fg(p.muted)),
            inner,
        );
        return;
    }
    let vis = usize::from(inner.height.max(1));
    let start = ll.selected.saturating_sub(vis.saturating_sub(1));
    let mut lines = Vec::new();
    for (idx, item) in ll.visible_snippets.iter().enumerate().skip(start).take(vis) {
        let sel = idx == ll.selected;
        let marker = if sel { "▶ " } else { "  " };
        let fast_conf_pct =
            (item.capture.fast_min_conf.min(item.capture.fast_mean_conf) * 100.0).round() as u32;
        let teacher_pct = item.teacher_mean_prob().map(|m| (m * 100.0).round() as u32);
        let (tag, tag_color, primary_text, secondary_text) = match &item.state {
            LiveClipState::AutoAdmitted {
                admitted_text,
                decided_by,
                ..
            } => {
                let badge = match decided_by {
                    DecidedBy::AutoTeacherConsensus => "[★2/2]",
                    DecidedBy::AutoTeacherHighConf => "[★AUT]",
                    _ => "[AUTO]",
                };
                (badge, p.green, admitted_text.as_str(), None)
            }
            LiveClipState::FlaggedDiff {
                teacher_text,
                consensus: Some((a, t)),
                ..
            } if a == t && *t >= 2 => (
                "★2/2 ",
                p.green,
                item.capture.fast_text.as_str(),
                Some(teacher_text.as_str()),
            ),
            LiveClipState::FlaggedDiff {
                teacher_text,
                consensus: Some(_),
                ..
            } => (
                "SPLIT",
                p.yellow,
                item.capture.fast_text.as_str(),
                Some(teacher_text.as_str()),
            ),
            LiveClipState::FlaggedDiff { teacher_text, .. } => (
                "[DIFF]",
                p.yellow,
                item.capture.fast_text.as_str(),
                Some(teacher_text.as_str()),
            ),
            LiveClipState::UserAdmitted { admitted_text, .. } => {
                ("[EDIT]", p.cyan, admitted_text.as_str(), None)
            }
            LiveClipState::Queued if item.capture.is_low_confidence() => {
                ("[LOW ]", p.red, item.capture.fast_text.as_str(), None)
            }
            LiveClipState::Queued => ("[ Q  ]", p.muted, item.capture.fast_text.as_str(), None),
            LiveClipState::Discarded { .. } => {
                ("[DROP]", p.border, item.capture.fast_text.as_str(), None)
            }
        };
        let style = if sel {
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD)
        } else {
            p.text()
        };
        let (t_label, t_color) = match teacher_pct {
            Some(pct) if pct >= 90 => (format!("T:{pct:>3}% "), p.green),
            Some(pct) if pct >= 75 => (format!("T:{pct:>3}% "), p.yellow),
            Some(pct) => (format!("T:{pct:>3}% "), p.red),
            None => ("T: --  ".to_owned(), p.muted),
        };
        let mut spans = vec![
            Span::styled(marker, style),
            Span::styled(
                format!("{tag} "),
                Style::default().fg(tag_color).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("{:>4.1}s ", item.capture.duration_sec),
                Style::default().fg(p.muted),
            ),
            Span::styled(
                t_label,
                Style::default().fg(t_color).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("F:{fast_conf_pct:>3}%  "),
                Style::default().fg(if fast_conf_pct < 75 {
                    p.yellow
                } else {
                    p.muted
                }),
            ),
            Span::styled(
                truncate(
                    &sanitize_display(primary_text),
                    if secondary_text.is_some() { 26 } else { 58 },
                ),
                style,
            ),
        ];
        if let Some(right) = secondary_text {
            spans.push(Span::styled(" → ", Style::default().fg(p.muted)));
            spans.push(Span::styled(
                truncate(&sanitize_display(right), 34),
                Style::default().fg(p.green),
            ));
        }
        lines.push(Line::from(spans));
    }
    frame.render_widget(Paragraph::new(lines).style(p.text()), inner);
}

fn draw_selected_detail(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let ll = &app.live_learn;
    let block = p.block(" AUDIO BANK DETAIL · [Space] LISTEN · [r] REPLAY · [e] EDIT TEXT ");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let Some(item) = ll.selected_snippet() else {
        return;
    };

    let teacher_info = match &item.state {
        LiveClipState::FlaggedDiff {
            teacher_text,
            model_id,
            mean_prob,
            reason,
            ..
        } => Some((
            teacher_text.as_str(),
            model_id.as_str(),
            *mean_prob,
            reason.as_str(),
        )),
        LiveClipState::AutoAdmitted { decided_by, .. } => {
            let reason = match decided_by {
                DecidedBy::AutoTeacherConsensus => "auto-accepted (teacher consensus)",
                DecidedBy::AutoTeacherHighConf => "auto-accepted (high teacher conf)",
                _ => "auto-accepted (fast == teacher)",
            };
            representative_teacher_score(&item.scores).map(|s| {
                (
                    s.teacher_text.as_str(),
                    s.model_id.as_str(),
                    s.teacher_mean_prob,
                    reason,
                )
            })
        }
        _ => representative_teacher_score(&item.scores).map(|s| {
            (
                s.teacher_text.as_str(),
                s.model_id.as_str(),
                s.teacher_mean_prob,
                "scored",
            )
        }),
    };

    let mut fast_spans = vec![Span::styled(
        " Fast (Isosyll) : ",
        Style::default().fg(p.muted).add_modifier(Modifier::BOLD),
    )];
    let mut lines = Vec::new();
    if let Some((teacher_text, model_id, mean_prob, reason)) = teacher_info {
        let fast_words = normalise_words(&item.capture.fast_text);
        let teacher_words = normalise_words(teacher_text);
        let fast_align = align_words(&fast_words, &teacher_words);
        let teacher_align = align_words(&teacher_words, &fast_words);
        append_aligned_tokens(
            &mut fast_spans,
            &item.capture.fast_text,
            &fast_align.ref_states,
            p.text(),
            Style::default().fg(p.yellow).add_modifier(Modifier::BOLD),
        );
        let mut teacher_spans = vec![Span::styled(
            format!(" Teacher ({}) : ", truncate(model_id, 14)),
            Style::default().fg(p.green).add_modifier(Modifier::BOLD),
        )];
        append_aligned_tokens(
            &mut teacher_spans,
            teacher_text,
            &teacher_align.ref_states,
            Style::default().fg(p.foreground),
            Style::default().fg(p.green).add_modifier(Modifier::BOLD),
        );
        lines.push(Line::from(fast_spans));
        lines.push(Line::from(teacher_spans));
        if let LiveClipState::AutoAdmitted { admitted_text, .. }
        | LiveClipState::UserAdmitted { admitted_text, .. } = &item.state
        {
            if normalise_words(admitted_text) != normalise_words(teacher_text) {
                lines.push(Line::from(vec![
                    Span::styled(
                        " Admitted Text  : ",
                        Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        sanitize_display(admitted_text).into_owned(),
                        Style::default().fg(p.cyan),
                    ),
                ]));
            }
        }
        if !ll.editing {
            let qual_pct = item.quality_score().map_or(0.0, |q| q * 100.0);
            let min_pct = item.teacher_min_prob().unwrap_or(0.0) * 100.0;
            lines.push(Line::styled(
                format!(
                    " Clip: {:.1}s · {:.0} WPM · Quality {:.0}% · Teacher {:.0}%/min {:.0}% · Fast {:.0}% · {}",
                    item.capture.duration_sec,
                    item.capture.wpm,
                    qual_pct,
                    mean_prob * 100.0,
                    min_pct,
                    item.capture.fast_mean_conf * 100.0,
                    sanitize_display(reason)
                ),
                Style::default().fg(p.muted),
            ));
        }
    } else {
        append_low_conf_tokens(
            &mut fast_spans,
            &item.capture.fast_text,
            &item.capture.low_conf_words,
            p.text(),
            Style::default().fg(p.red).add_modifier(Modifier::BOLD),
        );
        lines.push(Line::from(fast_spans));
        lines.push(Line::styled(
            " Offline Teacher: queued — press [Space] to listen now or [e] to edit & save to training set.",
            Style::default().fg(p.muted),
        ));
        if !ll.editing {
            lines.push(Line::styled(
                format!(
                    " Clip: {:.1}s · {:.0} WPM · Fast min {:.0}% / mean {:.0}% · low-conf words: {}",
                    item.capture.duration_sec,
                    item.capture.wpm,
                    item.capture.fast_min_conf * 100.0,
                    item.capture.fast_mean_conf * 100.0,
                    if item.capture.low_conf_words.is_empty() {
                        "none".to_owned()
                    } else {
                        item.capture.low_conf_words.join(", ")
                    }
                ),
                Style::default().fg(p.yellow),
            ));
        }
    }

    if ll.editing {
        let seed_tag = ll.editor.active_seed_label().unwrap_or("Edit");
        let (before, cur, after) = ll.editor.split_for_render();
        lines.push(Line::from(vec![
            Span::styled(
                format!(" Edit [{seed_tag}] : "),
                Style::default().fg(p.magenta).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                sanitize_display(before).into_owned(),
                Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                sanitize_display(cur).into_owned(),
                Style::default()
                    .fg(p.background)
                    .bg(p.cyan)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                sanitize_display(after).into_owned(),
                Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
            ),
        ]));
    }
    frame.render_widget(
        Paragraph::new(lines)
            .wrap(Wrap { trim: false })
            .style(p.text()),
        inner,
    );
}

fn draw_controls(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let line = if app.live_learn.editing {
        Line::from(vec![
            Span::styled(
                " [←/→]",
                Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" Move ", Style::default().fg(p.muted)),
            Span::styled(
                "[Alt+←/→]",
                Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" Word ", Style::default().fg(p.muted)),
            Span::styled(
                "[Ctrl+W]",
                Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" DelWord ", Style::default().fg(p.muted)),
            Span::styled(
                "[Tab]",
                Style::default().fg(p.magenta).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" Seed ", Style::default().fg(p.muted)),
            Span::styled(
                "[Ctrl+P/F2]",
                Style::default().fg(p.yellow).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" Listen ", Style::default().fg(p.muted)),
            Span::styled(
                "[Enter]",
                Style::default().fg(p.green).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" Save ", Style::default().fg(p.muted)),
            Span::styled(
                "[Esc]",
                Style::default().fg(p.red).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" Cancel", Style::default().fg(p.muted)),
        ])
    } else {
        let play_label = if app.live_learn.player.is_playing() {
            " Stop ■ "
        } else {
            " Listen "
        };
        let mut spans = vec![
            Span::styled(
                " [1-5/Tab]",
                Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" Bank ", Style::default().fg(p.muted)),
            Span::styled(
                "[s]",
                Style::default().fg(p.yellow).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" Rank ", Style::default().fg(p.muted)),
            Span::styled(
                "[Space/r]",
                Style::default().fg(p.yellow).add_modifier(Modifier::BOLD),
            ),
            Span::styled(play_label, Style::default().fg(p.muted)),
            Span::styled(
                "[e]",
                Style::default().fg(p.magenta).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" Edit ", Style::default().fg(p.muted)),
            Span::styled(
                "[t/Enter]",
                Style::default().fg(p.green).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" Teacher ", Style::default().fg(p.muted)),
            Span::styled(
                "[A]",
                Style::default().fg(p.green).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" All≥90% ", Style::default().fg(p.muted)),
            Span::styled(
                "[f]",
                Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" Fast ", Style::default().fg(p.muted)),
            Span::styled(
                "[x]",
                Style::default().fg(p.red).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" Drop ", Style::default().fg(p.muted)),
            Span::styled(
                "[u]",
                Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" Undo ", Style::default().fg(p.muted)),
            Span::styled(
                "[Esc/d]",
                Style::default().fg(p.muted).add_modifier(Modifier::BOLD),
            ),
            Span::styled(" Close", Style::default().fg(p.muted)),
        ];
        let _ = &mut spans;
        Line::from(spans)
    };
    frame.render_widget(Paragraph::new(line).style(p.text()), area);
}

fn append_low_conf_tokens(
    out: &mut Vec<Span<'static>>,
    raw_text: &str,
    low_conf_words: &[String],
    normal_style: Style,
    low_style: Style,
) {
    let low_norm: Vec<String> = low_conf_words
        .iter()
        .flat_map(|w| normalise_words(w))
        .collect();
    for tok in raw_text.split_whitespace() {
        let is_low = normalise_words(tok).iter().any(|w| low_norm.contains(w));
        let style = if is_low { low_style } else { normal_style };
        out.push(Span::styled(sanitize_display(tok).into_owned(), style));
        out.push(Span::raw(" "));
    }
}

fn append_aligned_tokens(
    out: &mut Vec<Span<'static>>,
    raw_text: &str,
    states: &[WordMatchState],
    matched_style: Style,
    diff_style: Style,
) {
    let mut cursor = 0usize;
    for tok in raw_text.split_whitespace() {
        let norm_len = normalise_words(tok).len();
        let all_matched = if norm_len == 0 {
            true
        } else {
            let end = (cursor + norm_len).min(states.len());
            let slice = states.get(cursor..end).unwrap_or(&[]);
            cursor += norm_len;
            slice.len() == norm_len && slice.iter().all(|s| *s == WordMatchState::Matched)
        };
        let style = if all_matched {
            matched_style
        } else {
            diff_style
        };
        out.push(Span::styled(sanitize_display(tok).into_owned(), style));
        out.push(Span::raw(" "));
    }
}
