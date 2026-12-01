//! Renderer for `F7 Train` `[s]` Issue-Ranked Recordings & Teacher Scores Review.
//! Records exact clickable hitboxes for every visible row and action button into
//! `app.train_scores.hitboxes`. Row selection never starts audio.
#![forbid(unsafe_code)]

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Wrap};
use ratatui::Frame;
use ultra_personal::{RecordingReviewRow, SanityVerdict};

use super::Palette;
use crate::tui::app::App;
use crate::tui::sanitize::sanitize_display;
use crate::tui::train_scores::ScoreHitboxes;

pub(super) fn draw_train_scores_view(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(6),
            Constraint::Min(4),
            Constraint::Length(7),
            Constraint::Length(3),
        ])
        .split(area);

    let mut hb = ScoreHitboxes::default();

    draw_header(frame, chunks[0], app, p);
    draw_list(frame, chunks[1], app, p, &mut hb);
    draw_detail(frame, chunks[2], app, p);
    draw_action_bar(frame, chunks[3], app, p, &mut hb);

    *app.train_scores.hitboxes.borrow_mut() = hb;
}

fn draw_header(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let scores = &app.train_scores;
    let (issues, unscored, pass) = scores.counts_summary();
    let worker_badge = match &scores.worker_status {
        Some(st) if st.state == "scoring" => format!(
            "Queue: scoring {} ({} left)",
            st.active_utt_id.as_deref().unwrap_or("…"),
            st.queued_count
        ),
        Some(st) if st.queued_count > 0 => format!("Queue: {} waiting", st.queued_count),
        Some(st) => format!("Queue: idle · {} scored", st.completed_count),
        None if unscored > 0 => format!(
            "Queue: {} unscored (run `ultra-teacher queue --watch`)",
            unscored
        ),
        None => "Queue: ready".to_owned(),
    };
    let line = Line::from(vec![
        Span::styled(
            format!(" Filter: [{}]  ", scores.filter.label()),
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("Issues: {issues}  "),
            Style::default()
                .fg(if issues > 0 { p.red } else { p.green })
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("Unscored(Q): {unscored}  "),
            Style::default().fg(p.yellow),
        ),
        Span::styled(format!("Pass: {pass}  "), Style::default().fg(p.green)),
        Span::styled("│ ", Style::default().fg(p.muted)),
        Span::styled(worker_badge, Style::default().fg(p.foreground)),
    ]);
    let output = scores.player.device.as_ref().map_or_else(
        || "Output: waiting for parked input / explicit output selection".to_owned(),
        |device| {
            format!(
                "Output: {} · {}",
                sanitize_display(&device.label),
                sanitize_display(&device.id)
            )
        },
    );
    let lines = vec![line,
        Line::styled(sanitize_display(&scores.phase), Style::default().fg(p.yellow)),
        Line::styled(output, Style::default().fg(p.cyan)),
        Line::styled(scores.error.as_deref().map(sanitize_display).unwrap_or_else(||
            "Training clips only · intended-prompt agreement; references are not verified verbatim.".into()),
            Style::default().fg(if scores.error.is_some() {p.red} else {p.muted})),
    ];
    frame.render_widget(
        Paragraph::new(lines)
            .block(p.block(" F7 SELF-TRAIN · [s] RECORDINGS & TEACHER SCORES (ISSUES FIRST) "))
            .style(p.text()),
        area,
    );
}

fn draw_list(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette, hb: &mut ScoreHitboxes) {
    let scores = &app.train_scores;
    let block = p.block(" RECORDINGS · click to select · Enter/Space play · ↑/↓ or wheel ");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height < 2 || inner.width < 20 {
        return;
    }

    // Column header row
    let hdr = Line::from(vec![Span::styled(
        format!(
            " {:<15} {:>6} {:>5} {:>5} {:<6} {}",
            "AGREEMENT", "P-WER", "PROB", "MINW", "RATE", "PROMPT → TEACHER HYP"
        ),
        Style::default().fg(p.muted).add_modifier(Modifier::BOLD),
    )]);
    frame.render_widget(Paragraph::new(hdr), Rect { height: 1, ..inner });

    let list_h = inner.height.saturating_sub(1) as usize;
    if scores.rows.is_empty() {
        frame.render_widget(
            Paragraph::new("  No recordings match the active filter yet.")
                .style(Style::default().fg(p.muted)),
            Rect {
                y: inner.y + 1,
                height: 1,
                ..inner
            },
        );
        return;
    }

    let scroll = if scores.selected < scores.scroll {
        scores.selected
    } else if scores.selected >= scores.scroll + list_h {
        scores.selected + 1 - list_h
    } else {
        scores.scroll
    };

    for (vis_idx, row_idx) in (scroll..scores.rows.len().min(scroll + list_h)).enumerate() {
        let rec = &scores.rows[row_idx];
        let y = inner.y + 1 + vis_idx as u16;
        let row_rect = Rect {
            x: inner.x,
            y,
            width: inner.width,
            height: 1,
        };
        hb.rows.push((row_idx, row_rect));

        let selected = row_idx == scores.selected;
        let playing = scores.player.playing_utt_id() == Some(rec.utt_id.as_str());
        let line = format_list_row(rec, selected, playing, inner.width as usize, p);
        frame.render_widget(Paragraph::new(line), row_rect);
    }
}

fn format_list_row(
    rec: &RecordingReviewRow,
    selected: bool,
    playing: bool,
    width: usize,
    p: Palette,
) -> Line<'static> {
    let badge_col = verdict_color(rec.verdict, p);
    let wer_str = rec
        .max_wer_vs_prompt
        .map_or_else(|| "  —  ".to_owned(), |w| format!("{:5.1}%", w * 100.0));
    let conf_str = rec
        .mean_prob
        .map_or_else(|| "  — ".to_owned(), |c| format!("{:4.0}%", c * 100.0));
    let min_str = rec
        .worst_min_prob
        .map_or_else(|| "  — ".to_owned(), |c| format!("{:4.0}%", c * 100.0));
    let marker = if playing {
        "▶"
    } else if selected {
        "›"
    } else {
        " "
    };
    let text_budget = width.saturating_sub(46).max(12);
    let prompt_clean = sanitize_display(&rec.display_text);
    let hyp_snippet = rec
        .checks
        .first()
        .map(|c| format!(" → {}", sanitize_display(&c.teacher_hyp)))
        .unwrap_or_else(|| " · waiting in teacher queue".to_owned());
    let combined = truncate_chars(&format!("{prompt_clean}{hyp_snippet}"), text_budget);

    let bg = if selected {
        Style::default().bg(Color::DarkGray).fg(Color::White)
    } else {
        Style::default()
    };

    Line::from(vec![
        Span::styled(marker, bg.fg(if playing { p.green } else { p.cyan })),
        Span::styled(
            format!("{:<15}", rec.verdict.short_badge()),
            bg.fg(badge_col).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" {wer_str} {conf_str} {min_str} "),
            bg.fg(p.foreground),
        ),
        Span::styled(format!("{:<6} ", rec.rate_bucket.as_str()), bg.fg(p.muted)),
        Span::styled(combined, bg.fg(p.foreground)),
    ])
}

fn draw_detail(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let block = p.block(" SELECTED · TEACHER AGREEMENT / TOKEN PROBABILITY ");
    let Some(rec) = app.train_scores.selected_row() else {
        frame.render_widget(
            Paragraph::new("  Select a recording to inspect prompt vs teacher transcripts.")
                .block(block)
                .style(Style::default().fg(p.muted)),
            area,
        );
        return;
    };

    let mut lines = vec![
        Line::from(vec![
            Span::styled("  Clip:    ", Style::default().fg(p.muted)),
            Span::styled(
                format!(
                    "{}  ({:.0} WPM · {:.1}s · {})",
                    rec.utt_id,
                    rec.wpm,
                    rec.total_sec,
                    rec.rate_bucket.as_str()
                ),
                Style::default().fg(p.cyan),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Prompt:  ", Style::default().fg(p.muted)),
            Span::styled(
                sanitize_display(&rec.display_text),
                Style::default()
                    .fg(p.foreground)
                    .add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(vec![
            Span::styled("  Isosyll: ", Style::default().fg(p.muted)),
            Span::styled(
                sanitize_display(&rec.isosyll_hyp),
                Style::default().fg(p.cyan),
            ),
        ]),
    ];

    if rec.checks.is_empty() {
        lines.push(Line::styled(
            "  Teacher: ◌ UNSCORED — queued for single-input teacher worker (`ultra-teacher queue --watch`).",
            Style::default().fg(p.yellow),
        ));
    } else {
        for c in rec.checks.iter().take(3) {
            let weak_words: Vec<String> = c
                .word_scores
                .iter()
                .filter(|w| w.prob < 0.75)
                .take(4)
                .map(|w| format!("{}({:.0}%)", sanitize_display(&w.word), w.prob * 100.0))
                .collect();
            let weak_suffix = if weak_words.is_empty() {
                String::new()
            } else {
                format!("  low-conf: {}", weak_words.join(" "))
            };
            lines.push(Line::from(vec![
                Span::styled(
                    format!("  {}: ", c.model_id),
                    Style::default()
                        .fg(verdict_color(c.verdict, p))
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!(
                        "{}  [prompt WER {:.1}% · token {:.0}% · min {:.0}%]{weak_suffix}",
                        sanitize_display(&c.teacher_hyp),
                        c.wer_vs_prompt * 100.0,
                        c.mean_token_prob * 100.0,
                        c.min_token_prob * 100.0
                    ),
                    Style::default().fg(p.foreground),
                ),
            ]));
        }
    }

    frame.render_widget(
        Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false })
            .style(p.text()),
        area,
    );
}

fn draw_action_bar(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
    hb: &mut ScoreHitboxes,
) {
    let playing = app.train_scores.player.is_playing();
    let preview_lbl = if playing {
        " [Space] Stop "
    } else {
        " [Space] Play "
    };
    let rerecord_lbl = " [r] Re-read ";
    let withdraw_lbl = " [x] Withdraw ";
    let filter_lbl = " [f] Filter ";
    let close_lbl = " [Esc/s] Back ";

    let mut x = area.x + 1;
    let y = area.y;
    let mut place = |lbl: &str| -> Rect {
        let w = lbl.chars().count() as u16;
        let r = Rect {
            x,
            y,
            width: w,
            height: 1,
        };
        x = x.saturating_add(w + 1);
        r
    };
    hb.btn_preview = place(preview_lbl);
    hb.btn_rerecord = place(rerecord_lbl);
    hb.btn_withdraw = place(withdraw_lbl);
    hb.btn_filter = place(filter_lbl);
    hb.btn_close = place(close_lbl);

    let line = Line::from(vec![
        Span::raw(" "),
        Span::styled(
            preview_lbl,
            Style::default()
                .fg(Color::Black)
                .bg(if playing { p.yellow } else { p.green })
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(
            rerecord_lbl,
            Style::default()
                .fg(Color::Black)
                .bg(p.cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(
            withdraw_lbl,
            Style::default()
                .fg(Color::Black)
                .bg(p.red)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(filter_lbl, Style::default().fg(p.yellow)),
        Span::raw(" "),
        Span::styled(close_lbl, Style::default().fg(p.muted)),
    ]);
    frame.render_widget(
        Paragraph::new(vec![
            line,
            Line::styled(
                " c Record · p Dictation · o Output · leaving this view keeps input parked",
                Style::default().fg(p.yellow),
            ),
        ])
        .style(p.text()),
        area,
    );
}

fn verdict_color(v: SanityVerdict, p: Palette) -> Color {
    match v {
        SanityVerdict::ConsensusMisread | SanityVerdict::LikelyMisreadOrCorrupt => p.red,
        SanityVerdict::NeedsListen | SanityVerdict::Unscored | SanityVerdict::VerifyMinor => {
            p.yellow
        }
        SanityVerdict::GoldHighValue => p.magenta,
        SanityVerdict::Pass => p.green,
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_owned()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
#[path = "train_scores_tests.rs"]
mod tests;
