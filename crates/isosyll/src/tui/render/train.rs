//! `F7 Train` Rapid-Read Self-Training pane: stationary top prompt with live karaoke alignment,
//! 2 read-ahead prompts, speaking-rate telemetry (WPM/SPS/BPE), default-save Undo countdown bar,
//! recent rate-tagged saves, and `[d]` microphone-profile signature overlay.
#![forbid(unsafe_code)]

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Wrap};
use ratatui::Frame;

use ultra_personal::{ProfileMatchState, RateBucket, WordMatchState};

use super::Palette;
use crate::tui::app::App;
use crate::tui::sanitize::sanitize_display;
use crate::tui::tiers::VisualTier;

#[path = "train_scores.rs"]
mod scores;
#[path = "train_visuals.rs"]
mod visuals;
use visuals::{draw_instruments, draw_train_controls, draw_train_profile_overlay};

pub(super) fn draw_train_view(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    if app.train_scores.open {
        scores::draw_train_scores_view(frame, area, app, p);
        return;
    }
    let Some(train) = app.train.as_ref() else {
        let failure = app
            .toast
            .as_ref()
            .map(|(text, _)| text.as_str())
            .filter(|text| text.starts_with("Self-Train init failed:"));
        let block = p.block(if failure.is_some() {
            " F7 SELF-TRAIN · UNAVAILABLE "
        } else {
            " F7 SELF-TRAIN · NO SESSION "
        });
        let body = Paragraph::new(vec![
            Line::from(""),
            Line::styled(
                failure.map_or_else(
                    || "  No recording session is open.".to_owned(),
                    |text| format!("  {}", sanitize_display(text)),
                ),
                Style::default().fg(if failure.is_some() { p.yellow } else { p.cyan }),
            ),
            Line::styled(
                "  Check profile/device access, then press [F7] or [t] to retry.",
                Style::default().fg(p.muted),
            ),
            Line::styled(
                "  [Esc] returns to Cockpit. No training progress is available yet.",
                Style::default().fg(p.muted),
            ),
        ])
        .block(block)
        .wrap(Wrap { trim: false })
        .style(p.text());
        frame.render_widget(body, area);
        return;
    };

    // Preserve the compact reading surface; add measured instruments only when they fit.
    let rich =
        area.width >= 105 && area.height >= 26 && app.effective_tier() >= VisualTier::V2Studio;
    let instrument_height = if rich {
        area.height.saturating_sub(24).max(5)
    } else {
        0
    };
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Length(7),
            Constraint::Length(4),
            Constraint::Length(instrument_height),
            Constraint::Min(5),
            Constraint::Length(2),
        ])
        .split(area);

    draw_status_ribbon(frame, rows[0], app, p);
    draw_top_prompt_card(frame, rows[1], app, p);
    draw_lookahead_strip(frame, rows[2], app, p);
    if rich {
        draw_instruments(frame, rows[3], app, p);
    }
    draw_saves_row(frame, rows[4], app, p);
    draw_train_controls(frame, rows[5], train.hangover_ms(), p);

    if app.train_profile_overlay {
        draw_train_profile_overlay(frame, area, app, p);
    }
}

fn draw_status_ribbon(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let Some(train) = app.train.as_ref() else {
        return;
    };
    let mic_color = match train.match_state() {
        ProfileMatchState::Locked { .. } => p.green,
        ProfileMatchState::Uncalibrated => p.cyan,
        ProfileMatchState::SoftDrift { .. } => p.yellow,
        ProfileMatchState::Mismatch { .. } => p.red,
    };
    let rate_color = match train.target_rate() {
        RateBucket::Normal | RateBucket::All => p.cyan,
        RateBucket::Fast => p.yellow,
        RateBucket::Turbo => p.magenta,
    };

    let counts = train.counts_by_rate();
    let n_norm = counts.get(&RateBucket::Normal).copied().unwrap_or(0);
    let n_fast = counts.get(&RateBucket::Fast).copied().unwrap_or(0);
    let n_turbo = counts.get(&RateBucket::Turbo).copied().unwrap_or(0);
    let pph = train.prompts_per_hour(app.now_ms);
    let history = train.probe_wer_history();
    let spark = wer_sparkline(
        history
            .iter()
            .skip(history.len().saturating_sub(20))
            .copied(),
    );

    let left_label = if train.is_endless_prompts() {
        "∞".to_owned()
    } else {
        train.remaining_prompts().to_string()
    };
    let line = Line::from(vec![
        Span::styled(" MIC ", Style::default().fg(p.muted)),
        Span::styled(
            format!(
                "[{} · {}]",
                sanitize_display(&train.profile().device.device_name),
                train.match_state().badge()
            ),
            Style::default().fg(mic_color).add_modifier(Modifier::BOLD),
        ),
        Span::styled("  RATE ", Style::default().fg(p.muted)),
        Span::styled(
            format!("[{}]", train.target_rate().display_badge()),
            Style::default().fg(rate_color).add_modifier(Modifier::BOLD),
        ),
        Span::styled("  BANK ", Style::default().fg(p.muted)),
        Span::styled(
            format!("[{}]", train.prompt_category().display_badge()),
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(
                "  Saved: {} ({:.0}/hr)  N:{} F:{} T:{}  Left: {}",
                train.session_saved(),
                pph,
                n_norm,
                n_fast,
                n_turbo,
                left_label
            ),
            Style::default().fg(p.foreground),
        ),
    ]);

    let mut block = p.block(" F7 SELF-TRAIN · RAPID-READ ");
    if !spark.is_empty() {
        block = block.title_bottom(Line::styled(
            format!(" Observed probe error · accepted clips: {spark} "),
            Style::default().fg(p.lavender),
        ));
    }
    frame.render_widget(Paragraph::new(line).block(block).style(p.text()), area);
}

fn draw_top_prompt_card(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let Some(train) = app.train.as_ref() else {
        return;
    };
    let title = match train.top_prompt() {
        Some(pr) => format!(
            " READ TOP PROMPT ALOUD · {} · {} ",
            pr.tier.label(),
            train.prompt_category().display_badge()
        ),
        None => " READ TOP PROMPT ALOUD · QUEUE COMPLETE ".to_owned(),
    };
    let block = p.block(&title);

    let mut lines = Vec::new();
    if let Some(prompt) = train.top_prompt() {
        let mut prompt_spans = vec![Span::styled(
            "  ▶  ",
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
        )];
        let states = train.word_states();
        for (idx, raw_word) in prompt.display_text.split_whitespace().enumerate() {
            let st = states.get(idx).copied().unwrap_or(WordMatchState::Pending);
            let style = match st {
                WordMatchState::Matched => {
                    Style::default().fg(p.green).add_modifier(Modifier::BOLD)
                }
                WordMatchState::Mismatch => {
                    Style::default().fg(p.yellow).add_modifier(Modifier::BOLD)
                }
                WordMatchState::Pending => Style::default()
                    .fg(p.foreground)
                    .add_modifier(Modifier::BOLD),
            };
            prompt_spans.push(Span::styled(sanitize_display(raw_word).into_owned(), style));
            prompt_spans.push(Span::raw(" "));
        }
        lines.push(Line::from(prompt_spans));
    } else {
        lines.push(Line::styled(
            "  All queued prompts completed! Import more text with `isosyll personal bank-import`.",
            Style::default().fg(p.green).add_modifier(Modifier::BOLD),
        ));
    }

    let partial = sanitize_display(train.live_partial()).into_owned();
    let match_pct = (train.live_similarity() * 100.0).round();
    let rate_str = match train.last_rate() {
        Some(r) => format!(
            "Last: {:.0} WPM · {:.1} syl/s · {:.1} bpe/s [{}]{}",
            r.wpm,
            r.syllables_per_sec,
            r.bpe_tokens_per_sec,
            r.measured_bucket.as_str(),
            if r.ctc_feasible_25hz {
                ""
            } else {
                " · RNNT-only"
            }
        ),
        None => match train.rolling_wpm() {
            Some(avg) => format!("Avg: {avg:.0} WPM"),
            None => "Speak the top sentence — close match auto-advances".to_owned(),
        },
    };
    lines.push(Line::from(vec![
        Span::styled("  Live: ", Style::default().fg(p.muted)),
        Span::styled(
            if partial.is_empty() {
                "…".to_owned()
            } else {
                partial
            },
            Style::default().fg(p.cyan),
        ),
        Span::styled(
            format!("   Match: {match_pct:.0}%"),
            Style::default().fg(if match_pct >= 80.0 {
                p.green
            } else if match_pct >= 50.0 {
                p.yellow
            } else {
                p.muted
            }),
        ),
    ]));

    let mut telemetry_spans = vec![Span::styled(
        format!("  {rate_str}"),
        Style::default().fg(p.lavender),
    )];
    if let Some(notice) = train.last_notice() {
        telemetry_spans.push(Span::styled("   |   ", Style::default().fg(p.border)));
        telemetry_spans.push(Span::styled(
            sanitize_display(&notice.text).into_owned(),
            Style::default().fg(if notice.is_warn { p.yellow } else { p.green }),
        ));
    }
    lines.push(Line::from(telemetry_spans));

    let body = Paragraph::new(lines)
        .block(block)
        .wrap(Wrap { trim: false })
        .style(p.text());
    frame.render_widget(body, area);
}

fn draw_lookahead_strip(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let Some(train) = app.train.as_ref() else {
        return;
    };
    let block = p.block(" UP NEXT (READ-AHEAD) ");
    let mut lines = Vec::new();
    for (idx, item) in train.lookahead_prompts().take(2).enumerate() {
        lines.push(Line::from(vec![
            Span::styled(format!("  {}. ", idx + 2), Style::default().fg(p.muted)),
            Span::styled(
                sanitize_display(&item.display_text).into_owned(),
                Style::default().fg(p.muted),
            ),
            Span::styled(
                format!("  [{}]", item.tier.label()),
                Style::default().fg(p.border),
            ),
        ]));
    }
    if lines.is_empty() {
        lines.push(Line::styled(
            "  (No further prompts queued)",
            Style::default().fg(p.muted),
        ));
    }
    frame.render_widget(Paragraph::new(lines).block(block).style(p.text()), area);
}

fn draw_saves_row(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let Some(train) = app.train.as_ref() else {
        return;
    };
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
        .split(area);

    // Left: Pending Default-Save Undo Grace Window
    let mut pending_lines = Vec::new();
    for item in train.pending_saves().iter().rev().take(3) {
        let rem_s = item.remaining_ms(app.now_ms) as f64 / 1000.0;
        let frac = item.remaining_fraction(app.now_ms);
        let filled = (frac * 12.0).round().clamp(0.0, 12.0) as usize;
        let bar = format!("{}{}", "█".repeat(filled), "░".repeat(12 - filled));
        let tag = if item.high_value_error { "★" } else { "✓" };
        pending_lines.push(Line::from(vec![
            Span::styled(
                format!(" {tag} [{bar}] {rem_s:.1}s "),
                Style::default()
                    .fg(if item.high_value_error {
                        p.yellow
                    } else {
                        p.green
                    })
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("[u/Bksp UNDO] ", Style::default().fg(p.magenta)),
            Span::styled(
                truncate_chars(&sanitize_display(&item.prompt.display_text), 34),
                p.text(),
            ),
        ]));
        if item.high_value_error {
            pending_lines.push(Line::styled(
                format!(
                    "    heard: \"{}\"",
                    truncate_chars(&sanitize_display(&item.live_hyp), 48)
                ),
                Style::default().fg(p.muted),
            ));
        }
    }
    if pending_lines.is_empty() {
        pending_lines.push(Line::styled(
            "  Default = Auto-Save. Misread takes show a live countdown here for [u/Bksp] Undo.",
            Style::default().fg(p.muted),
        ));
    }
    frame.render_widget(
        Paragraph::new(pending_lines)
            .block(p.block(" PENDING AUTO-SAVE (DEFAULT = SAVE) "))
            .style(p.text()),
        cols[0],
    );

    // Right: Recent Durably Committed Takes
    let mut recent_lines = Vec::new();
    for item in train.recent_saved().iter().take(4) {
        let mark = if item.high_value_error { "★" } else { "✓" };
        recent_lines.push(Line::from(vec![
            Span::styled(
                format!(" {mark} {:3.0} WPM ", item.wpm),
                Style::default().fg(match item.measured_bucket {
                    RateBucket::Turbo => p.magenta,
                    RateBucket::Fast => p.yellow,
                    _ => p.green,
                }),
            ),
            Span::styled(
                format!("[{}] ", item.measured_bucket.as_str()),
                Style::default().fg(p.muted),
            ),
            Span::styled(
                truncate_chars(&sanitize_display(&item.prompt.display_text), 32),
                p.text(),
            ),
        ]));
    }
    if recent_lines.is_empty() {
        recent_lines.push(Line::styled(
            "  No utterances committed yet in this session.",
            Style::default().fg(p.muted),
        ));
    }
    frame.render_widget(
        Paragraph::new(recent_lines)
            .block(p.block(" RECENT SAVED (BY RATE) "))
            .style(p.text()),
        cols[1],
    );
}

fn wer_sparkline(wers: impl Iterator<Item = f64>) -> String {
    const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    wers.map(|w| {
        let idx = ((w.clamp(0.0, 0.5) / 0.5) * 7.0).round() as usize;
        BARS[idx.min(7)]
    })
    .collect()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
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

#[cfg(test)]
#[path = "train_tests.rs"]
mod tests;
