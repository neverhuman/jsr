//! `F7 Train` Rapid-Read Self-Training pane: stationary top prompt with live karaoke alignment,
//! 2 read-ahead prompts, speaking-rate telemetry (WPM/SPS/BPE), default-save Undo countdown bar,
//! recent rate-tagged saves, and `[d]` microphone-profile signature overlay.
#![forbid(unsafe_code)]

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph, Wrap};
use ratatui::Frame;

use ultra_personal::{ProfileMatchState, RateBucket, TrainingPhase, WordMatchState};

use super::Palette;
use crate::tui::app::App;
use crate::tui::sanitize::sanitize_display;

#[path = "train_controls.rs"]
mod controls;
use controls::{draw_train_controls, draw_train_profile_overlay};
#[path = "train_prompts.rs"]
mod prompts;
#[path = "train_scores.rs"]
mod scores;
#[path = "train_visuals.rs"]
mod visuals;
use prompts::{draw_lookahead_strip, draw_top_prompt_card};

pub(super) fn draw_train_view(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) -> bool {
    if app.train_scores.open {
        scores::draw_train_scores_view(frame, area, app, p);
        return false;
    }
    if let Some(error) = &app.train_error {
        frame.render_widget(
            Paragraph::new(vec![
                Line::styled(" Training paused · ordinary dictation continues", Style::default().fg(p.red).add_modifier(Modifier::BOLD)),
                Line::from(""),
                Line::from(format!(" {}", sanitize_display(error))),
                Line::from(""),
                Line::from(format!(" {} unsaved take(s) retained in memory. Existing recordings remain retained.", app.training_pending_count())),
                Line::from(" No automatic retry or data repair was attempted."),
                Line::from(" F1 / Esc: continue dictation · q: drain dictation and report the save failure."),
                Line::from(" Verify the profile data and resolve the reported error before restarting Train."),
            ]).block(p.block(" TRAINING PAUSED · DATA NOT SAVED ")).wrap(Wrap { trim: false }).style(p.text()),
            area,
        );
        return false;
    }
    let Some(train) = app.train.as_ref() else {
        let block = p.block(if app.train_requested {
            " F7 SELF-TRAIN · ARMING "
        } else {
            " F7 SELF-TRAIN · PREVIEW "
        });
        let body = Paragraph::new(vec![
            Line::from(""),
            Line::styled(
                if app.train_requested {
                    "  Waiting for a ready microphone with stable hardware identity…"
                } else {
                    "  Preview only · press F7 or t to arm personal recording."
                },
                Style::default().fg(p.cyan),
            ),
            Line::styled(
                "  Press [F7] or [t] to toggle Self-Train; [Esc] returns to Cockpit.",
                Style::default().fg(p.muted),
            ),
        ])
        .block(block)
        .style(p.text());
        frame.render_widget(body, area);
        return false;
    };

    let rich = area.height >= 33 && area.width >= 100 && app.effective_tier().wants_mel();
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3), // Profile + Rate + Pace Ribbon
            Constraint::Length(if area.height < 23 { 6 } else { 7 }), // Full top prompt
            Constraint::Length(if area.width < 160 { 6 } else { 4 }), // Full read-ahead text
            Constraint::Length(if rich { 7 } else { 0 }),
            if area.height < 23 {
                Constraint::Length(1) // Compact Undo countdown; preserve complete labels.
            } else {
                Constraint::Min(5) // Pending Default-Save Undo Strip + Recent Saved
            },
            Constraint::Length(2), // Modal Key Hints
        ])
        .split(area);

    draw_status_ribbon(frame, rows[0], app, p);
    let top_drawn = draw_top_prompt_card(frame, rows[1], app, p);
    let next_drawn = draw_lookahead_strip(frame, rows[2], app, p);
    if rich {
        visuals::draw_instruments(frame, rows[3], app, p);
    }
    draw_saves_row(frame, rows[4], app, p);
    draw_train_controls(frame, rows[5], train.hangover_ms(), p);

    if app.train_profile_overlay {
        draw_train_profile_overlay(frame, area, app, p);
    }
    top_drawn && next_drawn && !app.train_profile_overlay
}

fn draw_status_ribbon(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let Some(train) = app.train.as_ref() else {
        return;
    };
    if area.width < 115 {
        let supply = if train.prompt_category().allows_endless_generation() {
            "∞".to_owned()
        } else {
            train.remaining_prompts().to_string()
        };
        let line = format!(
            " On disk: {} · Session: {} · BANK [{}] · Left: {}",
            train.retained_recordings(),
            train.session_saved(),
            train.prompt_category().display_badge(),
            supply
        );
        let title = if train.has_continuous_supply() {
            " F7 SELF-TRAIN · AUTO-REFILL · Read twice "
        } else {
            " F7 SELF-TRAIN · PERSONAL BANK · Read twice "
        };
        frame.render_widget(
            Paragraph::new(line).block(p.block(title)).style(p.text()),
            area,
        );
        return;
    }
    let mic_color = match train.match_state() {
        ProfileMatchState::Locked { .. } => p.green,
        ProfileMatchState::Uncalibrated => p.cyan,
        ProfileMatchState::SoftDrift { .. } | ProfileMatchState::AcousticAdvisory { .. } => {
            p.yellow
        }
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
    let spark = wer_sparkline(train.probe_wer_history().iter().copied());

    let line = Line::from(vec![
        Span::styled(
            format!(
                " On disk: {} · Session: {} ",
                train.retained_recordings(),
                train.session_saved()
            ),
            Style::default().fg(p.green).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            if train.has_continuous_supply() {
                " AUTO-REFILL "
            } else {
                " READY POOL "
            },
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
        ),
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
        Span::styled(
            format!(
                "  Pace: {:.0}/hr  N:{} F:{} T:{}  Left: {}",
                pph,
                n_norm,
                n_fast,
                n_turbo,
                if train.prompt_category().allows_endless_generation() {
                    "∞".to_owned()
                } else {
                    train.remaining_prompts().to_string()
                }
            ),
            Style::default().fg(p.foreground),
        ),
        Span::styled(
            if spark.is_empty() {
                String::new()
            } else {
                format!("  {spark}")
            },
            Style::default().fg(p.lavender),
        ),
    ]);

    let title = format!(
        " F7 SELF-TRAIN · >30% auto-accept · BANK [{}] · Left: {} ",
        train.prompt_category().display_badge(),
        if train.prompt_category().allows_endless_generation() {
            "∞".to_owned()
        } else {
            train.remaining_prompts().to_string()
        }
    );
    let mut block = p.block(&title);
    if !spark.is_empty() {
        block = block.title_bottom(" Observed probe error · accepted clips ");
    }
    frame.render_widget(Paragraph::new(line).block(block).style(p.text()), area);
}

fn draw_saves_row(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let Some(train) = app.train.as_ref() else {
        return;
    };
    if area.height <= 2 {
        let next = train
            .pending_saves()
            .iter()
            .map(|take| take.commit_deadline_ms.saturating_sub(app.now_ms))
            .min();
        let message = next.map_or_else(
            || " No pending takes · saved Undo withdraws from future datasets".to_owned(),
            |left| {
                format!(
                    " {} pending · saving in {:.1}s · u/Backspace undo/go back",
                    train.pending_saves().len(),
                    left as f64 / 1000.0
                )
            },
        );
        frame.render_widget(
            Paragraph::new(message).style(Style::default().fg(p.yellow)),
            area,
        );
        return;
    }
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
