//! `F7 Train` Rapid-Read Self-Training pane: stationary top prompt with live karaoke alignment,
//! 2 read-ahead prompts, speaking-rate telemetry (WPM/SPS/BPE), default-save Undo countdown bar,
//! recent rate-tagged saves, and `[d]` microphone-profile signature overlay.
#![forbid(unsafe_code)]

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph, Wrap};
use ratatui::Frame;

use ultra_personal::{ProfileMatchState, RateBucket, WordMatchState};

use super::Palette;
use crate::tui::app::App;
use crate::tui::sanitize::sanitize_display;

pub(super) fn draw_train_view(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let Some(train) = app.train.as_ref() else {
        let block = p.block(" F7 SELF-TRAIN · INITIALIZING ");
        let body = Paragraph::new(vec![
            Line::from(""),
            Line::styled(
                "  Opening microphone profile and rapid-read prompt bank…",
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
        return;
    };

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3), // Profile + Rate + Pace Ribbon
            Constraint::Length(7), // Stationary Top Prompt + Live Karaoke + Rate Telemetry
            Constraint::Length(4), // Up Next (2 read-ahead prompts)
            Constraint::Min(5),    // Pending Default-Save Undo Strip + Recent Saved
            Constraint::Length(2), // Modal Key Hints
        ])
        .split(area);

    draw_status_ribbon(frame, rows[0], app, p);
    draw_top_prompt_card(frame, rows[1], app, p);
    draw_lookahead_strip(frame, rows[2], app, p);
    draw_saves_row(frame, rows[3], app, p);
    draw_train_controls(frame, rows[4], train.hangover_ms(), p);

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
    let spark = wer_sparkline(train.probe_wer_history().iter().copied());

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
        Span::styled(
            format!(
                "  Saved: {} ({:.0}/hr)  N:{} F:{} T:{}  Left: {}",
                train.session_saved(),
                pph,
                n_norm,
                n_fast,
                n_turbo,
                train.remaining_prompts()
            ),
            Style::default().fg(p.foreground),
        ),
        Span::styled(
            if spark.is_empty() {
                String::new()
            } else {
                format!("  Probe WER: {spark}")
            },
            Style::default().fg(p.lavender),
        ),
    ]);

    let block = p.block(" F7 SELF-TRAIN · RAPID-READ ");
    frame.render_widget(Paragraph::new(line).block(block).style(p.text()), area);
}

fn draw_top_prompt_card(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let Some(train) = app.train.as_ref() else {
        return;
    };
    let title = match train.top_prompt() {
        Some(pr) => format!(" READ TOP PROMPT ALOUD · {} ", pr.tier.label()),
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

fn draw_train_controls(frame: &mut Frame<'_>, area: Rect, hangover_ms: u32, p: Palette) {
    let line = Line::from(vec![
        Span::styled(
            " [u/Bksp]",
            Style::default().fg(p.magenta).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" Undo  ", Style::default().fg(p.muted)),
        Span::styled(
            "[k/Enter]",
            Style::default().fg(p.green).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" Keep  ", Style::default().fg(p.muted)),
        Span::styled(
            "[r]",
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" Redo  ", Style::default().fg(p.muted)),
        Span::styled(
            "[j/→]",
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" Skip  ", Style::default().fg(p.muted)),
        Span::styled(
            "[f]",
            Style::default().fg(p.yellow).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" Rate Bucket  ", Style::default().fg(p.muted)),
        Span::styled(
            "[+/-]",
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" Hangover {hangover_ms}ms  "),
            Style::default().fg(p.muted),
        ),
        Span::styled(
            "[d]",
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" Mic Profile", Style::default().fg(p.muted)),
    ]);
    frame.render_widget(Paragraph::new(line).style(p.text()), area);
}

fn draw_train_profile_overlay(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let Some(train) = app.train.as_ref() else {
        return;
    };
    let w = area.width.min(72);
    let h = area.height.min(14);
    let rect = Rect {
        x: area.x + area.width.saturating_sub(w) / 2,
        y: area.y + area.height.saturating_sub(h) / 2,
        width: w,
        height: h,
    };
    frame.render_widget(Clear, rect);
    let prof = train.profile();
    let mut lines = vec![
        Line::from(format!("  Profile ID:  {}", prof.profile_id)),
        Line::from(format!("  Speaker:     {}", prof.speaker_id)),
        Line::from(format!(
            "  Microphone:  {} ({} Hz, {}ch, {})",
            prof.device.device_name,
            prof.device.sample_rate_hz,
            prof.device.channels,
            prof.device.sample_format
        )),
        Line::from(format!(
            "  Device ID:   {}",
            prof.device.device_id.as_deref().unwrap_or("(default)")
        )),
        Line::from(format!("  Chain Rev:   {}", prof.chain_revision_id)),
        Line::from(format!("  Lock Status: {}", train.match_state().badge())),
    ];
    if let Some(sig) = &prof.acoustic {
        let snr = sig
            .snr_db
            .map_or_else(|| "n/a (NC gated)".to_owned(), |v| format!("{v:.1} dB"));
        lines.push(Line::from(format!(
            "  Acoustics:   BW {:.1} kHz · Floor {:.1} dBFS · Gate {:.0}% · SNR {snr}",
            sig.bw_rolloff_hz / 1000.0,
            sig.noise_floor_dbfs,
            sig.gate_frac * 100.0
        )));
    } else {
        lines.push(Line::styled(
            "  Acoustics:   Calibrating over first 5 takes…",
            Style::default().fg(p.cyan),
        ));
    }
    lines.push(Line::styled(
        "  Press [d] or [Esc] to close.",
        Style::default().fg(p.muted),
    ));
    frame.render_widget(
        Paragraph::new(lines)
            .block(p.block(" MICROPHONE PROFILE & ACOUSTIC LOCK "))
            .style(p.text()),
        rect,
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
mod tests {
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;
    use ultra_personal::RateBucket;

    use crate::tui::app::App;
    use crate::tui::render::Renderer;
    use crate::tui::scheduler::PowerMode;
    use crate::tui::tiers::ViewMode;

    #[test]
    fn train_pane_renders_prompt_rate_and_undo_strip_cleanly() {
        let tmp = tempfile::tempdir().unwrap();
        let mut app = App::new(
            "Shure MV7".into(),
            "48000 Hz · 1ch · i16".into(),
            "v4.2.0".into(),
            "test".into(),
            PowerMode::Auto,
            false,
        );
        app.train_cfg.personal_dir = Some(tmp.path().to_path_buf());
        app.train_cfg.rate = RateBucket::Turbo;
        app.ensure_train_session(1_000);
        app.set_view(ViewMode::Train);

        // Simulate a fast speech capture entering the default-save Undo countdown!
        let top_text = app
            .train
            .as_ref()
            .unwrap()
            .top_prompt()
            .unwrap()
            .spoken_text
            .clone();
        let pcm: Vec<i16> = (0..28_800)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                ((2.0 * std::f32::consts::PI * 260.0 * t).sin() * 8_000.0) as i16
            })
            .collect();
        app.train
            .as_mut()
            .unwrap()
            .on_segment_complete(&top_text, pcm, 2_000)
            .unwrap();
        app.now_ms = 3_200;

        let backend = TestBackend::new(120, 32);
        let mut term = Terminal::new(backend).unwrap();
        let mut renderer = Renderer::default();
        term.draw(|f| renderer.draw(f, &app)).unwrap();

        let buf = term.backend().buffer();
        let text: String = buf.content().iter().map(|c| c.symbol()).collect();
        assert!(text.contains("F7 SELF-TRAIN"), "missing train header");
        assert!(text.contains("TURBO"), "missing rate bucket badge");
        assert!(text.contains("UNDO"), "missing pending auto-save undo bar");
    }
}
