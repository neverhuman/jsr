//! Complete visible prompt labels and per-reading presentation checks.
use super::*;

pub(super) fn draw_top_prompt_card(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
) -> bool {
    let Some(train) = app.train.as_ref() else {
        return false;
    };
    let read = train.current_read_number();
    let reads = train.required_reads();
    let phase = match train.phase() {
        TrainingPhase::Arming => format!("ARMING · READ {read}/{reads}"),
        TrainingPhase::Read if read == 1 => format!("READ {read}/{reads} ALOUD"),
        TrainingPhase::Read => format!("READ AGAIN {read}/{reads} ALOUD"),
        TrainingPhase::Processing => format!("PROCESSING · READ {read}/{reads}"),
    };
    let title = match train.top_prompt() {
        Some(pr) => format!(" {phase} · {} ", pr.tier.label()),
        None if train.has_continuous_supply() => " PREPARING NEXT PROMPTS ".to_owned(),
        None => " PROMPT SUPPLY EXHAUSTED ".to_owned(),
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
            if train.has_continuous_supply() {
                "  Preparing fresh reading prompts; recording arms after they appear."
            } else {
                "  Generated supply exhausted. Import more text with `isosyll personal bank-import`."
            },
            Style::default().fg(p.green).add_modifier(Modifier::BOLD),
        ));
    }

    let partial = sanitize_display(train.live_partial()).into_owned();
    let match_pct = train.live_similarity() * 100.0;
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
            None => "Match >30% auto-accepts at the pause · u/Backspace undo/go back".to_owned(),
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
            format!("   Match: {match_pct:.1}%"),
            Style::default().fg(if match_pct > 30.0 { p.green } else { p.muted }),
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
    train
        .top_prompt()
        .is_some_and(|prompt| full_text_visible(frame, area, &prompt.display_text))
}

pub(super) fn draw_lookahead_strip(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
) -> bool {
    let Some(train) = app.train.as_ref() else {
        return false;
    };
    let items: Vec<_> = train.lookahead_prompts().take(2).collect();
    draw_lookahead_items(frame, area, p, &items)
}

pub(super) fn draw_lookahead_items(
    frame: &mut Frame<'_>,
    area: Rect,
    p: Palette,
    items: &[&ultra_personal::PromptItem],
) -> bool {
    let block = p.block(" UP NEXT (READ-AHEAD) ");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if items.is_empty() {
        frame.render_widget(
            Paragraph::new("  (No further prompts queued)").style(p.text()),
            inner,
        );
        return true;
    }
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints(vec![Constraint::Ratio(1, items.len() as u32); items.len()])
        .split(inner);
    let mut complete = true;
    for (idx, item) in items.iter().enumerate() {
        let line = Line::from(vec![
            Span::styled(format!("  {}. ", idx + 2), Style::default().fg(p.muted)),
            Span::styled(
                sanitize_display(&item.display_text).into_owned(),
                Style::default().fg(p.muted),
            ),
            Span::styled(
                if area.width >= 100 {
                    format!("  [{}]", item.tier.label())
                } else {
                    String::new()
                },
                Style::default().fg(p.border),
            ),
        ]);
        frame.render_widget(
            Paragraph::new(line)
                .wrap(Wrap { trim: false })
                .style(p.text()),
            rows[idx],
        );
        // Search only this prompt's assigned rows: a suffix in another label is
        // never proof that the independently selectable label was fully drawn.
        complete &= text_visible_in(frame, rows[idx], &item.display_text);
    }
    complete
}

fn full_text_visible(frame: &mut Frame<'_>, area: Rect, expected: &str) -> bool {
    text_visible_in(
        frame,
        Rect {
            x: area.x.saturating_add(1),
            y: area.y.saturating_add(1),
            width: area.width.saturating_sub(2),
            height: area.height.saturating_sub(2),
        },
        expected,
    )
}

fn text_visible_in(frame: &mut Frame<'_>, area: Rect, expected: &str) -> bool {
    let expected: String = sanitize_display(expected)
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    if expected.is_empty() {
        return false;
    }
    let buffer = frame.buffer_mut();
    let mut visible = String::new();
    for y in area.y..area.bottom() {
        for x in area.x..area.right() {
            visible.extend(
                buffer[(x, y)]
                    .symbol()
                    .chars()
                    .filter(|c| !c.is_whitespace()),
            );
        }
    }
    visible.contains(&expected)
}
