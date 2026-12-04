//! Voice Pilot live telemetry HUD ribbon, Live-Echo Command Deck & Spotlight Teleprompter.
#![forbid(unsafe_code)]

use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph, Wrap};
use ratatui::Frame;

use super::Palette;
use crate::tui::app::{App, TuiPhase};
use crate::tui::heatmap::{build_confidence_spans, split_sentences_newest_first};
use crate::tui::sanitize::sanitize_display;
use crate::tui::voice::VoiceMode;

/// Compact 1-line live Voice Pilot HUD shown above the footer whenever Voice Pilot is enabled.
pub(super) fn draw_voice_hud(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    if area.height == 0 || area.width < 20 {
        return;
    }
    let mut spans = Vec::new();
    let wake_only = app.voice.effective_wake_only();
    let pulsing = app
        .voice
        .last_event()
        .is_some_and(|e| app.now_ms.saturating_sub(e.at_ms) < 900);

    if app.voice.held_in_train {
        spans.push(Span::styled(
            " ◎ VOICE WAKE · TRAIN ",
            Style::default()
                .fg(p.yellow)
                .add_modifier(Modifier::BOLD | Modifier::REVERSED),
        ));
    } else if wake_only {
        spans.push(Span::styled(
            " ◎ VOICE WAKE ",
            Style::default()
                .fg(if pulsing { p.green } else { p.yellow })
                .add_modifier(Modifier::BOLD | Modifier::REVERSED),
        ));
    } else {
        spans.push(Span::styled(
            " ◉ VOICE PILOT ",
            Style::default()
                .fg(if pulsing { p.green } else { p.cyan })
                .add_modifier(Modifier::BOLD | Modifier::REVERSED),
        ));
    }

    if let Some(badge) = app.voice_choreo.badge() {
        spans.push(Span::styled(
            format!(" [✦ {badge}]"),
            Style::default().fg(p.magenta).add_modifier(Modifier::BOLD),
        ));
    }

    if let Some(ev) = app.voice.last_event() {
        spans.push(Span::styled("  ▸ ", Style::default().fg(p.yellow)));
        spans.push(Span::styled(
            format!("\"{}\"", sanitize_display(&ev.spoken).to_ascii_uppercase()),
            Style::default()
                .fg(if pulsing { p.green } else { p.foreground })
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(
            format!(" → {} ({} ms)", ev.label, ev.latency_ms),
            Style::default().fg(p.cyan),
        ));
        if area.width >= 108 && app.voice.recent.len() > 1 {
            let trail: Vec<String> = app
                .voice
                .recent
                .iter()
                .take(4)
                .rev()
                .map(|e| sanitize_display(&e.spoken).into_owned())
                .collect();
            spans.push(Span::styled(
                format!("   │  {}", trail.join(" › ")),
                Style::default().fg(p.muted),
            ));
        }
    } else if app.voice.held_in_train {
        spans.push(Span::styled(
            "  Prompts safe · Say \"isosyll skip/undo/keep/cockpit\" · [V] cycle mode",
            Style::default().fg(p.muted),
        ));
    } else if wake_only {
        spans.push(Span::styled(
            "  Dictate freely · Say \"isosyll pilot\" to drive or \"isosyll <cmd>\" · [V] off",
            Style::default().fg(p.muted),
        ));
    } else {
        spans.push(Span::styled(
            "  Say: overdrive · xray · slow mo · lens · matrix · spotlight · tour · undo · commands",
            Style::default().fg(p.muted),
        ));
    }

    frame.render_widget(Paragraph::new(Line::from(spans)).style(p.text()), area);
}

/// Centered Live-Echo Voice Command Deck toggled by `/`, `F8`, or saying `"commands"`.
pub(super) fn draw_voice_cheatsheet(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let w = area.width.min(86);
    let h = area.height.min(24);
    if w < 38 || h < 12 {
        return;
    }
    let rect = Rect {
        x: area.x + area.width.saturating_sub(w) / 2,
        y: area.y + area.height.saturating_sub(h) / 2,
        width: w,
        height: h,
    };
    frame.render_widget(Clear, rect);

    let active_cat = app
        .voice
        .last_event()
        .filter(|e| app.now_ms.saturating_sub(e.at_ms) < 2_500)
        .map(|e| e.action.category());

    let row = |cat: &'static str, body: &'static str| -> Line<'static> {
        let hit = active_cat == Some(cat);
        let prefix = if hit { "▸ " } else { "  " };
        let label_style = if hit {
            Style::default().fg(p.green).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD)
        };
        Line::from(vec![
            Span::styled(format!("{prefix}{cat:<11}"), label_style),
            Span::styled(
                body,
                if hit {
                    Style::default()
                        .fg(p.foreground)
                        .add_modifier(Modifier::BOLD)
                } else {
                    p.text()
                },
            ),
        ])
    };

    let mode_line = {
        let (mode_label, mode_color) = match app.voice.mode {
            VoiceMode::Off => ("OFF (press V to arm)", p.muted),
            VoiceMode::Pilot if app.voice.held_in_train => {
                ("WAKE (auto-safe in F7 Train)", p.yellow)
            }
            VoiceMode::Pilot => ("PILOT (single-word instant ~160 ms)", p.green),
            VoiceMode::Wake => ("WAKE (dictate freely; prefix \"isosyll ...\")", p.yellow),
        };
        let mut spans = vec![
            Span::styled("  MODE       ", Style::default().fg(p.muted)),
            Span::styled(
                mode_label,
                Style::default().fg(mode_color).add_modifier(Modifier::BOLD),
            ),
        ];
        if let Some(ev) = app.voice.last_event() {
            spans.push(Span::styled("   │  LAST: ", Style::default().fg(p.muted)));
            spans.push(Span::styled(
                format!("\"{}\" → {}", sanitize_display(&ev.spoken), ev.label),
                Style::default().fg(p.green).add_modifier(Modifier::BOLD),
            ));
        }
        Line::from(spans)
    };

    let hi = Style::default().fg(p.green).add_modifier(Modifier::BOLD);
    let dim = Style::default().fg(p.muted);

    let lines = vec![
        mode_line,
        Line::from(""),
        row("VIEWS", "cockpit · xray · lens/attention · beam · resources · night · train · next · undo"),
        row("TIERS", "stealth (V0) · crisp (V1) · studio (V2) · cinema (V5) · boost · minimal · governor"),
        row("THEMES", "obsidian · ember · phosphor · paper · high contrast · next theme"),
        row("COLORMAPS", "inferno · viridis · plasma · ocean · ice fire · heatmap · sweep · scroll · braille · blocks"),
        row("NEURAL", "slow mo · update · novelty · energy · layer 1..16 · deeper · head 1..6 · next head · zoom · grid"),
        row("SCENES", "overdrive · matrix · cyber · volcano · arctic · daylight · focus · spotlight · tour · next act · cycle"),
        row("STAGECRAFT", "freeze · resume · scroll up/down · top · bookmark · snapshot · copy · clear · dictate · reload macros · close"),
        Line::from(vec![
            Span::styled("  CUSTOM     ", Style::default().fg(p.cyan).add_modifier(Modifier::BOLD)),
            Span::styled(
                if app.voice.macros.is_empty() {
                    "press [W] to generate voice_macros.toml starter · [R] hot-reload custom paths".to_owned()
                } else {
                    format!(
                        "{}  ([R] reload)",
                        app.voice.macros.trigger_names().into_iter().take(6).collect::<Vec<_>>().join(" · ")
                    )
                },
                p.text(),
            ),
        ]),
        Line::from(""),
        Line::from(vec![
            Span::styled("  DEMO PATH  ", hi),
            Span::styled(
                "\"overdrive · xray · slow mo · matrix · lens · head two · spotlight · tour\"",
                Style::default().fg(p.yellow),
            ),
        ]),
        Line::from(vec![
            Span::styled("  HANDS-FREE ", hi),
            Span::styled(
                "Say \"dictate\" for free speech → \"isosyll pilot\" to resume single-word driving",
                Style::default().fg(p.cyan),
            ),
        ]),
        Line::from(""),
        Line::styled(
            "  Say \"close\" or press [Esc] / [/] / [F8] to dismiss · [V] cycles OFF → PILOT → WAKE",
            dim,
        ),
    ];

    frame.render_widget(
        Paragraph::new(lines)
            .block(p.block(" VOICE PILOT · REAL-TIME COMMAND PALETTE "))
            .style(p.text())
            .wrap(Wrap { trim: false }),
        rect,
    );
}

/// Projector-ready Spotlight Teleprompter view (`"spotlight"`).
pub(super) fn draw_spotlight_view(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let block = p.block(" SPOTLIGHT TELEPROMPTER · SAY \"SPOTLIGHT\" OR [Esc] TO EXIT ");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width < 20 || inner.height < 6 {
        return;
    }

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(2),
            Constraint::Min(3),
            Constraint::Length(2),
            Constraint::Length(2),
        ])
        .split(inner);

    // Top status & bookmark line
    let latest = app.history.back();
    let (phase_label, phase_color) = match latest.map(|s| s.phase) {
        Some(TuiPhase::Final) => ("FINAL", p.green),
        Some(TuiPhase::Pending) => ("REFINING", p.yellow),
        Some(TuiPhase::Provisional) => ("LIVE STREAM", p.cyan),
        Some(TuiPhase::Incomplete) => ("INCOMPLETE", p.red),
        None => ("LISTENING", p.muted),
    };
    let mut top = vec![
        Span::styled(
            format!(" ◉ {phase_label} "),
            Style::default()
                .fg(phase_color)
                .add_modifier(Modifier::BOLD | Modifier::REVERSED),
        ),
        Span::styled(
            format!("  {} · {} ", app.governor.badge(), app.theme.label()),
            Style::default().fg(p.muted),
        ),
    ];
    if let Some(seg) = latest {
        if !seg.note.is_empty() {
            top.push(Span::styled(
                format!("  ★ {} ", sanitize_display(&seg.note)),
                Style::default().fg(p.yellow).add_modifier(Modifier::BOLD),
            ));
        }
    }
    frame.render_widget(Paragraph::new(Line::from(top)).style(p.text()), chunks[0]);

    // Top-anchored transcript stage: latest sentence pinned at row 0 with confidence heat map,
    // older finalized sentences cascading cleanly downward underneath.
    let mut stage_lines = Vec::new();
    let visible_segs: Vec<_> = app
        .history
        .iter()
        .rev()
        .filter(|s| !(s.phase == TuiPhase::Final && s.text.trim().is_empty()))
        .take(5)
        .collect();
    if let Some(seg) = visible_segs.first() {
        let text = sanitize_display(&seg.text);
        let fallback_bold = Style::default()
            .fg(p.foreground)
            .add_modifier(Modifier::BOLD);
        let sentences = split_sentences_newest_first(&text);
        if sentences.is_empty() {
            stage_lines.push(Line::styled("(listening…)", Style::default().fg(p.muted)));
        } else {
            for (s_idx, (word_off, sentence)) in sentences.into_iter().enumerate() {
                let is_top_sentence = s_idx == 0;
                let base_style = if is_top_sentence {
                    fallback_bold
                } else {
                    Style::default().fg(p.muted)
                };
                let spans = build_confidence_spans(
                    sentence,
                    &seg.words,
                    word_off,
                    app.heatmap_mode,
                    app.theme,
                    app.colormap,
                    p,
                    base_style,
                    is_top_sentence,
                );
                stage_lines.push(Line::from(spans));
            }
        }
        if app.show_phonemes && !seg.phones.is_empty() {
            stage_lines.push(Line::from(vec![
                Span::styled("/", Style::default().fg(p.muted)),
                Span::styled(seg.phones.clone(), Style::default().fg(p.cyan)),
                Span::styled("/", Style::default().fg(p.muted)),
            ]));
        }
        if visible_segs.len() > 1 {
            let rule_w = usize::from(chunks[1].width.saturating_sub(8)).clamp(8, 56);
            stage_lines.push(Line::styled(
                "─".repeat(rule_w),
                Style::default().fg(p.border),
            ));
            for older in visible_segs.iter().skip(1) {
                let older_text = sanitize_display(&older.text);
                let spans = build_confidence_spans(
                    &older_text,
                    &older.words,
                    0,
                    app.heatmap_mode,
                    app.theme,
                    app.colormap,
                    p,
                    Style::default().fg(p.muted),
                    false,
                );
                stage_lines.push(Line::from(spans));
            }
        }
    } else {
        stage_lines.push(Line::styled(
            "Speak naturally — latest sentence stays pinned at the top with live word confidence.",
            Style::default().fg(p.muted),
        ));
    }
    frame.render_widget(
        Paragraph::new(stage_lines)
            .alignment(Alignment::Center)
            .wrap(Wrap { trim: true })
            .style(p.text()),
        chunks[1],
    );

    // Compact acoustic level meter
    let bar_w = usize::from(chunks[2].width.saturating_sub(18)).clamp(8, 48);
    let fill = ((app.signal.rms.clamp(0.0, 1.0) * 2.5).min(1.0) * bar_w as f32).round() as usize;
    let meter = format!(
        " LEVEL [{}{}] ",
        "█".repeat(fill),
        "░".repeat(bar_w.saturating_sub(fill))
    );
    frame.render_widget(
        Paragraph::new(Line::styled(
            meter,
            Style::default().fg(if app.signal.peak > 0.92 {
                p.red
            } else {
                p.cyan
            }),
        ))
        .alignment(Alignment::Center)
        .style(p.text()),
        chunks[2],
    );

    // Bottom quick voice dock
    frame.render_widget(
        Paragraph::new(Line::styled(
            "Say: overdrive · xray · slow mo · lens · matrix · bookmark · snapshot · tour · undo · dictate",
            Style::default().fg(p.muted),
        ))
        .alignment(Alignment::Center)
        .style(p.text()),
        chunks[3],
    );
}

#[cfg(test)]
mod tests {
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    use crate::tui::app::{App, UiEvent};
    use crate::tui::render::Renderer;
    use crate::tui::scheduler::PowerMode;
    use crate::tui::voice::VoiceMode;

    #[test]
    fn voice_hud_cheatsheet_and_spotlight_render_cleanly() {
        let mut app = App::new(
            "Studio Mic".into(),
            "48kHz · 1ch".into(),
            "v4.2.0".into(),
            "test".into(),
            PowerMode::Auto,
            false,
        );
        app.voice.set_mode(VoiceMode::Pilot);
        let evs = app.voice.on_partial(1, "cinema xray", 1_000);
        assert_eq!(evs.len(), 2);
        app.now_ms = 1_200;
        app.voice_cheatsheet = true;

        let backend = TestBackend::new(120, 32);
        let mut term = Terminal::new(backend).unwrap();
        let mut renderer = Renderer::default();
        term.draw(|f| renderer.draw(f, &app)).unwrap();

        let text: String = term
            .backend()
            .buffer()
            .content
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(text.contains("VOICE PILOT"), "missing Voice Pilot HUD");
        assert!(text.contains("XRAY"), "missing fired command label");
        assert!(
            text.contains("REAL-TIME COMMAND PALETTE"),
            "missing voice cheatsheet overlay"
        );

        // Verify Spotlight Teleprompter view renders cleanly!
        app.voice_cheatsheet = false;
        app.spotlight = true;
        app.apply(UiEvent::Partial {
            id: 2,
            text: "Testing live spotlight mode".into(),
        });
        term.draw(|f| renderer.draw(f, &app)).unwrap();
        let spot_text: String = term
            .backend()
            .buffer()
            .content
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(spot_text.contains("SPOTLIGHT TELEPROMPTER"));
        assert!(spot_text.contains("Testing live spotlight mode"));

        // Verify Wake mode + NO_COLOR resets every single cell cleanly.
        app.spotlight = false;
        app.no_color = true;
        app.voice.set_mode(VoiceMode::Wake);
        term.draw(|f| renderer.draw(f, &app)).unwrap();
        assert!(term
            .backend()
            .buffer()
            .content
            .iter()
            .all(|c| c.fg == ratatui::style::Color::Reset && c.bg == ratatui::style::Color::Reset));
    }
}
