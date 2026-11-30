//! Voice Pilot live telemetry HUD ribbon and interactive Voice Command Cheatsheet overlay.
#![forbid(unsafe_code)]

use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph};
use ratatui::Frame;

use super::Palette;
use crate::tui::app::App;
use crate::tui::sanitize::sanitize_display;

/// Compact 1-line live Voice Pilot HUD shown above the footer whenever Voice Pilot is enabled.
pub(super) fn draw_voice_hud(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    if area.height == 0 || area.width < 20 {
        return;
    }
    let mut spans = Vec::new();
    if app.voice.held_in_train {
        spans.push(Span::styled(
            " VOICE PILOT · HELD IN TRAIN ",
            Style::default()
                .fg(p.yellow)
                .add_modifier(Modifier::BOLD | Modifier::REVERSED),
        ));
        spans.push(Span::styled(
            "  Reading prompts safely ignored · [Esc] Cockpit resumes voice driving · [V] off",
            Style::default().fg(p.muted),
        ));
    } else {
        let pulsing = app
            .voice
            .last_event()
            .is_some_and(|e| app.now_ms.saturating_sub(e.at_ms) < 900);
        let pill_fg = if pulsing { p.green } else { p.cyan };
        spans.push(Span::styled(
            " VOICE PILOT ",
            Style::default()
                .fg(pill_fg)
                .add_modifier(Modifier::BOLD | Modifier::REVERSED),
        ));
        if let Some(badge) = app.voice_choreo.badge() {
            spans.push(Span::styled(
                format!(" [{badge}]"),
                Style::default().fg(p.magenta).add_modifier(Modifier::BOLD),
            ));
        }

        if let Some(ev) = app.voice.last_event() {
            spans.push(Span::styled("  ⚡ ", Style::default().fg(p.yellow)));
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
            if area.width >= 105 && app.voice.recent.len() > 1 {
                let trail: Vec<String> = app
                    .voice
                    .recent
                    .iter()
                    .take(4)
                    .rev()
                    .map(|e| sanitize_display(&e.spoken).into_owned())
                    .collect();
                spans.push(Span::styled(
                    format!("   │  {}", trail.join(" → ")),
                    Style::default().fg(p.muted),
                ));
            }
        } else {
            spans.push(Span::styled(
                "  Say: cinema · xray · slow mo · attention · ember · viridis · freeze · snapshot · tour · commands",
                Style::default().fg(p.muted),
            ));
        }
    }

    frame.render_widget(Paragraph::new(Line::from(spans)).style(p.text()), area);
}

/// Centered Voice Command Cheatsheet popup toggled by saying `"commands"`.
pub(super) fn draw_voice_cheatsheet(frame: &mut Frame<'_>, area: Rect, p: Palette) {
    let w = area.width.min(82);
    let h = area.height.min(20);
    if w < 36 || h < 10 {
        return;
    }
    let rect = Rect {
        x: area.x + area.width.saturating_sub(w) / 2,
        y: area.y + area.height.saturating_sub(h) / 2,
        width: w,
        height: h,
    };
    frame.render_widget(Clear, rect);

    let key = Style::default().fg(p.cyan).add_modifier(Modifier::BOLD);
    let hi = Style::default().fg(p.green).add_modifier(Modifier::BOLD);
    let dim = Style::default().fg(p.muted);

    let lines = vec![
        Line::from(vec![
            Span::styled("  VIEWS      ", key),
            Span::raw(
                "cockpit · xray · attention/lens · beam · resources · night · train · next · back",
            ),
        ]),
        Line::from(vec![
            Span::styled("  TIERS      ", key),
            Span::raw("stealth (V0) · crisp (V1) · studio (V2) · cinema (V5) · enhance · minimal"),
        ]),
        Line::from(vec![
            Span::styled("  THEMES     ", key),
            Span::raw("obsidian · ember · phosphor/matrix · paper · high contrast · next theme"),
        ]),
        Line::from(vec![
            Span::styled("  COLORMAPS  ", key),
            Span::raw(
                "inferno · viridis · plasma · ocean · ice fire · sweep · scroll · braille · blocks",
            ),
        ]),
        Line::from(vec![
            Span::styled("  NEURAL     ", key),
            Span::raw(
                "slow mo · update · novelty · energy · layer 1..16 · deeper · head 1..6 · grid",
            ),
        ]),
        Line::from(vec![
            Span::styled("  SCENES     ", key),
            Span::raw("cyber · volcano · arctic · focus   │   "),
            Span::styled("tour / showcase", hi),
            Span::raw(" · cycle · stop"),
        ]),
        Line::from(vec![
            Span::styled("  STAGECRAFT ", key),
            Span::raw("freeze · resume · snapshot · copy · bookmark · clear · drawer · voice off"),
        ]),
        Line::from(""),
        Line::from(vec![
            Span::styled("  DEMO PATH  ", hi),
            Span::styled(
                "Try saying in one breath: \"cinema · ember · xray · slow mo\"",
                Style::default().fg(p.yellow),
            ),
        ]),
        Line::from(vec![
            Span::styled("             ", hi),
            Span::styled(
                "Or: \"attention · layer twelve · head two · ocean · snapshot\"",
                Style::default().fg(p.yellow),
            ),
        ]),
        Line::from(""),
        Line::styled(
            "  Say \"commands\" or press [Esc] to close · [V] toggles Voice Pilot ON/OFF",
            dim,
        ),
    ];

    frame.render_widget(
        Paragraph::new(lines)
            .block(p.block(" VOICE PILOT · REAL-TIME COMMAND PALETTE "))
            .style(p.text()),
        rect,
    );
}

#[cfg(test)]
mod tests {
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    use crate::tui::app::App;
    use crate::tui::render::Renderer;
    use crate::tui::scheduler::PowerMode;

    #[test]
    fn voice_hud_and_cheatsheet_render_cleanly() {
        let mut app = App::new(
            "Studio Mic".into(),
            "48kHz · 1ch".into(),
            "v4.2.0".into(),
            "test".into(),
            PowerMode::Auto,
            false,
        );
        app.voice.set_enabled(true);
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
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(text.contains("VOICE PILOT"), "missing Voice Pilot HUD");
        assert!(text.contains("XRAY"), "missing fired command label");
        assert!(
            text.contains("REAL-TIME COMMAND PALETTE"),
            "missing voice cheatsheet overlay"
        );
    }
}
