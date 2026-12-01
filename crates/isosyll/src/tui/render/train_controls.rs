//! Training controls and microphone profile overlay.
use super::*;

pub(super) fn draw_train_controls(frame: &mut Frame<'_>, area: Rect, hangover_ms: u32, p: Palette) {
    if area.width < 160 {
        frame.render_widget(
            Paragraph::new(
                " u Undo · k Keep · r Redo · j Skip · f Rate · [e] Bank · [s] Review · d Mic",
            )
            .style(p.text()),
            area,
        );
        return;
    }

    let line = Line::from(vec![
        Span::styled(
            " [u/Bksp]",
            Style::default().fg(p.magenta).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" Undo / Go Back  ", Style::default().fg(p.muted)),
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
        Span::styled(" Mic  [e] Bank  [s] Review", Style::default().fg(p.muted)),
    ]);
    frame.render_widget(Paragraph::new(line).style(p.text()), area);
}

pub(super) fn draw_train_profile_overlay(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let Some(train) = app.train.as_ref() else {
        return;
    };
    let w = area.width.min(72);
    let h = area.height.min(18);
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
        Line::from(format!(
            "  Retained WAVs: {} · This session: {}",
            train.retained_recordings(),
            train.session_saved()
        )),
        Line::from(format!(
            "  Data folder: {}",
            sanitize_display(&train.data_directory().display().to_string())
        )),
        Line::from(format!(
            "  Profile folder: {}",
            sanitize_display(&train.profile_directory().display().to_string())
        )),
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
            .wrap(Wrap { trim: false })
            .style(p.text()),
        rect,
    );
}
