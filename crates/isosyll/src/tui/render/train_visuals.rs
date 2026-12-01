//! Measured acoustic instruments and profile details for the optional wide Train surface.
#![forbid(unsafe_code)]

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph};
use ratatui::Frame;
use ultra_personal::RateBucket;

use super::Palette;
use crate::tui::app::App;
use crate::tui::telemetry::dbfs;

pub(super) fn draw_instruments(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let columns = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(55), Constraint::Length(32)])
        .split(area);
    draw_acoustics(frame, columns[0], app, p);
    draw_collection(frame, columns[1], app, p);
}

fn draw_acoustics(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let seconds = app.timeline.window_samples as f32 / 16_000.0;
    let title = format!(
        " INPUT / {seconds:.1}s · auto wave · PK {} RMS {} dBFS · {} ",
        dbfs(app.signal.peak),
        dbfs(app.signal.rms),
        if app.metrics.audio_samples == 0 && app.timeline.audio.is_empty() {
            "NO INPUT"
        } else if app.signal.clipped {
            "CLIP"
        } else {
            "OK"
        }
    );
    let (start, end) = app.timeline.window();
    let scope = if app.timeline.audio.is_empty() {
        "source-time MEL · latest wave unlinked"
    } else {
        "source time"
    };
    let block = p.block(&title).title_bottom(Line::styled(
        format!(
            " {:.1}s → {:.1}s · {scope} ",
            start as f64 / 16_000.0,
            end as f64 / 16_000.0
        ),
        Style::default().fg(p.muted),
    ));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width <= 7 || inner.height < 2 {
        return;
    }
    let wave_height = if inner.height >= 6 { 3 } else { 1 };
    let wave = Rect {
        height: wave_height,
        ..inner
    };
    let mel = Rect {
        y: inner.y + wave_height,
        height: inner.height - wave_height,
        ..inner
    };
    let wave_label = if app.timeline.audio.is_empty() {
        "LATEST"
    } else {
        "WAVE"
    };
    frame.render_widget(
        Paragraph::new(wave_label).style(Style::default().fg(p.muted)),
        Rect { width: 7, ..wave },
    );
    let bins = app
        .timeline
        .mel
        .back()
        .map_or(0, |column| column.bins.len());
    frame.render_widget(
        Paragraph::new(if bins == 0 {
            "MEL".to_owned()
        } else {
            format!("{bins} MEL")
        })
        .style(Style::default().fg(p.muted)),
        Rect { width: 7, ..mel },
    );
    draw_wave(
        frame,
        Rect {
            x: wave.x + 7,
            width: wave.width - 7,
            ..wave
        },
        app,
        p,
    );
    draw_mel(
        frame,
        Rect {
            x: mel.x + 7,
            width: mel.width - 7,
            ..mel
        },
        app,
        p,
    );
}

/// Map source intervals, preserving blank future space and gaps; drawing never advances clocks.
fn column_range(start: u64, end: u64, window: (u64, u64), width: usize) -> Option<(usize, usize)> {
    let (lo, hi) = window;
    if width == 0 || end <= lo || start >= hi || end <= start || hi <= lo {
        return None;
    }
    let span = hi - lo;
    let first = (start.saturating_sub(lo) * width as u64 / span) as usize;
    let last = ((end.min(hi) - lo) * width as u64).div_ceil(span) as usize;
    Some((first.min(width - 1), last.max(first + 1).min(width)))
}

fn wave_columns(app: &App, width: usize) -> Vec<Option<(f32, f32)>> {
    let mut columns = vec![None; width];
    for bin in &app.timeline.audio {
        let Some((first, last)) = column_range(
            bin.start_sample,
            bin.end_sample,
            app.timeline.window(),
            width,
        ) else {
            continue;
        };
        if !bin.min.is_finite() || !bin.max.is_finite() {
            continue;
        }
        for column in &mut columns[first..last] {
            let previous = column.unwrap_or((0.0_f32, 0.0_f32));
            *column = Some((previous.0.min(bin.min), previous.1.max(bin.max)));
        }
    }
    // Native input snapshots have no source timestamps: label them LATEST, never stretch them as history.
    if app.timeline.audio.is_empty() && app.metrics.audio_samples > 0 {
        for (x, column) in columns.iter_mut().enumerate() {
            let n = app.signal.waveform.len();
            if n == 0 {
                break;
            }
            let first = x * n / width;
            let last = ((x + 1) * n / width).max(first + 1).min(n);
            let mut envelope = (0.0_f32, 0.0_f32);
            for sample in &app.signal.waveform[first..last] {
                if sample.is_finite() {
                    envelope.0 = envelope.0.min(*sample);
                    envelope.1 = envelope.1.max(*sample);
                }
            }
            *column = Some(envelope);
        }
    }
    columns
}

fn draw_wave(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    const DOTS: [[u8; 4]; 2] = [[0x01, 0x02, 0x04, 0x40], [0x08, 0x10, 0x20, 0x80]];
    let columns = wave_columns(app, usize::from(area.width) * 2);
    let scale = columns
        .iter()
        .flatten()
        .fold(0.025_f32, |peak, &(min, max)| {
            peak.max(min.abs()).max(max.abs())
        });
    let mid = (f32::from(area.height) * 4.0 - 1.0) * 0.5;
    for x in 0..area.width {
        let mut masks = [0_u8; 3];
        for (sub_x, dots) in DOTS.iter().enumerate() {
            let Some((min, max)) = columns[usize::from(x) * 2 + sub_x] else {
                continue;
            };
            let top = (mid - max.clamp(-scale, scale) / scale * mid).round() as usize;
            let bottom = (mid - min.clamp(-scale, scale) / scale * mid).round() as usize;
            for sy in top..=bottom.min(usize::from(area.height) * 4 - 1) {
                masks[sy / 4] |= dots[sy % 4];
            }
        }
        for y in 0..area.height {
            let mask = masks[usize::from(y)];
            let glyph = if mask == 0 {
                ' '
            } else {
                char::from_u32(0x2800 + u32::from(mask)).unwrap_or(' ')
            };
            let mut encoded = [0_u8; 4];
            frame.buffer_mut()[(area.x + x, area.y + y)]
                .set_symbol(glyph.encode_utf8(&mut encoded))
                .set_fg(if app.signal.clipped { p.red } else { p.cyan })
                .set_bg(p.background);
        }
    }
}

fn pool_bin(bins: &[f32], index: usize, count: usize) -> f32 {
    if bins.is_empty() || count == 0 {
        return 0.0;
    }
    let first = index * bins.len() / count;
    let last = ((index + 1) * bins.len() / count)
        .max(first + 1)
        .min(bins.len());
    bins[first..last]
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0_f32, f32::max)
        .clamp(0.0, 1.0)
}

fn draw_mel(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let width = usize::from(area.width);
    let bins = usize::from(area.height) * 2;
    let mut values = vec![0.0_f32; width * bins];
    let mut measured = false;
    for column in &app.timeline.mel {
        let Some((first, last)) = column_range(
            column.start_sample,
            column.end_sample,
            app.timeline.window(),
            width,
        ) else {
            continue;
        };
        measured |= !column.bins.is_empty();
        for bin in 0..bins {
            let value = pool_bin(&column.bins, bin, bins);
            for x in first..last {
                values[x * bins + bin] = values[x * bins + bin].max(value);
            }
        }
    }
    let lut = app.colormap.build_lut();
    for x in 0..area.width {
        for y in 0..area.height {
            let hi = values[usize::from(x) * bins + bins - 1 - usize::from(y) * 2];
            let lo = values[usize::from(x) * bins + bins - 2 - usize::from(y) * 2];
            let px = area.x + x;
            let py = area.y + y;
            let (symbol, fg, bg) = match (hi >= 0.04, lo >= 0.04) {
                (false, false) => (" ", p.foreground, p.background),
                (true, false) => ("▀", p.map_lut(&lut, hi, px, py), p.background),
                (false, true) => ("▄", p.map_lut(&lut, lo, px, py), p.background),
                (true, true) if p.no_color => ("█", p.foreground, p.background),
                (true, true) => (
                    "▀",
                    p.map_lut(&lut, hi, px, py),
                    p.map_lut(&lut, lo, px, py),
                ),
            };
            frame.buffer_mut()[(px, py)]
                .set_symbol(symbol)
                .set_fg(fg)
                .set_bg(bg);
        }
    }
    if !measured {
        frame.render_widget(
            Paragraph::new("Awaiting measured source-time MEL frames")
                .style(Style::default().fg(p.muted)),
            area,
        );
    }
}

fn draw_collection(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let Some(train) = app.train.as_ref() else {
        return;
    };
    let counts = train.counts_by_rate();
    let rows = [
        ("NORMAL", RateBucket::Normal, p.cyan),
        ("FAST", RateBucket::Fast, p.yellow),
        ("TURBO", RateBucket::Turbo, p.magenta),
    ];
    let max = rows
        .iter()
        .map(|(_, rate, _)| counts.get(rate).copied().unwrap_or(0))
        .max()
        .unwrap_or(0)
        .max(1);
    let bar_width = usize::from(area.width.saturating_sub(17));
    let mut lines: Vec<Line<'static>> = rows
        .iter()
        .map(|(label, rate, color)| {
            let count = counts.get(rate).copied().unwrap_or(0);
            let filled = (count * bar_width).div_ceil(max).min(bar_width);
            Line::from(vec![
                Span::styled(format!("{label:6} "), Style::default().fg(p.muted)),
                Span::styled(
                    format!("{}{}", "▰".repeat(filled), "·".repeat(bar_width - filled)),
                    Style::default().fg(*color),
                ),
                Span::styled(format!(" {count}"), p.text()),
            ])
        })
        .collect();
    if area.height >= 7 {
        lines.push(Line::styled(
            format!(
                "Session {} · pending {}",
                train.session_saved(),
                train.pending_saves().iter().count()
            ),
            Style::default().fg(p.muted),
        ));
        lines.push(Line::styled(
            format!("Prompts left: {}", train.remaining_prompts()),
            Style::default().fg(p.muted),
        ));
    }
    if area.height >= 9 {
        lines.push(Line::styled(
            "Counts only · not accuracy",
            Style::default().fg(p.muted),
        ));
    }
    frame.render_widget(
        Paragraph::new(lines)
            .block(p.block(" PROFILE / RATE MIX "))
            .style(p.text()),
        area,
    );
}

#[cfg(test)]
#[path = "train_visuals_tests.rs"]
mod tests;

pub(super) fn draw_train_controls(frame: &mut Frame<'_>, area: Rect, hangover_ms: u32, p: Palette) {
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
        Span::styled(" Rate  ", Style::default().fg(p.muted)),
        Span::styled(
            "[e]",
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" Bank  ", Style::default().fg(p.muted)),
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
        Span::styled(" Mic  ", Style::default().fg(p.muted)),
        Span::styled(
            "[s]",
            Style::default().fg(p.magenta).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" Scores", Style::default().fg(p.muted)),
    ]);
    frame.render_widget(Paragraph::new(line).style(p.text()), area);
}

pub(super) fn draw_train_profile_overlay(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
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
