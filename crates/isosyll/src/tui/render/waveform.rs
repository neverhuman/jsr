//! Direct-buffer color-graded Braille/Block waveform, dBFS target meter, and acoustic health badges.
#![forbid(unsafe_code)]

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Gauge, Paragraph};
use ratatui::Frame;

use super::Palette;
use crate::sleep::ModelState;
use crate::tui::app::App;
use crate::tui::telemetry::dbfs;
use crate::tui::tiers::WaveGlyph;
use crate::tui::visual::source_time;

/// Render the waveform stage + native dBFS/health meter strip.
pub(super) fn draw_signal(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let parts = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(20), Constraint::Length(24)])
        .split(area);
    draw_waveform_panel(frame, parts[0], app, p);
    draw_level_meter(frame, parts[1], app, p);
}

pub(super) fn draw_waveform_panel(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let sleep_tag = app.sleep.state.label();
    let title = format!(
        " WAVE / 16 kHz · {} · {} · view age {} ",
        source_time(app.metrics.audio_samples),
        sleep_tag,
        app.metrics
            .source_age_ms
            .map_or_else(|| "—".into(), |age| format!("{age:.0} ms"))
    );
    let block = p.block(&title);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    match app.wave_glyph {
        WaveGlyph::Braille => paint_braille_wave(frame, inner, app, p),
        WaveGlyph::Blocks => paint_block_wave(frame, inner, app, p),
    }
}

fn wave_accent(app: &App, abs_amp: f32, p: Palette) -> Color {
    if app.signal.clipped || abs_amp >= 0.92 {
        return p.red;
    }
    match app.sleep.state {
        ModelState::Sleeping => p.muted,
        ModelState::Waking => p.yellow,
        ModelState::Draining => p.yellow,
        ModelState::Failed => p.red,
        ModelState::Active => {
            if abs_amp >= 0.45 {
                p.green
            } else if abs_amp >= 0.12 {
                p.cyan
            } else {
                p.lavender
            }
        }
    }
}

/// Braille 2×4 subpixel vertical envelope renderer (zero allocations per frame).
fn paint_braille_wave(frame: &mut Frame<'_>, inner: Rect, app: &App, p: Palette) {
    const DOTS: [[u8; 4]; 2] = [[0x01, 0x02, 0x04, 0x40], [0x08, 0x10, 0x20, 0x80]];
    let waveform = &app.signal.waveform;
    let w = usize::from(inner.width);
    let h = usize::from(inner.height);
    let sub_h = h * 4;
    let mid = (sub_h as f32 - 1.0) * 0.5;
    let buf = frame.buffer_mut();

    let fx_on = app.governor.fx_allowed(app.reduced_motion);
    for cx in 0..w {
        let mut col_bits = [0u8; 64]; // supports up to 64 rows safely
        let rows = h.min(col_bits.len());
        let mut cell_peak = 0.0_f32;
        for (sx, dots) in DOTS.iter().enumerate() {
            let sub_col = cx * 2 + sx;
            let raw_sample = sample_at(waveform, sub_col, w * 2);
            let sample = if fx_on {
                app.wave_trail.blended_peak(sub_col, w * 2, raw_sample)
            } else {
                raw_sample
            };
            cell_peak = cell_peak.max(sample.abs());
            let y_val = (mid - sample.clamp(-1.0, 1.0) * mid).round() as usize;
            let y_mid = mid.round() as usize;
            let (y0, y1) = if y_val <= y_mid {
                (y_val, y_mid)
            } else {
                (y_mid, y_val)
            };
            for sy in y0..=y1.min(sub_h.saturating_sub(1)) {
                let row = sy / 4;
                if row < rows {
                    col_bits[row] |= dots[sy % 4];
                }
            }
        }
        let color = wave_accent(app, cell_peak, p);
        let screen_x = inner.x + cx as u16;
        for (ry, &mask) in col_bits.iter().enumerate().take(rows) {
            let ch = char::from_u32(0x2800 + u32::from(mask)).unwrap_or(' ');
            let cell = &mut buf[(screen_x, inner.y + ry as u16)];
            let mut tmp = [0u8; 4];
            let s = ch.encode_utf8(&mut tmp);
            cell.set_symbol(s).set_fg(color).set_bg(p.background);
        }
    }
}

/// Eighth-block symmetric amplitude bars (`b` fallback for fonts with visible empty Braille dots).
fn paint_block_wave(frame: &mut Frame<'_>, inner: Rect, app: &App, p: Palette) {
    const BARS: [&str; 9] = [" ", "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"];
    let waveform = &app.signal.waveform;
    let w = usize::from(inner.width);
    let h = usize::from(inner.height);
    let buf = frame.buffer_mut();

    for cx in 0..w {
        let amp = sample_at(waveform, cx, w).abs().clamp(0.0, 1.0);
        let total_eighths = (amp * (h * 8) as f32).round() as usize;
        let color = wave_accent(app, amp, p);
        let screen_x = inner.x + cx as u16;
        for ry in 0..h {
            let from_bottom = h - 1 - ry;
            let level = total_eighths.saturating_sub(from_bottom * 8).min(8);
            let cell = &mut buf[(screen_x, inner.y + ry as u16)];
            cell.set_symbol(BARS[level])
                .set_fg(color)
                .set_bg(p.background);
        }
    }
}

fn sample_at(waveform: &[f32], index: usize, total: usize) -> f32 {
    if waveform.is_empty() || total == 0 {
        return 0.0;
    }
    let lo = (index * waveform.len()) / total;
    let hi = (((index + 1) * waveform.len()) / total)
        .max(lo + 1)
        .min(waveform.len());
    let mut best = 0.0_f32;
    for &v in &waveform[lo..hi] {
        if v.is_finite() && v.abs() > best.abs() {
            best = v;
        }
    }
    best
}

fn draw_level_meter(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let meter_block = p.block(" NATIVE LEVEL / dBFS ");
    let inner = meter_block.inner(area);
    frame.render_widget(meter_block, area);
    if inner.height == 0 {
        return;
    }
    let peak = app.signal.peak.clamp(0.0, 1.0);
    let rms = app.signal.rms.clamp(0.0, 1.0);
    let rms_db = if rms > 1e-5 {
        Some(20.0 * rms.log10())
    } else {
        None
    };
    let in_sweet_spot = rms_db.is_some_and(|db| (-28.0..=-18.0).contains(&db));
    let meter_parts = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(0),
        ])
        .split(inner);
    frame.render_widget(
        Gauge::default()
            .ratio(f64::from(peak))
            .gauge_style(
                Style::default()
                    .fg(if app.signal.clipped { p.red } else { p.cyan })
                    .bg(p.background),
            )
            .label(format!("PEAK {}", dbfs(peak))),
        meter_parts[0],
    );
    frame.render_widget(
        Gauge::default()
            .ratio(f64::from(rms))
            .gauge_style(
                Style::default()
                    .fg(if in_sweet_spot { p.green } else { p.magenta })
                    .bg(p.background),
            )
            .label(format!("RMS  {}", dbfs(rms))),
        meter_parts[1],
    );
    if meter_parts[2].height > 0 {
        let mut lines = Vec::new();
        let clip_span = if app.signal.clipped {
            Span::styled(
                "● CLIPPING",
                Style::default().fg(p.red).add_modifier(Modifier::BOLD),
            )
        } else if in_sweet_spot {
            Span::styled("● level optimal", Style::default().fg(p.green))
        } else {
            Span::styled("○ no clipping", Style::default().fg(p.muted))
        };
        lines.push(Line::from(clip_span));
        if meter_parts[2].height >= 2 {
            let health = if app.narrowband_input {
                Span::styled("! narrowband <7kHz", Style::default().fg(p.yellow))
            } else {
                Span::styled(
                    format!("gate {}", app.sleep.state.label()),
                    Style::default().fg(p.muted),
                )
            };
            lines.push(Line::from(health));
        }
        frame.render_widget(Paragraph::new(lines).style(p.text()), meter_parts[2]);
    }
}
