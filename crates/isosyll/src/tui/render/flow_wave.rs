//! Observed waveform history with Braille detail and a block-font fallback.
use ratatui::layout::Rect;
use ratatui::widgets::Paragraph;
use ratatui::Frame;

use super::{empty_hint, overlaps, range, Palette};
use crate::tui::app::App;
use crate::tui::tiers::WaveGlyph;

pub(super) fn draw(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette, lut: &[[u8; 3]; 256]) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    if app.timeline.audio.is_empty() {
        empty_hint(frame, area, "Waiting for observed PCM envelope", p);
        return;
    }
    let peak = app
        .timeline
        .audio
        .iter()
        .map(|b| b.min.abs().max(b.max.abs()))
        .filter(|v| v.is_finite())
        .fold(0.0_f32, f32::max);
    let gain = if peak > 0.0 {
        (0.88 / peak).clamp(1.0, 32.0)
    } else {
        1.0
    };
    match app.wave_glyph {
        WaveGlyph::Braille => braille(frame, area, app, p, lut, gain),
        WaveGlyph::Blocks => blocks(frame, area, app, p, lut, gain),
    }
    // Both glyph modes share display-only gain; recorded PCM stays untouched.
    frame.render_widget(
        Paragraph::new(format!("display ×{gain:.1}")).style(p.text().fg(p.muted)),
        Rect::new(area.x, area.y, area.width.min(16), 1),
    );
}

fn envelope(app: &App, x: usize, width: usize) -> Option<(f32, f32)> {
    let (lo, hi) = range(app, x, width);
    let mut found = false;
    let mut min = 1.0_f32;
    let mut max = -1.0_f32;
    for b in &app.timeline.audio {
        if overlaps(b.start_sample, b.end_sample, lo, hi) && b.min.is_finite() && b.max.is_finite()
        {
            min = min.min(b.min);
            max = max.max(b.max);
            found = true;
        }
    }
    found.then_some((min, max))
}

fn braille(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
    lut: &[[u8; 3]; 256],
    gain: f32,
) {
    let width = usize::from(area.width);
    let height = usize::from(area.height);
    let mut dots = vec![0u8; width * height];
    let mut levels = vec![0.0_f32; width];
    const DOTS: [[u8; 4]; 2] = [[1, 2, 4, 64], [8, 16, 32, 128]];
    for subx in 0..width * 2 {
        let Some((min, max)) = envelope(app, subx, width * 2) else {
            continue;
        };
        levels[subx / 2] = levels[subx / 2].max(min.abs().max(max.abs()) * gain);
        let dot_y = |v: f32| {
            (((1.0 - (v * gain).clamp(-1.0, 1.0)) * 0.5 * (height * 4 - 1) as f32).round() as usize)
                .min(height * 4 - 1)
        };
        for y in dot_y(max)..=dot_y(min) {
            dots[(y / 4) * width + subx / 2] |= DOTS[subx % 2][y % 4];
        }
    }
    let buf = frame.buffer_mut();
    for y in 0..height {
        for x in 0..width {
            let mask = dots[y * width + x];
            if mask != 0 {
                let symbol = char::from_u32(0x2800 + u32::from(mask)).unwrap_or(' ');
                let mut bytes = [0; 4];
                let color = p.map_lut(
                    lut,
                    0.38 + levels[x].min(1.0) * 0.60,
                    area.x + x as u16,
                    area.y + y as u16,
                );
                buf[(area.x + x as u16, area.y + y as u16)]
                    .set_symbol(symbol.encode_utf8(&mut bytes))
                    .set_fg(color)
                    .set_bg(p.background);
            }
        }
    }
}

/// Peak envelope bars retain brief transients and observed quiet baselines without Braille.
fn blocks(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
    lut: &[[u8; 3]; 256],
    gain: f32,
) {
    const BARS: [&str; 9] = [" ", "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"];
    let width = usize::from(area.width);
    let height = usize::from(area.height);
    for x in 0..width {
        let Some((min, max)) = envelope(app, x, width) else {
            continue;
        };
        let amplitude = (min.abs().max(max.abs()) * gain).clamp(0.0, 1.0);
        let total = ((amplitude * (height * 8) as f32).round() as usize).max(1);
        let color = p.map_lut(lut, 0.38 + amplitude * 0.60, area.x + x as u16, area.y);
        for y in 0..height {
            let level = total.saturating_sub((height - 1 - y) * 8).min(8);
            if level > 0 {
                frame.buffer_mut()[(area.x + x as u16, area.y + y as u16)]
                    .set_symbol(BARS[level])
                    .set_fg(color)
                    .set_bg(p.background);
            }
        }
    }
}
