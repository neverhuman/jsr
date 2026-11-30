//! Cell painters sharing one sample clock; absent observations remain blank.
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use ultra_engine::telemetry::LayerStat;

use super::super::{EncoderMetric, Palette};
use crate::tui::app::App;
use crate::tui::sanitize::sanitize_display;
use crate::tui::theme::{mix_oklab, rgb_to_xterm256};

fn range(app: &App, x: usize, width: usize) -> (u64, u64) {
    let (start, end) = app.timeline.window();
    let span = end.saturating_sub(start).max(1);
    (
        start + span * x as u64 / width.max(1) as u64,
        start + span * (x + 1) as u64 / width.max(1) as u64,
    )
}

fn overlaps(start: u64, end: u64, lo: u64, hi: u64) -> bool {
    start < hi && end > lo
}

fn empty_hint(frame: &mut Frame<'_>, area: Rect, text: &str, p: Palette) {
    if area.width > 0 && area.height > 0 {
        frame.render_widget(Paragraph::new(text).style(p.text().fg(p.muted)), area);
    }
}

#[path = "flow_wave.rs"]
mod wave;

pub(super) fn waveform(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
    lut: &[[u8; 3]; 256],
) {
    wave::draw(frame, area, app, p, lut);
}

pub(super) fn gate(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    for x in 0..usize::from(area.width) {
        let (lo, hi) = range(app, x, usize::from(area.width));
        let bins: Vec<_> = app
            .timeline
            .audio
            .iter()
            .filter(|b| overlaps(b.start_sample, b.end_sample, lo, hi))
            .collect();
        if bins.is_empty() {
            continue;
        }
        let hot = bins.iter().any(|b| b.gate_open);
        frame.buffer_mut()[(area.x + x as u16, area.y)]
            .set_symbol(if hot { "▆" } else { "━" })
            .set_fg(if hot { p.cyan } else { p.border })
            .set_bg(p.background);
    }
}

fn pool(bins: &[f32], pixel: usize, pixels: usize) -> f32 {
    if bins.is_empty() {
        return 0.0;
    }
    let lo = pixel * bins.len() / pixels.max(1);
    let hi = ((pixel + 1) * bins.len() / pixels.max(1))
        .max(lo + 1)
        .min(bins.len());
    bins[lo.min(bins.len() - 1)..hi]
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0_f32, f32::max)
        .clamp(0.0, 1.0)
}

fn pair(frame: &mut Frame<'_>, x: u16, y: u16, hi: f32, lo: f32, p: Palette, lut: &[[u8; 3]; 256]) {
    // Geometry is identical in color/mono; darkness never becomes fabricated texture.
    let cell = &mut frame.buffer_mut()[(x, y)];
    match (hi > 0.025, lo > 0.025) {
        (false, false) => {
            cell.set_symbol(" ")
                .set_fg(p.foreground)
                .set_bg(p.map_lut(lut, 0.0, x, y));
        }
        (true, false) => {
            cell.set_symbol("▀")
                .set_fg(p.map_lut(lut, hi, x, y))
                .set_bg(p.background);
        }
        (false, true) => {
            cell.set_symbol("▄")
                .set_fg(p.map_lut(lut, lo, x, y))
                .set_bg(p.background);
        }
        (true, true) => {
            cell.set_symbol("▀")
                .set_fg(p.map_lut(lut, hi, x, y))
                .set_bg(p.map_lut(lut, lo, x, y));
        }
    }
}

pub(super) fn mel(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette, lut: &[[u8; 3]; 256]) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    if app.timeline.mel.is_empty() {
        empty_hint(frame, area, "Waiting for observed feature columns", p);
        return;
    }
    let pixels = usize::from(area.height) * 2;
    for x in 0..usize::from(area.width) {
        let (lo, hi) = range(app, x, usize::from(area.width));
        let mut bins = Vec::<f32>::new();
        for column in &app.timeline.mel {
            if overlaps(column.start_sample, column.end_sample, lo, hi) {
                bins.resize(bins.len().max(column.bins.len()), 0.0);
                for (i, &v) in column.bins.iter().enumerate() {
                    if v.is_finite() {
                        bins[i] = bins[i].max(v);
                    }
                }
            }
        }
        if bins.is_empty() {
            continue;
        }
        for y in 0..usize::from(area.height) {
            pair(
                frame,
                area.x + x as u16,
                area.y + y as u16,
                pool(&bins, pixels - y * 2 - 1, pixels),
                pool(&bins, pixels - y * 2 - 2, pixels),
                p,
                lut,
            );
        }
    }
}

fn metric(app: &App, stat: &LayerStat) -> f32 {
    let v = match app.encoder_metric {
        EncoderMetric::Update => stat.update_ratio / 1.5,
        EncoderMetric::Novelty => stat.novelty,
        EncoderMetric::Energy => stat.rms / 3.0,
    };
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

pub(super) fn layers(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
    lut: &[[u8; 3]; 256],
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    if app.timeline.layers.is_empty() {
        empty_hint(
            frame,
            area,
            "No layer observations · V3+ inspector required",
            p,
        );
        return;
    }
    let n = app.arch.n_blocks;
    if n == 0 {
        return;
    }
    let pixels = usize::from(area.height) * 2;
    for x in 0..usize::from(area.width) {
        let (lo, hi) = range(app, x, usize::from(area.width));
        let mut values = vec![0.0_f32; n];
        let mut found = false;
        for column in &app.timeline.layers {
            if overlaps(column.start_sample, column.end_sample, lo, hi) {
                for stat in &column.stats {
                    if stat.stage_id > 0 && stat.stage_id <= n {
                        values[stat.stage_id - 1] =
                            values[stat.stage_id - 1].max(metric(app, stat));
                        found = true;
                    }
                }
            }
        }
        if !found {
            continue;
        }
        for y in 0..usize::from(area.height) {
            pair(
                frame,
                area.x + x as u16,
                area.y + y as u16,
                pool(&values, pixels - y * 2 - 1, pixels),
                pool(&values, pixels - y * 2 - 2, pixels),
                p,
                lut,
            );
        }
    }
}

pub(super) fn attention(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    if area.width == 0 {
        return;
    }
    let Some(timed) = &app.timeline.attention else {
        empty_hint(frame, area, "No captured attention · V4+", p);
        return;
    };
    let snapshot = &timed.snapshot;
    let mut weights = vec![0.0_f32; snapshot.nk];
    for head in &snapshot.heads {
        for (index, &v) in head.weights.iter().take(weights.len()).enumerate() {
            if v.is_finite() && v >= 0.0 {
                weights[index] += v;
            }
        }
    }
    let peak = weights.iter().copied().fold(0.0_f32, f32::max);
    if peak <= 0.0 {
        return;
    }
    let hop = 640 * u64::from(snapshot.rate_div.max(1));
    let key_start = timed.end_sample.saturating_sub(hop * snapshot.nk as u64);
    for x in 0..usize::from(area.width) {
        let (lo, hi) = range(app, x, usize::from(area.width));
        let mut value = 0.0_f32;
        let mut found = false;
        for (i, &v) in weights.iter().enumerate() {
            let start = key_start + i as u64 * hop;
            if overlaps(start, start + hop, lo, hi) {
                value = value.max(v / peak);
                found = true;
            }
        }
        if found {
            let rgb = mix_oklab([7, 11, 20], [182, 146, 255], value.sqrt());
            let color = if p.no_color {
                ratatui::style::Color::Reset
            } else if p.true_color {
                ratatui::style::Color::Rgb(rgb[0], rgb[1], rgb[2])
            } else {
                ratatui::style::Color::Indexed(rgb_to_xterm256(rgb))
            };
            let symbol = if value > 0.5 {
                "█"
            } else if value > 0.1 {
                "▄"
            } else {
                "▁"
            };
            frame.buffer_mut()[(area.x + x as u16, area.y)]
                .set_symbol(symbol)
                .set_fg(color)
                .set_bg(p.background);
        }
    }
}

pub(super) fn words(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) -> usize {
    if area.width == 0 || area.height < 2 {
        return 0;
    }
    let (start, end) = app.timeline.window();
    let span = end.saturating_sub(start).max(1);
    let mut occupied = vec![false; usize::from(area.width)];
    let mut omitted = 0;
    for word in app.timeline.words.iter().rev() {
        if word.source_sample < start || word.source_sample > end {
            continue;
        }
        let anchor = (((word.source_sample - start) * u64::from(area.width) / span) as usize)
            .min(usize::from(area.width) - 1);
        frame.buffer_mut()[(area.x + anchor as u16, area.y)]
            .set_symbol("╵")
            .set_fg(p.yellow)
            .set_bg(p.background);
        let text = sanitize_display(&word.text);
        let text_width =
            unicode_width::UnicodeWidthStr::width(text.as_ref()).min(usize::from(area.width));
        let x = anchor
            .saturating_sub(text_width / 2)
            .min(usize::from(area.width) - text_width);
        if occupied[x..x + text_width].iter().any(|v| *v) {
            omitted += 1;
            continue;
        }
        occupied[x..x + text_width].fill(true);
        frame.render_widget(
            Paragraph::new(text.into_owned()).style(Style::default().fg(p.background).bg(p.yellow)),
            Rect::new(area.x + x as u16, area.y + 1, text_width as u16, 1),
        );
    }
    omitted
}

/// Show actual admitted source position even while the initial window contains blank future.
pub(super) fn ruler(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette, omitted: usize) {
    if area.width == 0 {
        return;
    }
    let (start, end) = app.timeline.window();
    let span = end.saturating_sub(start).max(1);
    let width = usize::from(area.width);
    let cursor = (((app.timeline.end_sample.saturating_sub(start)) * u64::from(area.width) / span)
        as usize)
        .min(width - 1);
    frame.render_widget(
        Paragraph::new("─".repeat(width)).style(p.text().fg(p.border)),
        area,
    );
    let now = format!("now {:.1}s", app.timeline.end_sample as f64 / 16_000.0);
    let label_width = now.len().min(width.saturating_sub(1));
    let label_start = if cursor + label_width + 2 <= width {
        cursor + 1
    } else {
        cursor.saturating_sub(label_width + 1)
    };
    let mut used = vec![false; width];
    used[cursor] = true;
    if label_width > 0 {
        frame.render_widget(
            Paragraph::new(now).style(p.text().fg(p.cyan)),
            Rect::new(area.x + label_start as u16, area.y, label_width as u16, 1),
        );
        used[label_start..label_start + label_width].fill(true);
    }
    let mut labels = vec![(0, format!("{:.1}s", start as f64 / 16_000.0))];
    let right = format!("{:.1}s", end as f64 / 16_000.0);
    labels.push((width.saturating_sub(right.len()), right));
    for (x, text) in labels {
        let len = text.len().min(width.saturating_sub(x));
        if len > 0 && used[x..x + len].iter().all(|v| !*v) {
            frame.render_widget(
                Paragraph::new(text).style(p.text().fg(p.muted)),
                Rect::new(area.x + x as u16, area.y, len as u16, 1),
            );
            used[x..x + len].fill(true);
        }
    }
    if omitted > 0 {
        let text = format!("{omitted} word labels overlap");
        if text.len() <= width {
            if let Some(x) = used
                .windows(text.len())
                .position(|window| window.iter().all(|v| !*v))
            {
                frame.render_widget(
                    Paragraph::new(text.clone()).style(p.text().fg(p.muted)),
                    Rect::new(area.x + x as u16, area.y, text.len() as u16, 1),
                );
            }
        }
    }
    frame.buffer_mut()[(area.x + cursor as u16, area.y)]
        .set_symbol("▲")
        .set_fg(p.cyan)
        .set_bg(p.background);
}
