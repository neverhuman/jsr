//! Live 6-Head RoPE Sliding-Window Attention Lens (`F3` at `V4+`): 2×3 Grid + Head Zoom (`H`).
#![forbid(unsafe_code)]

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;

use super::Palette;
use crate::tui::app::App;

/// Render the 6-Head RoPE Attention Lens (`F3` at `V4+`).
pub(super) fn draw_lens_view(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
    lut: &[[u8; 3]; 256],
) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(6)])
        .split(area);

    let max_layer = app.arch.n_blocks.saturating_sub(1);
    let layer = app.attn_layer.min(max_layer);
    let mode_label = match app.attn_zoom_head {
        Some(h) => format!("HEAD {h} ZOOM (H grid · ←/→ head)"),
        None => "ALL HEADS GRID (H zoom head)".into(),
    };
    let latest = app.attn_history.back();
    let span_s = latest.map_or(0.0, |s| s.nk as f32 * 0.04 * f32::from(s.rate_div.max(1)));
    let header = Line::from(vec![
        Span::styled(
            format!(" LAYER B{:02}/{} ", layer + 1, app.arch.n_blocks.max(1)),
            Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("· window -{span_s:.2}s → 0ms · {mode_label} · ↑/↓ scrub layer"),
            Style::default().fg(p.muted),
        ),
    ]);
    frame.render_widget(
        Paragraph::new(header)
            .block(p.block(" 6-HEAD RoPE ATTENTION LENS / F3 "))
            .style(p.text()),
        rows[0],
    );

    if app.attn_history.is_empty() {
        frame.render_widget(
            Paragraph::new(
                "  Waiting for live attention chunk at V4 Lens (speak or replay audio)…",
            )
            .block(p.block(" ATTENTION MATRIX "))
            .style(Style::default().fg(p.muted)),
            rows[1],
        );
        return;
    }

    let n_heads = latest.map_or(0, |s| s.heads.len());
    if n_heads == 0 {
        return;
    }

    if let Some(zoom) = app.attn_zoom_head {
        let head = zoom % n_heads;
        draw_head_panel(frame, rows[1], app, head, p, lut);
        return;
    }

    // 2 rows × ceil(n_heads / 2) columns grid (e.g. 2×3 for 6-head R1 Conformer).
    let cols_per_row = n_heads.div_ceil(2).max(1);
    let grid_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(rows[1]);
    for r in 0..2 {
        let constraints: Vec<Constraint> = (0..cols_per_row)
            .map(|_| Constraint::Ratio(1, cols_per_row as u32))
            .collect();
        let grid_cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints(constraints)
            .split(grid_rows[r]);
        for (c, cell_area) in grid_cols.iter().enumerate() {
            let head = r * cols_per_row + c;
            if head < n_heads {
                draw_head_panel(frame, *cell_area, app, head, p, lut);
            }
        }
    }
}

/// Paint one head's rolling chunk×key RoPE attention heatmap directly into the buffer.
fn draw_head_panel(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    head: usize,
    p: Palette,
    lut: &[[u8; 3]; 256],
) {
    let latest_head = app.attn_history.back().and_then(|s| s.heads.get(head));
    let title = match latest_head {
        Some(h) => format!(
            " H{head} · H={:.2}b · lag -{:.0}ms ",
            h.entropy_bits, h.peak_lag_ms
        ),
        None => format!(" H{head} "),
    };
    let block = p.block(&title);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let w = usize::from(inner.width);
    let h = usize::from(inner.height);
    let vrows = h * 2;
    let total = app.attn_history.len();
    let buf = frame.buffer_mut();

    for ry in 0..h {
        // Newest chunks at bottom (or scrolling top-to-bottom); newest at bottom row.
        let top_idx = total.checked_sub(vrows - ry * 2);
        let bot_idx = total.checked_sub(vrows - (ry * 2 + 1));
        let top_w = top_idx
            .and_then(|i| app.attn_history.get(i))
            .and_then(|s| s.heads.get(head))
            .map(|hv| hv.weights.as_slice());
        let bot_w = bot_idx
            .and_then(|i| app.attn_history.get(i))
            .and_then(|s| s.heads.get(head))
            .map(|hv| hv.weights.as_slice());

        for cx in 0..w {
            let sx = inner.x + cx as u16;
            let sy = inner.y + ry as u16;
            let hi = top_w.map_or(0.0, |ws| sample_attn(ws, cx, w));
            let lo = bot_w.map_or(0.0, |ws| sample_attn(ws, cx, w));
            let cell = &mut buf[(sx, sy)];
            const THRESH: f32 = 0.04;
            match (hi >= THRESH, lo >= THRESH) {
                (false, false) => {
                    cell.set_symbol(" ")
                        .set_fg(p.foreground)
                        .set_bg(p.background);
                }
                (true, false) => {
                    let fg = p.map_lut(lut, hi, sx, sy);
                    cell.set_symbol("▀").set_fg(fg).set_bg(p.background);
                }
                (false, true) => {
                    let fg = p.map_lut(lut, lo, sx, sy);
                    cell.set_symbol("▄").set_fg(fg).set_bg(p.background);
                }
                (true, true) => {
                    let fg = p.map_lut(lut, hi, sx, sy);
                    let bg = p.map_lut(lut, lo, sx, sy);
                    cell.set_symbol("▀").set_fg(fg).set_bg(bg);
                }
            }
        }
    }
}

/// Max-pool normalized attention weights across key range and boost gamma (`powf(0.45)`)
/// so sparse multi-second lookback peaks stand out clearly against diffuse keys.
fn sample_attn(weights: &[f32], col: usize, width: usize) -> f32 {
    if weights.is_empty() || width == 0 {
        return 0.0;
    }
    let lo = (col * weights.len()) / width;
    let hi = (((col + 1) * weights.len()) / width)
        .max(lo + 1)
        .min(weights.len());
    let mut best = 0.0_f32;
    for &v in &weights[lo..hi] {
        if v.is_finite() && v > best {
            best = v;
        }
    }
    best.clamp(0.0, 1.0).powf(0.45)
}
