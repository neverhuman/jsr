//! Zero-allocation direct-buffer Half-Block (`▀`) max-pooled spectral waterfall (Scroll & ECG Sweep).
#![forbid(unsafe_code)]

use ratatui::layout::Rect;
use ratatui::Frame;

use super::Palette;
use crate::tui::app::App;
use crate::tui::tiers::VisualTier;

/// Render the spectral waterfall directly into `frame.buffer_mut()` with zero per-cell allocations.
///
/// Uses `▀` (upper half-block: `fg` = upper bin, `bg` = lower bin) for 2× vertical resolution,
/// max-pooling across frequency bins so narrowband speech formants stay sharp.
pub(super) fn draw_waterfall(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
    lut: &[[u8; 3]; 256],
) {
    let sweep = app.effective_sweep();
    let mode_tag = if sweep { "SWEEP" } else { "SCROLL" };
    let title = format!(
        " SPECTRUM / {} · {} · {} ",
        app.colormap.label(),
        mode_tag,
        if app.mel_source_is_engine {
            "80-mel"
        } else {
            "16 kHz FFT"
        }
    );
    let block = p.block(&title);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let width = usize::from(inner.width);
    let height = usize::from(inner.height);
    let vbins = height * 2;
    let total_cols = app.spectrum_rows.len();
    let show_centroid = app.effective_tier() >= VisualTier::V5Cinema && !app.reduced_motion;
    let buf = frame.buffer_mut();

    // Precompute write head column for ECG Sweep mode (2-cell dark cursor gap ahead of head).
    let sweep_head = if width > 0 {
        (app.spectrum_seq as usize) % width
    } else {
        0
    };

    for col_x in 0..width {
        let screen_x = inner.x + col_x as u16;
        let row_opt = if sweep {
            let ahead = (col_x + width - sweep_head) % width;
            if ahead == 1 || ahead == 2 {
                // Dark ECG cursor gap ahead of active write head.
                None
            } else {
                // Map ring column directly to the corresponding spectrum frame.
                let age = (sweep_head + width - col_x) % width;
                total_cols
                    .checked_sub(1 + age)
                    .and_then(|idx| app.spectrum_rows.get(idx))
            }
        } else {
            // Scroll right-to-left: newest column on the right edge.
            let from_right = width - 1 - col_x;
            total_cols
                .checked_sub(1 + from_right)
                .and_then(|idx| app.spectrum_rows.get(idx))
        };

        let Some(bins) = row_opt.filter(|b| !b.is_empty()) else {
            for row_y in 0..height {
                let cell = &mut buf[(screen_x, inner.y + row_y as u16)];
                cell.set_symbol(" ")
                    .set_fg(p.foreground)
                    .set_bg(p.background);
            }
            continue;
        };

        // Optional spectral centroid row index for V5 Cinema peak-hold ridge.
        let centroid_vbin = if show_centroid {
            spectral_centroid_vbin(bins, vbins)
        } else {
            None
        };

        for row_y in 0..height {
            // High frequencies at the top (row_y == 0), low frequencies at bottom.
            let top_v = vbins - 1 - (row_y * 2);
            let bot_v = vbins - 2 - (row_y * 2);
            let mut hi = max_pool_bin(bins, top_v, vbins);
            let mut lo = max_pool_bin(bins, bot_v, vbins);

            if let Some(cv) = centroid_vbin {
                if cv == top_v {
                    hi = hi.max(0.98);
                } else if cv == bot_v {
                    lo = lo.max(0.98);
                }
            }

            let screen_y = inner.y + row_y as u16;
            let cell = &mut buf[(screen_x, screen_y)];
            // Symbol choice depends only on thresholded activity so color & --no-color
            // produce identical plain-text buffers (`mono_text == text`).
            const THRESH: f32 = 0.08;
            match (hi >= THRESH, lo >= THRESH) {
                (false, false) => {
                    cell.set_symbol(" ")
                        .set_fg(p.foreground)
                        .set_bg(p.background);
                }
                (true, false) => {
                    let fg = p.map_lut(lut, hi, screen_x, screen_y);
                    cell.set_symbol("▀").set_fg(fg).set_bg(p.background);
                }
                (false, true) => {
                    let fg = p.map_lut(lut, lo, screen_x, screen_y);
                    cell.set_symbol("▄").set_fg(fg).set_bg(p.background);
                }
                (true, true) => {
                    let fg = p.map_lut(lut, hi, screen_x, screen_y);
                    let bg = p.map_lut(lut, lo, screen_x, screen_y);
                    cell.set_symbol("▀").set_fg(fg).set_bg(bg);
                }
            }
        }
    }

    // In sweep mode, draw a crisp subtle head marker on top cell if non-empty.
    if sweep && total_cols > 0 && height > 0 {
        let head_x = inner.x + sweep_head as u16;
        let cell = &mut buf[(head_x, inner.y)];
        if !p.no_color {
            cell.set_fg(p.cyan);
        }
    }
}

fn max_pool_bin(bins: &[f32], vbin: usize, total_vbins: usize) -> f32 {
    let n = bins.len();
    let lo = (vbin * n) / total_vbins.max(1);
    let hi = (((vbin + 1) * n) / total_vbins.max(1)).max(lo + 1).min(n);
    let mut best = 0.0_f32;
    for &v in &bins[lo..hi] {
        if v.is_finite() && v > best {
            best = v;
        }
    }
    best.clamp(0.0, 1.0)
}

fn spectral_centroid_vbin(bins: &[f32], total_vbins: usize) -> Option<usize> {
    let mut wsum = 0.0_f32;
    let mut sum = 0.0_f32;
    for (i, &v) in bins.iter().enumerate() {
        let v = if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if v > 0.15 {
            wsum += i as f32 * v;
            sum += v;
        }
    }
    if sum <= 0.3 {
        return None;
    }
    let frac = (wsum / sum) / bins.len().max(1) as f32;
    Some(((frac * total_vbins as f32).floor() as usize).min(total_vbins.saturating_sub(1)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_pooling_preserves_narrowband_formant_peaks() {
        let mut bins = vec![0.0_f32; 80];
        bins[41] = 0.95;
        let pooled = max_pool_bin(&bins, 10, 20);
        assert!((pooled - 0.95).abs() < 1e-6);
    }

    #[test]
    fn centroid_returns_none_on_silence_and_valid_bin_on_tone() {
        assert_eq!(spectral_centroid_vbin(&[0.0; 64], 16), None);
        let mut tone = vec![0.0_f32; 64];
        tone[32] = 0.9;
        let c = spectral_centroid_vbin(&tone, 16);
        assert_eq!(c, Some(8));
    }
}
