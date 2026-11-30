//! Dynamic Model.arch Conformer Neural X-Ray (`F2`), KV-Cache Ring, 9-Phase Flame & 3s Slow-Mo.
#![forbid(unsafe_code)]

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Gauge, Paragraph, Wrap};
use ratatui::Frame;
use ultra_engine::prof::PHASE_NAMES;
use ultra_engine::telemetry::LayerStat;

use super::Palette;
use crate::tui::app::App;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EncoderMetric {
    #[default]
    Update,
    Novelty,
    Energy,
}

impl EncoderMetric {
    pub fn next(self) -> Self {
        match self {
            Self::Update => Self::Novelty,
            Self::Novelty => Self::Energy,
            Self::Energy => Self::Update,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Update => "update",
            Self::Novelty => "novelty",
            Self::Energy => "energy",
        }
    }

    fn value(self, s: &LayerStat) -> f32 {
        match self {
            Self::Update => (s.update_ratio / 1.5).clamp(0.0, 1.0),
            Self::Novelty => s.novelty.clamp(0.0, 1.0),
            Self::Energy => (s.rms / 3.0).clamp(0.0, 1.0),
        }
    }
}

/// Render the full Conformer Neural X-Ray view (`F2` at `V3+`).
pub(super) fn draw_xray_view(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
    lut: &[[u8; 3]; 256],
) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(4),
            Constraint::Min(8),
            Constraint::Length(5),
        ])
        .split(area);

    draw_silicon_and_kv(frame, rows[0], app, p);
    draw_conformer_spine(frame, rows[1], app, p, lut);
    draw_phase_flame(frame, rows[2], app, p);
}

fn draw_silicon_and_kv(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(area);

    let a = &app.arch;
    let arch_kind = if a.is_multirate() {
        format!(
            "Multirate Hourglass ({}+{}@12.5Hz+{})",
            a.lower, a.mid, a.fin
        )
    } else if a.n_blocks > 0 {
        format!("Dense Conformer ({} blocks @ 25Hz)", a.n_blocks)
    } else {
        "Waiting for first model chunk…".into()
    };
    let slowmo = app.slowmo_progress();
    let silicon = vec![
        Line::from(vec![
            Span::styled(
                format!(
                    " {} · {} ",
                    if a.isa.is_empty() { "CPU" } else { &a.isa },
                    if a.precision.is_empty() {
                        "INT8"
                    } else {
                        &a.precision
                    }
                ),
                Style::default().fg(p.cyan).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("d={} · {}h · c={} · {}", a.d, a.heads, a.chunk, arch_kind),
                Style::default().fg(p.muted),
            ),
        ]),
        Line::from(vec![
            Span::styled(
                format!(" metric [E]: {} ", app.encoder_metric.label()),
                Style::default().fg(p.lavender),
            ),
            Span::styled(
                if let Some(frac) = slowmo {
                    format!(" · SLOW-MO REPLAY {:.0}% (3.0s)", frac * 100.0)
                } else {
                    " · [x] 3s slow-mo chunk replay".into()
                },
                Style::default().fg(if slowmo.is_some() { p.yellow } else { p.muted }),
            ),
        ]),
    ];
    frame.render_widget(
        Paragraph::new(silicon)
            .block(p.block(" SILICON & TOPOLOGY "))
            .style(p.text()),
        cols[0],
    );

    let kv = app.kv;
    let ratio = if kv.capacity == 0 {
        0.0
    } else {
        (kv.kv_len as f64 / kv.capacity as f64).clamp(0.0, 1.0)
    };
    let kv_block = p.block(" KV-CACHE RING ");
    let inner = kv_block.inner(cols[1]);
    frame.render_widget(kv_block, cols[1]);
    if inner.height >= 1 {
        let label = if kv.mid_capacity > 0 {
            format!(
                "25Hz {}/{} · 12.5Hz {}/{} · {} · t={}",
                kv.kv_len,
                kv.capacity,
                kv.mid_kv_len,
                kv.mid_capacity,
                if kv.kv_int8 { "KV-INT8" } else { "FP32" },
                kv.encoder_frame
            )
        } else {
            format!(
                "{}/{} ({:.2}s) · {} · frame {}",
                kv.kv_len,
                kv.capacity,
                kv.kv_len as f64 * 0.04,
                if kv.kv_int8 { "KV-INT8" } else { "FP32" },
                kv.encoder_frame
            )
        };
        frame.render_widget(
            Gauge::default()
                .ratio(ratio)
                .gauge_style(Style::default().fg(p.lavender).bg(p.background))
                .label(label),
            inner,
        );
    }
}

fn draw_conformer_spine(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
    lut: &[[u8; 3]; 256],
) {
    let title = format!(
        " NEURAL SPINE / {} · ↑/↓ stages · 16-BAND RMS · block µs ",
        app.encoder_metric.label()
    );
    let block = p.block(&title);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 || inner.width < 20 {
        return;
    }

    if app.layer_stats.is_empty() {
        frame.render_widget(
            Paragraph::new(
                "  Waiting for tapped encoder chunk (raise Visuals to V3 X-Ray and speak)…",
            )
            .style(Style::default().fg(p.muted)),
            inner,
        );
        return;
    }

    let total_ns: u64 = app
        .layer_stats
        .iter()
        .map(|s| u64::from(s.block_ns))
        .sum::<u64>()
        .max(1);
    let slowmo_active_stage = app.slowmo_progress().map(|frac| {
        let target_ns = (frac * total_ns as f64) as u64;
        let mut acc = 0_u64;
        for s in &app.layer_stats {
            acc = acc.saturating_add(u64::from(s.block_ns));
            if acc >= target_ns {
                return s.stage_id;
            }
        }
        app.layer_stats.last().map_or(0, |s| s.stage_id)
    });

    const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let n_blocks = app.arch.n_blocks;
    let max_ns = app
        .layer_stats
        .iter()
        .map(|s| s.block_ns)
        .max()
        .unwrap_or(1)
        .max(1);

    let mut lines = Vec::with_capacity(app.layer_stats.len());
    for (row_idx, stat) in app.layer_stats.iter().enumerate() {
        let name = if stat.stage_id == 0 {
            "STEM ".to_owned()
        } else if n_blocks > 0 && stat.stage_id == n_blocks + 1 {
            "LN   ".to_owned()
        } else if n_blocks > 0 && stat.stage_id == n_blocks + 2 {
            "PROJ ".to_owned()
        } else if stat.rate_div == 2 {
            format!("M{:02}½ ", stat.stage_id)
        } else {
            format!("B{:02}  ", stat.stage_id)
        };
        let highlighted = slowmo_active_stage == Some(stat.stage_id);
        let indent = if stat.rate_div == 2 { "  " } else { " " };
        let metric_v = app.encoder_metric.value(stat);
        let name_style = if highlighted {
            Style::default().fg(p.yellow).add_modifier(Modifier::BOLD)
        } else if stat.rate_div == 2 {
            Style::default().fg(p.lavender)
        } else {
            Style::default().fg(p.cyan)
        };

        let mut spans = vec![
            Span::styled(indent, p.text()),
            Span::styled(name, name_style),
        ];

        // 16-band channel micro-heatmap using OKLab LUT.
        for (bi, &val) in stat.bands.iter().enumerate() {
            let idx = ((val.clamp(0.0, 1.0) * 7.0).round() as usize).min(7);
            let col = if highlighted {
                p.yellow
            } else {
                p.map_lut(lut, val, bi as u16, row_idx as u16)
            };
            spans.push(Span::styled(
                BARS[idx].to_string(),
                Style::default().fg(col),
            ));
        }

        // Metric bar (8 cells) + numeric RMS/sparsity/block_us.
        let m_cells = ((metric_v * 8.0).round() as usize).min(8);
        let m_bar = format!(" {}{}", "█".repeat(m_cells), "░".repeat(8 - m_cells));
        spans.push(Span::styled(
            m_bar,
            Style::default().fg(if metric_v > 0.7 { p.magenta } else { p.green }),
        ));

        let us = stat.block_ns as f64 / 1_000.0;
        let t_cells =
            ((f64::from(stat.block_ns) / f64::from(max_ns) * 8.0).round() as usize).min(8);
        spans.push(Span::styled(
            format!(
                " rms {:4.2} sp {:2.0}% {:5.0}µs {}",
                stat.rms,
                stat.sparsity * 100.0,
                us,
                "▪".repeat(t_cells)
            ),
            Style::default().fg(if highlighted { p.yellow } else { p.muted }),
        ));
        lines.push(Line::from(spans));
    }

    let scroll = app
        .xray_scroll
        .min(lines.len().saturating_sub(usize::from(inner.height)) as u16);
    frame.render_widget(
        Paragraph::new(lines).scroll((scroll, 0)).style(p.text()),
        inner,
    );
}

/// 9-Phase `Workspace::profile()` stacked flame bar + itemized percentages.
pub(super) fn draw_phase_flame(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    let block = p.block(" 9-PHASE KERNEL PROFILER (Workspace::profile delta) ");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 || inner.width < 12 {
        return;
    }

    let prof = app.phase_delta;
    let total = prof.total_ns();
    if total == 0 {
        frame.render_widget(
            Paragraph::new("  Profiling active at V3+ — waiting for next decoded chunk…")
                .style(Style::default().fg(p.muted)),
            inner,
        );
        return;
    }

    let colors: [Color; 9] = [
        p.cyan, p.yellow, p.lavender, p.green, p.magenta, p.red, p.cyan, p.yellow, p.muted,
    ];
    let bar_w = usize::from(inner.width).saturating_sub(2);
    let mut bar_spans = vec![Span::raw(" ")];
    let mut used = 0_usize;
    for (i, &ns) in prof.ns.iter().enumerate() {
        let cells = ((ns as f64 / total as f64) * bar_w as f64).round() as usize;
        let cells = cells.min(bar_w.saturating_sub(used));
        if cells > 0 {
            bar_spans.push(Span::styled(
                "█".repeat(cells),
                Style::default().fg(colors[i]),
            ));
            used += cells;
        }
    }
    if used < bar_w {
        bar_spans.push(Span::styled(
            "░".repeat(bar_w - used),
            Style::default().fg(p.border),
        ));
    }

    // Top 4 hottest phases on legend row.
    let mut order: Vec<(usize, u64)> = prof.ns.iter().copied().enumerate().collect();
    order.sort_by_key(|b| std::cmp::Reverse(b.1));
    let mut legend = vec![Span::raw(" ")];
    for (i, ns) in order.into_iter().take(4) {
        if ns == 0 {
            continue;
        }
        let pct = ns as f64 / total as f64 * 100.0;
        let ms = ns as f64 * 1e-6;
        legend.push(Span::styled("■ ", Style::default().fg(colors[i])));
        legend.push(Span::styled(
            format!("{} {:.0}% ({:.1}ms)  ", PHASE_NAMES[i], pct, ms),
            Style::default().fg(p.muted),
        ));
    }

    frame.render_widget(
        Paragraph::new(vec![Line::from(bar_spans), Line::from(legend)])
            .style(p.text())
            .wrap(Wrap { trim: false }),
        inner,
    );
}
