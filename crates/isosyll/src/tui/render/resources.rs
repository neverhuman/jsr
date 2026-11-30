//! Resource panels use bounded, cached display bins and never perform filesystem I/O.

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::symbols::Marker;
use ratatui::text::Line;
use ratatui::widgets::canvas::{Canvas, Line as CanvasLine};
use ratatui::widgets::Paragraph;
use ratatui::Frame;

use super::Palette;
use crate::monitor::{ResourceSnapshot, ResourceView, ENERGY_SCOPE};
use crate::tui::app::App;

const MAX_CHART_BINS: usize = 240;

fn number(value: Option<f64>, precision: usize) -> String {
    value
        .filter(|value| value.is_finite())
        .map_or_else(|| "—".into(), |value| format!("{value:.precision$}"))
}

fn bytes(value: Option<u64>) -> String {
    value.map_or_else(
        || "—".into(),
        |value| format!("{:.0} MiB", value as f64 / 1_048_576.0),
    )
}

pub(super) fn draw_resource_band(frame: &mut Frame<'_>, area: Rect, app: &App, p: Palette) {
    // The live resource band stays visible even while inspecting a saved session.
    let view = &app.resources;
    let latest = view.latest();
    let raw = latest.and_then(|sample| sample.raw.as_ref());
    let cpu = latest.and_then(|sample| sample.cpu_percent);
    let cores = latest.and_then(|sample| sample.core_equivalents);
    let watts = latest
        .filter(|sample| sample.energy_available)
        .and_then(|sample| sample.watts);
    let age = latest.map_or_else(
        || "unavailable".into(),
        |sample| {
            if sample.age_s > 1.5 || sample.raw.is_none() {
                format!("STALE {:.1}s", sample.age_s)
            } else {
                format!("{:.1}s", sample.age_s)
            }
        },
    );
    let energy_age = latest
        .filter(|sample| sample.energy_age_s > 1.5)
        .map_or_else(String::new, |sample| {
            format!(" / energy STALE {:.1}s", sample.energy_age_s)
        });
    let availability = if watts.is_none() && view.totals.joules.is_none() {
        " · unavailable"
    } else {
        ""
    };
    let lines = vec![
        Line::styled(
            format!(
                " {ENERGY_SCOPE} · W {} · J {}{}",
                number(watts, 3),
                number(view.totals.joules, 3),
                availability
            ),
            Style::default().fg(p.cyan),
        ),
        Line::from(format!(
            " CPU {}% · cores {} · RSS {} · CPUs {} · workers {}",
            number(cpu, 1),
            number(cores, 2),
            bytes(raw.and_then(|raw| raw.rss_bytes)),
            raw.and_then(|raw| raw.logical_cpus)
                .map_or_else(|| "—".into(), |value| value.to_string()),
            app.configured_workers,
        )),
        Line::styled(
            format!(
                " ASR {} · measurement age {}{} · gaps {}",
                app.sleep.state.label(),
                age,
                energy_age,
                view.totals.gaps
            ),
            Style::default().fg(
                if latest.is_some_and(|sample| {
                    sample.age_s > 1.5 || sample.energy_age_s > 1.5 || sample.gap
                }) {
                    p.yellow
                } else {
                    p.muted
                },
            ),
        ),
    ];
    frame.render_widget(Paragraph::new(lines).style(p.text()), area);
}

#[derive(Default)]
pub(super) struct ResourceChartCache {
    key: Option<(usize, u64, u64, usize)>,
    watts: Vec<Option<f64>>,
    cpu: Vec<Option<f64>>,
    memory: Vec<Option<f64>>,
    span_s: f64,
    #[cfg(test)]
    builds: usize,
}

impl ResourceChartCache {
    fn refresh(&mut self, view: &ResourceView, selected: usize) {
        let last = view.latest().map_or(0, |sample| sample.elapsed_ns);
        let key = (selected, view.totals.samples, last, view.samples.len());
        if self.key == Some(key) {
            return;
        }
        self.key = Some(key);
        self.watts = bins(view, |sample| {
            sample.energy_available.then_some(sample.watts).flatten()
        });
        self.cpu = bins(view, |sample| sample.cpu_percent);
        self.memory = bins(view, |sample| {
            sample
                .raw
                .as_ref()
                .and_then(|raw| raw.rss_bytes)
                .map(|bytes| bytes as f64 / 1_048_576.0)
        });
        self.span_s = view
            .samples
            .front()
            .zip(view.samples.back())
            .map_or(0.0, |(first, last)| {
                last.elapsed_ns.saturating_sub(first.elapsed_ns) as f64 * 1e-9
            });
        #[cfg(test)]
        {
            self.builds += 1;
        }
    }
}

/// Preserve peaks, and leave any missing interval blank rather than drawing through a gap.
fn bins(view: &ResourceView, value: impl Fn(&ResourceSnapshot) -> Option<f64>) -> Vec<Option<f64>> {
    let count = view.samples.len().min(MAX_CHART_BINS);
    if count == 0 {
        return Vec::new();
    }
    let mut output = vec![None::<f64>; count];
    let mut missing = vec![false; count];
    let first = view.samples.front().map_or(0, |sample| sample.elapsed_ns);
    let span = view
        .samples
        .back()
        .map_or(0, |sample| sample.elapsed_ns.saturating_sub(first));
    for (index, sample) in view.samples.iter().enumerate() {
        let bin = if span == 0 {
            index * count / view.samples.len()
        } else {
            (u128::from(sample.elapsed_ns.saturating_sub(first)) * (count - 1) as u128
                / u128::from(span)) as usize
        }
        .min(count - 1);
        if sample.gap {
            missing[bin] = true;
        }
        match value(sample).filter(|value| value.is_finite() && *value >= 0.0) {
            Some(value) => {
                output[bin] = Some(output[bin].map_or(value, |previous| previous.max(value)))
            }
            None => missing[bin] = true,
        }
    }
    for (value, missing) in output.iter_mut().zip(missing) {
        if missing {
            *value = None;
        }
    }
    output
}

fn chart(
    frame: &mut Frame<'_>,
    area: Rect,
    title: &str,
    values: &[Option<f64>],
    color: Color,
    p: Palette,
) {
    let max = values.iter().flatten().copied().reduce(f64::max);
    let title = max.map_or_else(
        || format!(" {title} · unavailable "),
        |max| format!(" {title} · peak {max:.2} "),
    );
    let canvas = Canvas::default()
        .block(p.block(&title))
        .marker(Marker::Braille)
        .x_bounds([0.0, values.len().max(2) as f64 - 1.0])
        .y_bounds([0.0, max.unwrap_or(1.0).max(0.01) * 1.1])
        .background_color(p.background)
        .paint(|context| {
            for (index, value) in values.iter().enumerate() {
                if let Some(value) = value {
                    let previous = index.checked_sub(1).and_then(|previous| values[previous]);
                    context.draw(&CanvasLine {
                        x1: if previous.is_some() {
                            index.saturating_sub(1) as f64
                        } else {
                            index as f64
                        },
                        y1: previous.unwrap_or(*value),
                        x2: index as f64 + if previous.is_none() { 0.1 } else { 0.0 },
                        y2: *value,
                        color,
                    });
                }
            }
        });
    frame.render_widget(canvas, area);
}

pub(super) fn draw_resource_history(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &App,
    p: Palette,
    cache: &mut ResourceChartCache,
) {
    let view = app.show_resources();
    cache.refresh(view, app.saved_selected);
    let parts = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Length(if area.height >= 24 { 7 } else { 3 }),
            Constraint::Min(3),
        ])
        .split(area);
    let selected = app
        .saved_selected
        .checked_sub(1)
        .and_then(|index| app.saved_sessions.get(index));
    let name = selected.map_or("Current session", |session| session.id.as_str());
    let status = if app.history_loading {
        " · loading…"
    } else if app.saved_selected > 0 {
        " · saved"
    } else {
        " · live"
    };
    frame.render_widget(
        Paragraph::new(format!(
            " {} / {} · {}{} · ←/→ select",
            app.saved_selected + 1,
            app.saved_sessions.len() + 1,
            name,
            status
        ))
        .block(p.block(" RESOURCE HISTORY / m transcript "))
        .style(p.text()),
        parts[0],
    );
    let latest = view.latest();
    let interval = latest
        .and_then(|sample| sample.interval_s.or(sample.cpu_interval_s))
        .map_or_else(|| "—".into(), |value| format!("{value:.2}s"));
    let source = latest
        .and_then(|sample| sample.raw.as_ref())
        .map_or("unavailable", |raw| raw.source.as_str());
    let persistence = if view.persistence_enabled {
        "saving"
    } else {
        "off"
    };
    let s = &app.sleep;
    let (model, accounting) = if app.saved_selected > 0 {
        let activity = latest.map(|sample| &sample.activity);
        match activity {
            Some(a) => {
                let total: u128 = a.state_ns.iter().map(|value| u128::from(*value)).sum();
                let busy = u128::from(a.state_ns[1])
                    + u128::from(a.state_ns[2])
                    + u128::from(a.state_ns[3]);
                let duty = if total == 0 {
                    0.0
                } else {
                    busy as f64 / total as f64 * 100.0
                };
                (
                    format!(
                        " Saved ASR {:?} · buffer {} · wakes {} · duty {:.1}%",
                        a.model_state, a.buffer_samples, a.wakes, duty
                    ),
                    format!(
                        " Captured {} · ASR {} · skipped {} · pending {}",
                        a.captured_samples,
                        a.forwarded_samples,
                        a.skipped_samples,
                        a.pending_samples
                    ),
                )
            }
            None => (
                " Saved ASR unavailable".into(),
                " No saved activity sample".into(),
            ),
        }
    } else {
        (
            format!(
                " Live ASR {} · buffer {}/{} · wakes {} · duty {:.1}%",
                s.state.label(),
                s.journal_samples,
                s.journal_capacity,
                s.wake_count,
                s.duty_cycle * 100.0
            ),
            format!(
                " Captured {} · ASR {} · skipped {} · pending {}",
                s.captured_samples, s.forwarded_samples, s.skipped_samples, s.pending_samples
            ),
        )
    };
    let mut lines = vec![
        Line::from(format!(
            " interval {} · gaps {} · peak RSS {} · history {}",
            interval,
            view.totals.gaps,
            bytes(view.totals.peak_rss_bytes),
            persistence
        )),
        Line::from(model),
        Line::from(accounting),
    ];
    if parts[1].height > 3 {
        lines.extend([
            Line::from(format!(
                " Source {} · displayed {:.0}s · {} samples",
                source,
                cache.span_s,
                view.samples.len()
            )),
            Line::from(format!(
                " CPU total {:.2}s · peak W {} · epoch {}",
                view.totals.cpu_s,
                number(view.totals.peak_watts, 3),
                latest.map_or(0, |sample| sample.epoch)
            )),
            Line::from(format!(
                " Live journal high-water {} · backlog peak {} · Earshot {} / Sentinel {}",
                s.journal_high_water, s.max_backlog_samples, s.earshot_frames, s.sentinel_hops
            )),
            Line::from(" Missing intervals are blank; power covers this app's CPU only."),
        ]);
    }
    frame.render_widget(
        Paragraph::new(lines).style(Style::default().fg(p.muted)),
        parts[1],
    );
    if app.history_loading && app.saved_selected > 0 {
        frame.render_widget(
            Paragraph::new(" Loading saved metrics…")
                .style(Style::default().fg(p.yellow).add_modifier(Modifier::BOLD)),
            parts[2],
        );
        return;
    }
    let charts = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Ratio(1, 3),
            Constraint::Ratio(1, 3),
            Constraint::Ratio(1, 3),
        ])
        .split(parts[2]);
    chart(frame, charts[0], "POWER / W", &cache.watts, p.cyan, p);
    chart(
        frame,
        charts[1],
        "CPU / % of one core",
        &cache.cpu,
        p.magenta,
        p,
    );
    chart(
        frame,
        charts[2],
        "MEMORY / RSS MiB",
        &cache.memory,
        p.green,
        p,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::monitor::ResourceSnapshot;

    #[test]
    fn display_bins_are_bounded_keep_peaks_and_do_not_bridge_missing_intervals() {
        let mut view = ResourceView::default();
        for index in 0..3_600 {
            view.samples.push_back(ResourceSnapshot {
                elapsed_ns: index * 1_000_000_000,
                watts: Some(if index == 12 { 9.0 } else { 1.0 }),
                energy_available: true,
                ..Default::default()
            });
        }
        let mut cache = ResourceChartCache::default();
        cache.refresh(&view, 0);
        assert_eq!(cache.watts.len(), MAX_CHART_BINS);
        assert!(cache.watts.contains(&Some(9.0)));
        cache.refresh(&view, 0);
        assert_eq!(cache.builds, 1);
        view.samples[0].gap = true;
        view.totals.samples += 1;
        cache.refresh(&view, 0);
        assert_eq!(cache.watts[0], None);
        assert_eq!(cache.builds, 2);
        cache.refresh(&view, 1);
        assert_eq!(cache.builds, 3);
    }
}
