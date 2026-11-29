//! UI-owned sampling deadlines and bounded measurements of actual monotonic frame timing.

use std::collections::VecDeque;
use std::time::Duration;

use serde_json::{json, Value};

const TIMING_WINDOW: usize = 256;

pub(super) struct VisualTick {
    pub(super) lateness: Duration,
    pub(super) missed: u64,
}

#[derive(Default)]
pub(super) struct VisualClock {
    period: Duration,
    next: Option<Duration>,
}

impl VisualClock {
    /// Starting/resuming a source establishes a fresh phase; packets never reset it.
    pub(super) fn configure(&mut self, running: bool, fps: u64, now: Duration) -> bool {
        let period = Duration::from_nanos(1_000_000_000 / fps.max(1));
        if !running {
            return self.next.take().is_some();
        }
        if self.next.is_none() || self.period != period {
            self.period = period;
            self.next = Some(now.saturating_add(period));
            return true;
        }
        false
    }

    pub(super) fn wait(&self, now: Duration) -> Option<Duration> {
        self.next.map(|next| next.saturating_sub(now))
    }

    /// Sample once when late, advance to the next future deadline, and never catch up in bursts.
    pub(super) fn take_due(&mut self, now: Duration) -> Option<VisualTick> {
        let deadline = self.next?;
        if now < deadline {
            return None;
        }
        let lateness = now.saturating_sub(deadline);
        let missed = lateness.as_nanos() / self.period.as_nanos();
        let advance = self.period.as_nanos() * (missed + 1);
        self.next = Some(deadline.saturating_add(Duration::from_nanos(
            advance.min(u128::from(u64::MAX)) as u64,
        )));
        Some(VisualTick {
            lateness,
            missed: missed.min(u128::from(u64::MAX)) as u64,
        })
    }
}

#[derive(Debug, Default, Clone)]
pub struct UiTimingSnapshot {
    pub periodic_frames: u64,
    pub frame_p50_ms: Option<f64>,
    pub frame_p95_ms: Option<f64>,
    pub frame_max_ms: Option<f64>,
    pub render_p50_ms: Option<f64>,
    pub render_p95_ms: Option<f64>,
    pub sample_lateness_p95_ms: Option<f64>,
    pub missed_ticks: u64,
}

impl UiTimingSnapshot {
    pub(super) fn json(&self) -> Value {
        json!({"recent_window_limit":TIMING_WINDOW,"periodic_frames":self.periodic_frames,
            "frame_interval_p50_ms":self.frame_p50_ms,"frame_interval_p95_ms":self.frame_p95_ms,
            "frame_interval_max_ms":self.frame_max_ms,"render_p50_ms":self.render_p50_ms,
            "render_p95_ms":self.render_p95_ms,"sample_lateness_p95_ms":self.sample_lateness_p95_ms,
            "missed_sample_ticks":self.missed_ticks,"interval_scope":"periodic frames within uninterrupted capture; input-only draws excluded"})
    }
}

pub(super) struct UiTimings {
    previous_periodic_frame: Option<Duration>,
    frame_intervals: VecDeque<f64>,
    renders: VecDeque<f64>,
    lateness: VecDeque<f64>,
    periodic_frames: u64,
    missed_ticks: u64,
}

impl UiTimings {
    pub(super) fn new() -> Self {
        Self {
            previous_periodic_frame: None,
            frame_intervals: VecDeque::with_capacity(TIMING_WINDOW),
            renders: VecDeque::with_capacity(TIMING_WINDOW),
            lateness: VecDeque::with_capacity(TIMING_WINDOW),
            periodic_frames: 0,
            missed_ticks: 0,
        }
    }

    pub(super) fn reset_phase(&mut self) {
        self.previous_periodic_frame = None;
    }

    pub(super) fn sampled(&mut self, tick: VisualTick) {
        append(&mut self.lateness, tick.lateness.as_secs_f64() * 1_000.0);
        self.missed_ticks = self.missed_ticks.saturating_add(tick.missed);
    }

    pub(super) fn drawn(&mut self, start: Duration, end: Duration, periodic: bool) {
        append(
            &mut self.renders,
            end.saturating_sub(start).as_secs_f64() * 1_000.0,
        );
        if periodic {
            if let Some(previous) = self.previous_periodic_frame {
                append(
                    &mut self.frame_intervals,
                    start.saturating_sub(previous).as_secs_f64() * 1_000.0,
                );
            }
            self.previous_periodic_frame = Some(start);
            self.periodic_frames += 1;
        }
    }

    pub(super) fn snapshot(&self) -> UiTimingSnapshot {
        UiTimingSnapshot {
            periodic_frames: self.periodic_frames,
            frame_p50_ms: percentile(&self.frame_intervals, 0.50),
            frame_p95_ms: percentile(&self.frame_intervals, 0.95),
            frame_max_ms: percentile(&self.frame_intervals, 1.0),
            render_p50_ms: percentile(&self.renders, 0.50),
            render_p95_ms: percentile(&self.renders, 0.95),
            sample_lateness_p95_ms: percentile(&self.lateness, 0.95),
            missed_ticks: self.missed_ticks,
        }
    }
}

fn append(values: &mut VecDeque<f64>, value: f64) {
    if values.len() == TIMING_WINDOW {
        values.pop_front();
    }
    values.push_back(value);
}

fn percentile(values: &VecDeque<f64>, quantile: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted: Vec<_> = values.iter().copied().collect();
    sorted.sort_by(f64::total_cmp);
    Some(sorted[((sorted.len() - 1) as f64 * quantile).ceil() as usize])
}

#[cfg(test)]
#[path = "cadence_tests.rs"]
mod tests;
