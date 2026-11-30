//! Fixed resource-log metadata, independent of transcript and audio.

pub(super) fn activity(
    stats: &crate::sleep::SleepStats,
    captured_samples: u64,
) -> crate::monitor::Activity {
    use crate::monitor::{Activity, ModelState, WakeReason};
    use crate::sleep::{ModelState as S, WakeReason as W};
    let stats = stats.refreshed();
    let state_ns = stats
        .state_durations_ms
        .map(|ms| ms.saturating_mul(1_000_000));
    Activity {
        model_state: match stats.state {
            S::Sleeping => ModelState::Sleeping,
            S::Waking => ModelState::Waking,
            S::Active => ModelState::Active,
            S::Draining => ModelState::Draining,
            S::Failed => ModelState::Failed,
        },
        captured_samples,
        unrouted_samples: captured_samples.saturating_sub(stats.captured_samples),
        forwarded_samples: stats.forwarded_samples,
        skipped_samples: stats.skipped_samples,
        pending_samples: stats.pending_samples,
        buffer_samples: stats.journal_samples as u64,
        buffer_high_water: stats.journal_high_water as u64,
        wakes: stats.wake_count,
        detector_frames: stats.earshot_frames + stats.sentinel_hops,
        active_ns: state_ns[1]
            .saturating_add(state_ns[2])
            .saturating_add(state_ns[3]),
        sleeping_ns: state_ns[0],
        state_ns,
        last_wake_reason: stats.last_wake_reason.map(|reason| match reason {
            W::Earshot => WakeReason::Earshot,
            W::Sentinel => WakeReason::Sentinel,
            W::Both => WakeReason::Both,
            W::StartupAudible => WakeReason::StartupAudible,
            W::EofAudible => WakeReason::EofAudible,
            W::DetectorFailure => WakeReason::DetectorFailure,
        }),
    }
}

pub(super) fn sleep_detail(stats: &crate::sleep::SleepStats) -> serde_json::Value {
    serde_json::json!({
        "required_backlog_samples":stats.required_backlog_samples,
        "padded_earshot_samples":stats.padded_earshot_samples,
        "padded_sentinel_samples":stats.padded_sentinel_samples,
        "wake_records":stats.wake_records.iter().map(|record| serde_json::json!({
            "source_sample":record.source_sample,"reason":record.reason.label(),
            "detector_to_first_forward_ms":record.detector_to_first_forward_ms,
            "capture_samples_at_first_forward":record.capture_samples_at_first_forward
        })).collect::<Vec<_>>()
    })
}

pub(super) fn select_history(
    app: &mut super::app::App,
    loader: &crate::monitor::HistoryLoader,
    delta: i32,
) {
    let previous = app.saved_selected;
    app.select_resource_session(delta);
    if app.saved_selected != previous && app.saved_selected > 0 {
        if let Some(saved) = app.saved_sessions.get(app.saved_selected - 1).cloned() {
            app.history_loading = true;
            if loader
                .requests
                .try_send(crate::monitor::HistoryRequest::Load(saved))
                .is_err()
            {
                app.history_loading = false;
                app.apply(super::app::UiEvent::Warning(
                    "History loader busy; retry selection".into(),
                ));
            }
        }
    }
}

pub(super) fn history_result(
    app: &mut super::app::App,
    result: Result<crate::monitor::HistoryResult, crossbeam_channel::RecvError>,
) {
    use super::app::UiEvent;
    use crate::monitor::HistoryResult;
    match result {
        Ok(HistoryResult::Sessions(Ok(sessions))) => app.set_saved_sessions(sessions),
        Ok(HistoryResult::Sessions(Err(reason))) => {
            app.apply(UiEvent::Warning(reason));
        }
        Ok(HistoryResult::Loaded { id, view }) => {
            if app.saved_selected > 0
                && app
                    .saved_sessions
                    .get(app.saved_selected - 1)
                    .is_some_and(|s| s.id == id)
            {
                app.history_loading = false;
                match view {
                    Ok(view) => app.saved_resources = Some(view),
                    Err(reason) => {
                        app.saved_resources = None;
                        app.apply(UiEvent::Warning(reason));
                    }
                }
            }
        }
        Err(_) => {
            app.history_loading = false;
        }
    }
}

pub(super) fn percentile(values: &std::collections::VecDeque<f64>, fraction: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted: Vec<f64> = values.iter().copied().collect();
    sorted.sort_by(f64::total_cmp);
    Some(sorted[((sorted.len() - 1) as f64 * fraction).ceil() as usize])
}

/// A frozen view keeps one coherent snapshot; collection is never gated here.
pub(super) fn apply_resource(
    app: &mut super::app::App,
    resource: &crate::monitor::ResourceView,
    sleep: crate::sleep::SleepStats,
    timing: super::cadence::UiTimingSnapshot,
) -> bool {
    if app.frozen {
        return false;
    }
    let latest = resource.latest();
    let raw = latest.and_then(|sample| sample.raw.as_ref());
    app.metrics.process_cpu_percent = latest.and_then(|sample| sample.cpu_percent);
    app.metrics.rss_bytes = raw.and_then(|raw| raw.rss_bytes);
    app.metrics.package_idle_wakeups = raw.and_then(|raw| raw.package_idle_wakeups);
    app.metrics.interrupt_wakeups = raw.and_then(|raw| raw.interrupt_wakeups);
    app.metrics.ui_timing = timing;
    app.resources = resource.clone();
    app.sleep = sleep;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::monitor::{RawCounters, ResourceSnapshot, ResourceView};
    use crate::sleep::{ModelState, SleepStats};
    use crate::tui::{app::App, scheduler::PowerMode};

    #[test]
    fn freeze_preserves_coherent_resources_and_resume_publishes_latest() {
        let mut app = App::new(
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            PowerMode::Auto,
            false,
        );
        let view = |elapsed_ns, cpu, rss| ResourceView {
            samples: [ResourceSnapshot {
                elapsed_ns,
                cpu_percent: Some(cpu),
                raw: Some(RawCounters {
                    rss_bytes: Some(rss),
                    ..Default::default()
                }),
                ..Default::default()
            }]
            .into(),
            ..Default::default()
        };
        assert!(apply_resource(
            &mut app,
            &view(1, 100.0, 100),
            SleepStats {
                state: ModelState::Active,
                ..Default::default()
            },
            Default::default()
        ));
        app.frozen = true;
        assert!(!apply_resource(
            &mut app,
            &view(2, 200.0, 200),
            SleepStats::default(),
            Default::default()
        ));
        assert_eq!(app.resources.latest().expect("snapshot").elapsed_ns, 1);
        assert_eq!(app.metrics.process_cpu_percent, Some(100.0));
        assert_eq!(app.metrics.rss_bytes, Some(100));
        assert_eq!(app.sleep.state, ModelState::Active);
        app.frozen = false;
        assert!(apply_resource(
            &mut app,
            &view(2, 200.0, 200),
            SleepStats::default(),
            Default::default()
        ));
        assert_eq!(app.resources.latest().expect("snapshot").elapsed_ns, 2);
        assert_eq!(app.metrics.process_cpu_percent, Some(200.0));
        assert_eq!(app.metrics.rss_bytes, Some(200));
        assert_eq!(app.sleep.state, ModelState::Sleeping);
    }
}
