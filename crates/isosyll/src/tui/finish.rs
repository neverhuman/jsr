//! Ordered session finalization; terminal restoration follows worker cancellation and diagnostics.
use super::app::App;
use super::cadence::UiTimings;
use super::loop_tick::complete_diagnostic_json;
use super::output::diagnostic;
use super::resource_state::activity;
use super::session::{Control, OrderedFinals};
use super::terminal::TerminalGuard;
use super::workers::Workers;
use crate::monitor::{Monitor, ENERGY_SCOPE};
use serde_json::json;
use std::fs::File;
use std::sync::atomic::Ordering;
use std::time::Duration;

pub(super) const DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

pub(super) struct Finalization<'a> {
    pub app: &'a mut App,
    pub diagnostics: &'a mut Option<File>,
    pub monitor: Monitor,
    pub terminal: TerminalGuard,
    pub workers: Workers,
    pub ui_timings: UiTimings,
    pub ordered: OrderedFinals,
    pub fft_analyses: u64,
}

impl Finalization<'_> {
    pub fn finish(
        self,
        mut result: Result<bool, String>,
        mut failure: Option<String>,
    ) -> Result<bool, String> {
        let Self {
            app,
            diagnostics,
            mut monitor,
            terminal,
            workers,
            ui_timings,
            ordered,
            fft_analyses,
        } = self;
        let start = workers.start;
        if result.as_ref().is_ok_and(|ok| *ok) {
            if let Err(error) = app.finish_training(start.elapsed().as_millis() as u64) {
                result = Err(error);
            }
        } else {
            app.cancel_training();
        }
        if let Err(error) = &result {
            failure.get_or_insert_with(|| error.clone());
        }
        // Every error path also cancels acquisition; no source survives terminal cleanup.
        workers.cancel.store(true, Ordering::Release);
        if !result.as_ref().is_ok_and(|ok| *ok) {
            app.mark_all_incomplete("session incomplete");
        }
        let _ = workers.control_tx.try_send(Control::Cancel);
        app.live_learn.shutdown();
        let stats = workers.visual.lock().map(|v| v.clone()).unwrap_or_default();
        app.metrics.ui_timing = ui_timings.snapshot();
        diagnostic(
            diagnostics,
            complete_diagnostic_json(
                &stats,
                result.as_ref().is_ok_and(|v| *v),
                &failure,
                workers.outstanding.load(Ordering::Acquire),
                &ordered,
                app,
                fft_analyses,
            ),
        )?;
        if workers.source_thread.is_finished() {
            let _ = workers.source_thread.join();
        }
        if workers.final_thread.is_finished() {
            let _ = workers.final_thread.join();
        }
        drop(terminal);
        monitor.set_activity(activity(&stats.sleep, stats.samples_16k));
        monitor.set_complete(result.as_ref().is_ok_and(|v| *v));
        let resources = monitor.finish();
        diagnostic(
            diagnostics,
            json!({"kind":"resource_complete","energy_scope":ENERGY_SCOPE,"resources":resources}),
        )?;
        match result {
            Ok(false) => Err(failure.unwrap_or_else(|| "session incomplete".into())),
            other => other,
        }
    }
}
