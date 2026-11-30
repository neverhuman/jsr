//! One-Hz resource collection, independent of acquisition, inference and rendering.
mod accounting;
mod history;
mod persistence;
mod types;

pub use history::{HistoryLoader, HistoryRequest, HistoryResult};
pub use persistence::metrics_directory;
pub use types::*;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, Receiver, Sender};

use accounting::Accounting;
use persistence::{unix_ms, Persistence};

/// Construct before model loading. Keep alive through worker drain and terminal cleanup;
/// call finish afterwards so both startup and final cleanup are included in accounting.
pub struct Monitor {
    pub notifications: Receiver<()>,
    stop: Sender<()>,
    shared: Arc<Mutex<Accounting>>,
    activity: Arc<Mutex<Activity>>,
    handle: Option<JoinHandle<()>>,
    complete: Arc<AtomicBool>,
}

impl Monitor {
    pub fn start(history_enabled: bool) -> Self {
        let directory = history_enabled.then(metrics_directory).flatten();
        Self::with_collector(history_enabled, directory, Duration::from_secs(1), || {
            ultra_engine::run_info::process_metrics().map(RawCounters::from)
        })
    }

    fn with_collector(
        enabled: bool,
        directory: Option<std::path::PathBuf>,
        interval: Duration,
        mut collect: impl FnMut() -> Option<RawCounters> + Send + 'static,
    ) -> Self {
        let (notify, notifications) = bounded(1);
        let (stop, stopping) = bounded(1);
        let shared = Arc::new(Mutex::new(Accounting::default()));
        let initial_activity = Activity {
            model_state: ModelState::Waking,
            ..Activity::default()
        };
        let activity = Arc::new(Mutex::new(initial_activity.clone()));
        let (state, model) = (Arc::clone(&shared), Arc::clone(&activity));
        let complete = Arc::new(AtomicBool::new(false));
        let outcome = Arc::clone(&complete);
        let start = Instant::now();
        // The initial OS query happens synchronously, before model loading can begin.
        let first = collect();
        let first_ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let first_ms = unix_ms();
        let mut persistence = match (enabled, directory) {
            (false, _) => None,
            (true, Some(directory)) => match Persistence::create(directory) {
                Ok(writer) => Some(writer),
                Err(error) => {
                    if let Ok(mut state) = state.lock() {
                        state.view.warning = Some(format!("Metrics saving disabled: {error}"));
                    }
                    None
                }
            },
            (true, None) => {
                if let Ok(mut state) = state.lock() {
                    state.view.warning =
                        Some("Metrics saving disabled: home directory unavailable".into());
                }
                None
            }
        };
        let initial = {
            let mut state = state.lock().unwrap_or_else(|p| p.into_inner());
            state.view.persistence_enabled = persistence.is_some();
            state.view.log_path = persistence.as_ref().map(|p| p.path.clone());
            state.sample(first_ns, first_ms, first, initial_activity)
        };
        persist_sample(&state, &mut persistence, initial);
        let _ = notify.try_send(());
        let handle = thread::spawn(move || {
            let mut due = start + interval;
            loop {
                let stopping_now = stopping
                    .recv_timeout(due.saturating_duration_since(Instant::now()))
                    .is_ok();
                let elapsed_ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
                let activity = model.lock().map(|v| v.clone()).unwrap_or_default();
                let raw = collect();
                let snapshot = state.lock().unwrap_or_else(|p| p.into_inner()).sample(
                    elapsed_ns,
                    unix_ms(),
                    raw,
                    activity,
                );
                persist_sample(&state, &mut persistence, snapshot);
                let _ = notify.try_send(());
                if stopping_now {
                    if let Some(writer) = &mut persistence {
                        let totals = state
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .view
                            .totals
                            .clone();
                        if let Err(error) = writer.finish(totals, outcome.load(Ordering::Acquire)) {
                            disable(&state, &mut persistence, error);
                        }
                    }
                    break;
                }
                due += interval;
                // A delayed read produces one honest interval, never invented 1Hz samples.
                if due <= Instant::now() {
                    due = Instant::now() + interval;
                }
            }
        });
        Self {
            notifications,
            stop,
            shared,
            activity,
            handle: Some(handle),
            complete,
        }
    }

    pub fn snapshot(&self) -> ResourceView {
        self.shared
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .view
            .clone()
    }

    pub fn set_activity(&self, activity: Activity) {
        if let Ok(mut current) = self.activity.lock() {
            *current = activity;
        }
    }

    pub fn set_complete(&self, complete: bool) {
        self.complete.store(complete, Ordering::Release);
    }

    pub fn finish(&mut self) -> ResourceView {
        if let Some(handle) = self.handle.take() {
            let _ = self.stop.try_send(());
            let _ = handle.join();
        }
        self.snapshot()
    }
}

impl Drop for Monitor {
    fn drop(&mut self) {
        self.finish();
    }
}

fn disable(
    state: &Arc<Mutex<Accounting>>,
    persistence: &mut Option<Persistence>,
    error: std::io::Error,
) {
    *persistence = None;
    let mut state = state.lock().unwrap_or_else(|p| p.into_inner());
    state.view.persistence_enabled = false;
    state.view.warning = Some(format!("Metrics saving disabled: {error}"));
}

fn persist_sample(
    state: &Arc<Mutex<Accounting>>,
    persistence: &mut Option<Persistence>,
    snapshot: ResourceSnapshot,
) {
    if let Some(writer) = persistence {
        if let Err(error) = writer.sample(snapshot) {
            disable(state, persistence, error);
        } else {
            state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .view
                .log_path = Some(writer.path.clone());
        }
    }
}

#[cfg(test)]
mod tests;
