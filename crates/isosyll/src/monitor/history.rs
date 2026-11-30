//! Off-render-thread discovery and bounded loading of private metrics histories.

use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::thread::{self, JoinHandle};

use crossbeam_channel::{bounded, Receiver, Sender};

use super::accounting::Accounting;
use super::persistence::{self, Record, SCHEMA};
use super::types::{ResourceSnapshot, ResourceView, SavedSession, HISTORY_LIMIT};

#[derive(Debug, Clone)]
pub enum HistoryRequest {
    List,
    Load(SavedSession),
}

#[derive(Debug)]
pub enum HistoryResult {
    Sessions(Result<Vec<SavedSession>, String>),
    Loaded {
        id: String,
        view: Result<ResourceView, String>,
    },
}

/// Requests and results are bounded; callers use try_send so navigation never blocks UI.
pub struct HistoryLoader {
    pub requests: Sender<HistoryRequest>,
    pub results: Receiver<HistoryResult>,
    handle: Option<JoinHandle<()>>,
    stop: Sender<()>,
}

impl HistoryLoader {
    pub fn start() -> Self {
        Self::with_directory(persistence::metrics_directory())
    }

    fn with_directory(directory: Option<PathBuf>) -> Self {
        let (requests, jobs) = bounded(2);
        let (sender, results) = bounded(2);
        let stale = results.clone();
        let (stop, stopping) = bounded(1);
        let handle = thread::spawn(move || {
            loop {
                let job = crossbeam_channel::select! {
                    recv(stopping) -> _ => break,
                    recv(jobs) -> job => match job { Ok(job) => job, Err(_) => break },
                };
                let result = match job {
                    HistoryRequest::List => HistoryResult::Sessions(
                        directory
                            .as_deref()
                            .map_or_else(|| Err("metrics directory unavailable".into()), list),
                    ),
                    HistoryRequest::Load(session) => {
                        let view = directory.as_deref().map_or_else(
                            || Err("metrics directory unavailable".into()),
                            |dir| load(dir, &session),
                        );
                        HistoryResult::Loaded {
                            id: session.id,
                            view,
                        }
                    }
                };
                // Keep the newest result when navigation temporarily outruns drawing.
                if let Err(crossbeam_channel::TrySendError::Full(result)) = sender.try_send(result)
                {
                    let _ = stale.try_recv();
                    let _ = sender.try_send(result);
                }
            }
        });
        Self {
            requests,
            results,
            handle: Some(handle),
            stop,
        }
    }
}

impl Drop for HistoryLoader {
    fn drop(&mut self) {
        // Explicit stop also works while a caller owns a cloned request sender.
        let _ = self.stop.try_send(());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn managed_files(directory: &Path) -> Result<Vec<PathBuf>, String> {
    if !directory.exists() {
        return Ok(Vec::new());
    }
    let mut files = Vec::new();
    for entry in std::fs::read_dir(directory).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        if persistence::managed_name(&path) && entry.file_type().is_ok_and(|t| t.is_file()) {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

fn list(directory: &Path) -> Result<Vec<SavedSession>, String> {
    let mut sessions = BTreeMap::new();
    for path in managed_files(directory)? {
        if let Ok((id, started_unix_ms)) = persistence::header(&path) {
            sessions.entry(id.clone()).or_insert(SavedSession {
                id,
                started_unix_ms,
                path,
            });
        }
    }
    let mut sessions: Vec<_> = sessions.into_values().collect();
    sessions.sort_by(|a, b| {
        b.started_unix_ms
            .cmp(&a.started_unix_ms)
            .then_with(|| b.id.cmp(&a.id))
    });
    sessions.truncate(512);
    Ok(sessions)
}

/// Pair-compaction retains complete-session chart coverage with bounded memory. Derived
/// rates are averaged; cumulative totals are read from the session summary independently.
#[derive(Default)]
struct Bins {
    rows: VecDeque<(ResourceSnapshot, u64)>,
}

fn mean(a: Option<f64>, an: u64, b: Option<f64>, bn: u64) -> Option<f64> {
    match (a, b) {
        (Some(a), Some(b)) => Some((a * an as f64 + b * bn as f64) / (an + bn) as f64),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

impl Bins {
    fn push(&mut self, snapshot: ResourceSnapshot) {
        if self.rows.len() == HISTORY_LIMIT {
            let mut reduced = VecDeque::with_capacity(HISTORY_LIMIT / 2);
            while let Some((a, an)) = self.rows.pop_front() {
                if let Some((mut b, bn)) = self.rows.pop_front() {
                    b.cpu_percent = mean(a.cpu_percent, an, b.cpu_percent, bn);
                    b.core_equivalents = mean(a.core_equivalents, an, b.core_equivalents, bn);
                    b.watts = mean(a.watts, an, b.watts, bn);
                    b.gap |= a.gap;
                    reduced.push_back((b, an.saturating_add(bn)));
                } else {
                    reduced.push_back((a, an));
                }
            }
            self.rows = reduced;
        }
        self.rows.push_back((snapshot, 1));
    }
}

fn load(directory: &Path, session: &SavedSession) -> Result<ResourceView, String> {
    // Selection is by known ID within the managed directory, never an arbitrary UI path.
    if session.id.is_empty() || !session.id.bytes().all(|b| b.is_ascii_digit() || b == b'-') {
        return Err("invalid metrics session identity".into());
    }
    let mut accounting = Accounting::default();
    let mut bins = Bins::default();
    let mut summary = None;
    let mut found = false;
    let mut parts = Vec::new();
    for path in managed_files(directory)? {
        if !persistence::header(&path).is_ok_and(|(id, _)| id == session.id) {
            continue;
        }
        let mut reader = BufReader::new(File::open(&path).map_err(|e| e.to_string())?);
        let mut part = None;
        while let Some(bytes) = persistence::line(&mut reader).map_err(|e| e.to_string())? {
            let record: Record = serde_json::from_slice(&bytes)
                .map_err(|e| format!("invalid metrics record: {e}"))?;
            match record {
                Record::Session {
                    schema,
                    id,
                    part: number,
                    ..
                } if schema == SCHEMA && id == session.id => {
                    part = Some(number);
                    found = true;
                }
                Record::Sample { snapshot } if part.is_some() => {
                    accounting.sample(
                        snapshot.elapsed_ns,
                        snapshot.unix_ms,
                        snapshot.raw.clone(),
                        snapshot.activity.clone(),
                    );
                    bins.push(*snapshot);
                }
                Record::Summary { totals, .. } if part.is_some() => summary = Some(totals),
                _ => return Err("metrics session header mismatch".into()),
            }
        }
        if let Some(part) = part {
            parts.push(part);
        }
    }
    if !found {
        return Err("saved metrics session is no longer available".into());
    }
    parts.sort_unstable();
    let missing_parts = parts.iter().enumerate().any(|(i, p)| *p != i as u32);
    let mut view = ResourceView {
        samples: bins.rows.into_iter().map(|(s, _)| s).collect(),
        totals: summary.unwrap_or(accounting.view.totals),
        log_path: Some(session.path.clone()),
        ..ResourceView::default()
    };
    if missing_parts {
        view.warning = Some("Some metrics rotations were pruned; chart history has gaps".into());
        view.totals.gaps = view.totals.gaps.saturating_add(1);
    }
    Ok(view)
}

#[cfg(test)]
pub(super) fn load_for_test(
    directory: &Path,
    session: &SavedSession,
) -> Result<ResourceView, String> {
    load(directory, session)
}

#[cfg(test)]
pub(super) fn list_for_test(directory: &Path) -> Result<Vec<SavedSession>, String> {
    list(directory)
}
