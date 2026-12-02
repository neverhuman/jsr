//! Acknowledged source transitions and parked TrainSession ownership for Review.
use crossbeam_channel::{Sender, TrySendError};
use std::sync::atomic::Ordering;
use ultra_personal::TrainSession;

use super::app::App;
use super::session::{Control, TapControl};
use super::tiers::ViewMode;
use super::train_scores::ReviewRequest;

#[derive(Clone, Copy)]
struct Parking {
    token: u64,
    sent: bool,
    acknowledged: bool,
    transferred: bool,
    returned: bool,
    failed: bool,
}

#[derive(Clone, Copy)]
struct Resuming {
    token: u64,
    record: bool,
    sent: bool,
}

#[derive(Default)]
pub(super) struct ReviewCoordinator {
    parking: Option<Parking>,
    resuming: Option<Resuming>,
    retained_return: Option<TrainSession>,
    extra_returns: Vec<TrainSession>,
    progress: Option<(usize, u64)>,
}

impl ReviewCoordinator {
    /// Used by graceful shutdown: do not drop the parked session's pending PCM.
    pub(super) fn session_owned_elsewhere(&self) -> bool {
        self.parking
            .is_some_and(|park| park.transferred && !park.returned)
    }

    pub(super) fn parked(&mut self, token: u64) {
        if let Some(park) = self.parking.as_mut() {
            if park.token == token && park.sent && !park.failed {
                park.acknowledged = true;
            }
        }
    }

    pub(super) fn resumed(&mut self, app: &mut App, token: u64) -> bool {
        let Some(resume) = self.resuming else {
            return false;
        };
        if resume.token != token || !resume.sent {
            return false;
        }
        let record = resume.record && app.train_error.is_none() && app.train.is_some();
        app.train_requested = record;
        // Navigate while the hold is still set, so App::set_view cannot cancel
        // or drop the returned session when ordinary dictation resumes.
        app.set_view(if record {
            ViewMode::Train
        } else {
            ViewMode::Cockpit
        });
        app.train_scores.ack_source_resumed(token);
        app.voice.fence_input_epoch();
        app.voice.held_in_train = record;
        self.parking = None;
        self.resuming = None;
        self.progress = None;
        true
    }

    pub(super) fn resume_failed(&mut self, app: &mut App, token: u64, reason: impl Into<String>) {
        let known = self.parking.is_some_and(|park| park.token == token);
        if !known {
            return;
        }
        if self.resuming.is_some_and(|resume| resume.token == token) {
            self.resuming = None;
        } else if let Some(park) = self.parking.as_mut() {
            // A source park failure is also delivered by ResumeFailed. Its
            // missing barrier must never turn into permission to play.
            if !park.transferred {
                park.failed = true;
            }
        }
        app.train_requested = false;
        app.train_scores.park_failed(token, reason);
    }

    pub(super) fn tick(
        &mut self,
        app: &mut App,
        tap: &TapControl,
        controls: &Sender<Control>,
        pending_inputs_empty: bool,
        quitting: bool,
        now: u64,
    ) -> Result<bool, String> {
        let (mut dirty, _) = app.train_scores.tick(None, now);
        if quitting && self.session_owned_elsewhere() {
            // Return follows output drain/tail, but quitting never reopens input.
            app.train_scores.request_resume(false);
        }
        for _ in 0..16 {
            let Some(request) = app.train_scores.take_request() else {
                break;
            };
            dirty = true;
            match request {
                ReviewRequest::Park { token } => {
                    if self.parking.is_none() {
                        if let Some(train) = app.train.as_mut() {
                            train.begin_drain();
                        }
                        self.parking = Some(Parking {
                            token,
                            sent: false,
                            acknowledged: false,
                            transferred: false,
                            returned: false,
                            failed: false,
                        });
                    } else if self.parking.is_none_or(|park| park.token != token) {
                        app.train_scores
                            .park_failed(token, "Previous input transition is unfinished");
                    }
                }
                ReviewRequest::ResumeReady { token, record } => {
                    self.prepare_resume(app, token, record, quitting);
                }
            }
        }
        if app.train_scores.is_holding_input() {
            tap.train_active.store(false, Ordering::Release);
            tap.voice_armed.store(false, Ordering::Release);
            tap.training
                .lock()
                .map_err(|_| "training bridge poisoned")?
                .begin_drain();
            app.voice.held_in_train = true;
        }
        dirty |= self.send_controls(app, controls, quitting);
        if let Some(park) = self
            .parking
            .filter(|park| !park.transferred && !park.failed)
        {
            if pending_inputs_empty && app.train_error.is_none() {
                dirty |= app.tick_training_commits(now);
            }
            let pending = app
                .train
                .as_ref()
                .map_or(0, |train| train.pending_saves().len());
            let remaining = app.train.as_ref().map_or(0, |train| {
                train
                    .pending_saves()
                    .iter()
                    .map(|take| take.commit_deadline_ms.saturating_sub(now))
                    .max()
                    .unwrap_or(0)
            });
            let progress = (pending, remaining.div_ceil(100));
            if self.progress != Some(progress) {
                self.progress = Some(progress);
                app.train_scores.update_parking(pending, remaining);
                dirty = true;
            }
            let saves_finished = pending == 0 || app.train_error.is_some();
            if park.acknowledged && pending_inputs_empty && saves_finished {
                if let Some(session) = app.train.take() {
                    match app.train_scores.accept_parked(park.token, session) {
                        Ok(()) => {
                            self.parking.as_mut().expect("current park").transferred = true;
                            dirty = true;
                        }
                        Err(session) => {
                            app.train = Some(*session);
                            // A bounded handoff queue may be busy. Keep the same
                            // session/lease in App and retry without a new source park.
                            dirty = true;
                        }
                    }
                } else {
                    self.parking.as_mut().expect("current park").failed = true;
                    app.train_scores
                        .park_failed(park.token, "Recording session is unavailable");
                }
            }
        }
        Ok(dirty)
    }

    fn prepare_resume(&mut self, app: &mut App, token: u64, record: bool, quitting: bool) {
        if !self
            .parking
            .is_some_and(|park| park.token == token && park.transferred)
        {
            return;
        }
        if let Some(session) = app.train_scores.take_returned_session() {
            if self.retained_return.is_none() {
                self.retained_return = Some(session);
            } else {
                self.extra_returns.push(session);
                // The worker returns exactly once; retain unexpected extra ownership.
                app.train_scores
                    .park_failed(token, "Duplicate parked session return");
                return;
            }
        }
        if app.train.is_none() {
            app.train = self.retained_return.take();
        }
        if self.retained_return.is_some() || app.train.is_none() {
            app.train_scores
                .park_failed(token, "Returned recording state could not be restored");
            return;
        }
        self.parking.as_mut().expect("current park").returned = true;
        app.train_requested = false;
        if record && app.train_error.is_some() {
            app.train_scores.park_failed(
                token,
                "Recording remains paused after a storage error; p resumes dictation",
            );
            return;
        }
        if app.train_error.is_none() {
            app.train
                .as_mut()
                .expect("restored session")
                .resume_recording();
        }
        if !quitting {
            self.resuming = Some(Resuming {
                token,
                record,
                sent: false,
            });
        }
    }

    fn send_controls(&mut self, app: &mut App, controls: &Sender<Control>, quitting: bool) -> bool {
        let mut changed = false;
        if let Some(park) = self.parking.filter(|park| !park.sent && !park.failed) {
            match controls.try_send(Control::Park(park.token)) {
                Ok(()) => {
                    self.parking.as_mut().expect("current park").sent = true;
                    changed = true;
                }
                Err(TrySendError::Full(_)) => {}
                Err(TrySendError::Disconnected(_)) => {
                    self.parking.as_mut().expect("current park").failed = true;
                    app.train_scores.park_failed(
                        park.token,
                        "Input control channel closed; playback disabled",
                    );
                    changed = true;
                }
            }
        }
        if let Some(resume) = self.resuming.filter(|resume| !resume.sent && !quitting) {
            match controls.try_send(Control::Resume(resume.token)) {
                Ok(()) => {
                    self.resuming.as_mut().expect("current resume").sent = true;
                    changed = true;
                }
                Err(TrySendError::Full(_)) => {}
                Err(TrySendError::Disconnected(_)) => {
                    self.resume_failed(
                        app,
                        resume.token,
                        "Input control channel closed; session retained",
                    );
                    changed = true;
                }
            }
        }
        changed
    }
}

#[cfg(test)]
#[path = "review_runtime_tests.rs"]
mod tests;
