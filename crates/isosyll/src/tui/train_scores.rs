//! Review state. Source parking and output-drain acknowledgments control every transition.
#![forbid(unsafe_code)]
use crate::audio::playback::{ClipPlayer, PlaybackEvent};
use crossterm::event::{KeyCode, KeyEvent, MouseEvent};
use ratatui::layout::Rect;
use std::cell::RefCell;
use std::collections::VecDeque;
use ultra_personal::{RecordingReviewRow, TeacherCheckCache, TeacherWorkerStatus, TrainSession};
mod actions;
mod transitions;
mod worker;
use worker::{ReviewWorker, Update, Work};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScoreFilter {
    #[default]
    AllIssuesFirst,
    IssuesOnly,
    UnscoredOnly,
}
impl ScoreFilter {
    pub fn cycle(self) -> Self {
        match self {
            Self::AllIssuesFirst => Self::IssuesOnly,
            Self::IssuesOnly => Self::UnscoredOnly,
            Self::UnscoredOnly => Self::AllIssuesFirst,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::AllIssuesFirst => "All (Issues First)",
            Self::IssuesOnly => "Issues Only",
            Self::UnscoredOnly => "Unscored (Queue)",
        }
    }
    pub fn matches(self, row: &RecordingReviewRow) -> bool {
        match self {
            Self::AllIssuesFirst => true,
            Self::IssuesOnly => row.verdict.needs_spot_check(),
            Self::UnscoredOnly => !row.is_scored,
        }
    }
}
#[derive(Debug, Clone, Default)]
pub struct ScoreHitboxes {
    pub rows: Vec<(usize, Rect)>,
    pub btn_preview: Rect,
    pub btn_rerecord: Rect,
    pub btn_withdraw: Rect,
    pub btn_filter: Rect,
    pub btn_close: Rect,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReviewRequest {
    Park { token: u64 },
    ResumeReady { token: u64, record: bool },
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScoreAction {
    None,
    Toast(String),
}
pub struct TrainScoresState {
    pub open: bool,
    pub filter: ScoreFilter,
    pub rows: Vec<RecordingReviewRow>,
    pub selected: usize,
    pub scroll: usize,
    pub worker_status: Option<TeacherWorkerStatus>,
    pub player: ClipPlayer,
    pub last_reload_ms: u64,
    pub mic_paused_by_review: bool,
    pub hitboxes: RefCell<ScoreHitboxes>,
    pub phase: String,
    pub error: Option<String>,
    token: u64,
    holding: bool,
    parked: bool,
    requests: VecDeque<ReviewRequest>,
    worker: ReviewWorker,
    all_rows: Vec<RecordingReviewRow>,
    pending_resume: Option<(u64, bool)>,
    resume_when_parked: Option<bool>,
    returned: Option<Box<TrainSession>>,
    returning: bool,
    resume_retry_ready: bool,
    stop_retry: bool,
    output_drained: bool,
    mutation_pending: bool,
}
impl Default for TrainScoresState {
    fn default() -> Self {
        Self::with_player(ClipPlayer::default())
    }
}
impl TrainScoresState {
    pub(crate) fn with_player(player: ClipPlayer) -> Self {
        let worker = ReviewWorker::new(player.handle());
        Self {
            open: false,
            filter: ScoreFilter::default(),
            rows: Vec::new(),
            selected: 0,
            scroll: 0,
            worker_status: None,
            player,
            last_reload_ms: 0,
            mic_paused_by_review: false,
            hitboxes: RefCell::default(),
            phase: "Record".into(),
            error: None,
            token: 0,
            holding: false,
            parked: false,
            requests: VecDeque::new(),
            worker,
            all_rows: Vec::new(),
            pending_resume: None,
            resume_when_parked: None,
            returned: None,
            returning: false,
            resume_retry_ready: false,
            stop_retry: false,
            output_drained: false,
            mutation_pending: false,
        }
    }
    pub fn take_request(&mut self) -> Option<ReviewRequest> {
        self.requests.pop_front()
    }
    pub fn is_holding_input(&self) -> bool {
        self.holding
    }
    fn input_transition_pending(&self) -> bool {
        self.pending_resume.is_some()
            || self.returning
            || self.resume_when_parked.is_some()
            || self.mutation_pending
            || self.stop_retry
    }
    pub fn take_returned_session(&mut self) -> Option<TrainSession> {
        self.returned.take().map(|session| *session)
    }
    pub fn update_parking(&mut self, pending_count: usize, remaining_ms: u64) {
        if self.holding && !self.parked {
            self.phase = format!(
                "Finishing {pending_count} recording(s) · Undo {:.1}s · u undo",
                remaining_ms as f64 / 1000.0
            );
        }
    }
    pub fn park_failed(&mut self, token: u64, reason: impl Into<String>) {
        if token == self.token && self.holding {
            self.error = Some(reason.into());
            self.resume_retry_ready = self.returning && self.pending_resume.is_none();
            self.phase = if self.resume_retry_ready {
                "Input resume failed · c retry Record · p retry Dictation"
            } else {
                "Input transition failed · playback disabled"
            }
            .into();
        }
    }
    /// The integrator calls this only after its acknowledged fresh source epoch/fence transition.
    pub fn ack_source_resumed(&mut self, token: u64) {
        if self.token == token {
            self.holding = false;
            self.parked = false;
            self.mic_paused_by_review = false;
            self.returning = false;
            self.resume_retry_ready = false;
            self.phase = "Record".into();
        }
    }
    pub fn open_view(&mut self, _train: &TrainSession, now_ms: u64) -> ScoreAction {
        self.open = true;
        self.selected = 0;
        self.scroll = 0;
        self.last_reload_ms = now_ms;
        if !self.holding {
            self.token = self.token.checked_add(1).expect("review token exhausted");
            self.holding = true;
            self.parked = false;
            self.phase = "Finishing recording and Undo windows".into();
            self.error = None;
            self.requests
                .push_back(ReviewRequest::Park { token: self.token });
        }
        ScoreAction::None
    }
    pub fn close_view(&mut self, _now_ms: u64, toast: Option<String>) -> ScoreAction {
        self.open = false;
        // An explicit c/p transition already owns its stop generation. Navigation
        // must not replace it and strand the matching output-drain acknowledgment.
        if self.pending_resume.is_some()
            || self.returning
            || self.resume_when_parked.is_some()
            || self.mutation_pending
            || self.stop_retry
        {
            return toast.map_or(ScoreAction::None, ScoreAction::Toast);
        }
        self.stop_output();
        self.phase = "Input parked · c record · p dictation".into();
        toast.map_or(ScoreAction::None, ScoreAction::Toast)
    }
    fn publish_rows(
        &mut self,
        result: Result<(Vec<RecordingReviewRow>, Option<TeacherWorkerStatus>), String>,
    ) {
        match result {
            Ok((rows, status)) => {
                self.all_rows = rows;
                self.worker_status = status;
                self.refilter();
            }
            Err(error) => self.error = Some(error),
        }
    }
    fn refilter(&mut self) {
        let selected = self.selected_row().map(|row| row.utt_id.clone());
        self.rows = self
            .all_rows
            .iter()
            .filter(|row| self.filter.matches(row))
            .cloned()
            .collect();
        if let Some(id) = selected {
            if let Some(index) = self.rows.iter().position(|row| row.utt_id == id) {
                self.selected = index;
            }
        }
        self.clamp_selection();
    }
    fn refresh(&mut self, now_ms: u64) {
        self.last_reload_ms = now_ms;
        if self.parked && !self.input_transition_pending() {
            self.send_work(Work::Refresh(self.token));
        }
    }
    pub fn tick(&mut self, _train: Option<&TrainSession>, now_ms: u64) -> (bool, Option<bool>) {
        let mut dirty = false;
        while let Ok(event) = self.worker.events.try_recv() {
            dirty = true;
            match event {
                Update::Parked { token, result } if token == self.token => {
                    self.parked = true;
                    self.mic_paused_by_review = true;
                    self.phase = "Input parked · Enter play · c record · p dictation".into();
                    self.error = None;
                    self.publish_rows(result);
                }
                Update::Rows { token, result } if token == self.token => self.publish_rows(result),
                Update::Notice {
                    token,
                    message,
                    failed,
                } if token == self.token => {
                    if failed {
                        self.error = Some(message);
                    } else {
                        self.phase = message;
                        self.error = None;
                    }
                }
                Update::MutationDone {
                    token,
                    message,
                    failed,
                } if token == self.token => {
                    self.mutation_pending = false;
                    if failed {
                        self.error = Some(message);
                    } else {
                        self.phase = message;
                        self.error = None;
                    }
                }
                Update::Returned { token, session } if token == self.token => {
                    self.returned = Some(session);
                    self.phase = "Waiting for fresh input epoch".into();
                    if let Some((_, record)) = self.pending_resume.take() {
                        self.requests
                            .push_back(ReviewRequest::ResumeReady { token, record });
                    }
                }
                _ => {}
            }
        }
        while let Some(event) = self.player.poll_event() {
            dirty = true;
            match event {
                PlaybackEvent::Failed { token, message } if token == self.token => {
                    self.error = Some(message)
                }
                PlaybackEvent::Drained { token, generation }
                    if token == self.token
                        && self
                            .pending_resume
                            .is_some_and(|(expected, _)| expected == generation)
                        && !self.returning =>
                {
                    self.output_drained = true;
                }
                _ => {}
            }
        }
        self.retry_commands();
        if self.open && self.parked && now_ms.saturating_sub(self.last_reload_ms) >= 1000 {
            self.refresh(now_ms);
        }
        (dirty, None)
    }
    pub fn selected_row(&self) -> Option<&RecordingReviewRow> {
        self.rows.get(self.selected)
    }
    pub fn counts_summary(&self) -> (usize, usize, usize) {
        let (mut issues, mut unscored, mut pass) = (0, 0, 0);
        for row in &self.rows {
            if row.verdict.needs_spot_check() {
                issues += 1;
            } else if !row.is_scored {
                unscored += 1;
            } else {
                pass += 1;
            }
        }
        (issues, unscored, pass)
    }
    pub fn clamp_selection(&mut self) {
        if self.rows.is_empty() {
            self.selected = 0;
            self.scroll = 0;
        } else {
            self.selected = self.selected.min(self.rows.len() - 1);
            self.scroll = self.scroll.min(self.selected);
        }
    }
    pub fn select_delta(&mut self, delta: isize) {
        if !self.input_transition_pending() && !self.rows.is_empty() {
            self.stop_output();
            self.selected =
                (self.selected as isize + delta).clamp(0, self.rows.len() as isize - 1) as usize;
        }
    }
    pub fn captures_key(key: KeyEvent) -> bool {
        !matches!(
            key.code,
            KeyCode::Tab | KeyCode::BackTab | KeyCode::Char('R')
        )
    }
}
pub fn apply_score_action(app: &mut super::app::App, action: ScoreAction) -> Option<bool> {
    if let ScoreAction::Toast(message) = action {
        app.set_toast(message);
    }
    None
}
pub fn dispatch_key(app: &mut super::app::App, key: KeyEvent) -> Option<bool> {
    let action = app.train_scores.key(key, app.now_ms);
    apply_score_action(app, action)
}
pub fn open_from_train(app: &mut super::app::App) -> Option<bool> {
    let action = if app.train_scores.holding {
        app.train_scores.open = true;
        ScoreAction::None
    } else if let Some(train) = app.train.as_ref() {
        app.train_scores.open_view(train, app.now_ms)
    } else {
        ScoreAction::Toast("No training session open".into())
    };
    apply_score_action(app, action)
}
pub fn dispatch_mouse(app: &mut super::app::App, mouse: MouseEvent) -> Option<bool> {
    let action = app.train_scores.mouse(mouse, app.now_ms);
    apply_score_action(app, action)
}
#[cfg(test)]
mod tests;

#[cfg(test)]
mod backpressure_tests;
