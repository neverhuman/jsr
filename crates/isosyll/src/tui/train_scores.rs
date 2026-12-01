//! State, keyboard/mouse interaction, and playback mic-pause coordination for `F7 Train`
//! `[s]` Issue-Ranked Recordings & Teacher Scores Review.
#![forbid(unsafe_code)]

use std::cell::RefCell;

use crossterm::event::{KeyCode, KeyEvent, MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::Rect;
use ultra_personal::{RecordingReviewRow, TeacherCheckCache, TeacherWorkerStatus, TrainSession};

use crate::audio::playback::ClipPlayer;

/// Echo-guard delay (ms) after closing `[s]` Review or finishing preview before unpausing mic.
const ECHO_GUARD_MS: u64 = 350;
/// Live reload interval (ms) for `teacher_checks.jsonl` and `teacher_worker.status.json`.
const LIVE_RELOAD_MS: u64 = 1000;

/// Filter lens inside `[s]` Recordings Review.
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

/// Clickable regions recorded during the latest render frame for scoped mouse interaction.
#[derive(Debug, Clone, Default)]
pub struct ScoreHitboxes {
    pub rows: Vec<(usize, Rect)>,
    pub btn_preview: Rect,
    pub btn_rerecord: Rect,
    pub btn_withdraw: Rect,
    pub btn_filter: Rect,
    pub btn_close: Rect,
}

/// Action requested by `[s]` Review back to the TUI loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScoreAction {
    None,
    Toast(String),
    PauseMic(bool),
    CloseAndResume(Option<String>),
}

/// Complete modal state for `F7 Train` `[s]` Issue-Ranked Recordings Review.
#[derive(Default)]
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
    pub resume_mic_at_ms: Option<u64>,
    pub hitboxes: RefCell<ScoreHitboxes>,
}

impl TrainScoresState {
    /// Open `[s]` Review, load all active captures + cached teacher scores, and pause the mic.
    pub fn open_view(&mut self, train: &TrainSession, now_ms: u64) -> ScoreAction {
        self.open = true;
        self.selected = 0;
        self.scroll = 0;
        self.resume_mic_at_ms = None;
        self.reload(train, now_ms);
        self.mic_paused_by_review = true;
        ScoreAction::PauseMic(true)
    }

    /// Close `[s]` Review, stop any audio preview, and arm the 350 ms echo-guard mic resume.
    pub fn close_view(&mut self, now_ms: u64, toast: Option<String>) -> ScoreAction {
        self.open = false;
        self.player.stop();
        if self.mic_paused_by_review {
            self.resume_mic_at_ms = Some(now_ms.saturating_add(ECHO_GUARD_MS));
        }
        ScoreAction::CloseAndResume(toast)
    }

    /// Refresh active captures, cached teacher checks, and live worker status from disk.
    pub fn reload(&mut self, train: &TrainSession, now_ms: u64) {
        self.last_reload_ms = now_ms;
        let dir = train.profile_dir();
        let active = train.active_captures().unwrap_or_default();
        let all = match TeacherCheckCache::open(dir) {
            Ok(cache) => cache.ranked_recordings(&active),
            Err(_) => Vec::new(),
        };
        let prev_utt = self.selected_row().map(|r| r.utt_id.clone());
        self.rows = all.into_iter().filter(|r| self.filter.matches(r)).collect();
        self.worker_status = TeacherWorkerStatus::load(dir);

        if let Some(prev) = prev_utt {
            if let Some(idx) = self.rows.iter().position(|r| r.utt_id == prev) {
                self.selected = idx;
            }
        }
        self.clamp_selection();
    }

    pub fn selected_row(&self) -> Option<&RecordingReviewRow> {
        self.rows.get(self.selected)
    }

    pub fn counts_summary(&self) -> (usize, usize, usize) {
        let mut issues = 0usize;
        let mut unscored = 0usize;
        let mut pass = 0usize;
        for r in &self.rows {
            if r.verdict.needs_spot_check() {
                issues += 1;
            } else if !r.is_scored {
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
            if self.scroll > self.selected {
                self.scroll = self.selected;
            }
        }
    }

    pub fn select_delta(&mut self, delta: isize) {
        if self.rows.is_empty() {
            return;
        }
        let max_idx = self.rows.len() - 1;
        self.selected = (self.selected as isize + delta).clamp(0, max_idx as isize) as usize;
    }

    /// Periodic tick: polls clip playback, triggers live reload, and fires echo-guard mic resume.
    /// Returns `(needs_redraw, optional_mic_resume_pause_flag)`.
    pub fn tick(&mut self, train: Option<&TrainSession>, now_ms: u64) -> (bool, Option<bool>) {
        let mut dirty = false;
        let mut pause_cmd = None;
        if self.player.poll_finished() {
            dirty = true;
        }
        if self.open && now_ms.saturating_sub(self.last_reload_ms) >= LIVE_RELOAD_MS {
            if let Some(t) = train {
                self.reload(t, now_ms);
                dirty = true;
            }
        }
        if let Some(at) = self.resume_mic_at_ms {
            if now_ms >= at && !self.open {
                self.resume_mic_at_ms = None;
                self.mic_paused_by_review = false;
                pause_cmd = Some(false);
                dirty = true;
            }
        }
        (dirty, pause_cmd)
    }

    /// Toggle playback of the currently selected clip.
    pub fn toggle_preview(&mut self, train: &TrainSession) -> ScoreAction {
        let Some(row) = self.selected_row().cloned() else {
            return ScoreAction::Toast("No recording selected".into());
        };
        if self.player.playing_utt_id() == Some(row.utt_id.as_str()) {
            self.player.stop();
            return ScoreAction::Toast("Stopped preview".into());
        }
        let wav = train.profile_dir().join(&row.audio_relpath);
        match self.player.play(&row.utt_id, &wav) {
            Ok(()) => {
                ScoreAction::Toast(format!("▶ Playing {} ({:.1}s)", row.utt_id, row.total_sec))
            }
            Err(e) => ScoreAction::Toast(format!("Preview unavailable: {e}")),
        }
    }

    /// Trigger Re-Record: tombstone old clip, restore exact prompt to top of `F7 Train`, close view.
    pub fn trigger_rerecord(&mut self, train: &mut TrainSession, now_ms: u64) -> ScoreAction {
        let Some(row) = self.selected_row().cloned() else {
            return ScoreAction::Toast("No recording selected".into());
        };
        self.player.stop();
        match train.rerecord_capture(&row.utt_id, now_ms) {
            Ok(true) => self.close_view(
                now_ms,
                Some(format!(
                    "● Re-recording '{}' — new take will queue as UNSCORED",
                    row.display_text
                )),
            ),
            Ok(false) => ScoreAction::Toast("Recording not found in active ledger".into()),
            Err(e) => ScoreAction::Toast(format!("Re-record failed: {e}")),
        }
    }

    /// Trigger Withdraw: tombstone clip cleanly and stay in review list.
    pub fn trigger_withdraw(&mut self, train: &mut TrainSession, now_ms: u64) -> ScoreAction {
        let Some(row) = self.selected_row().cloned() else {
            return ScoreAction::Toast("No recording selected".into());
        };
        self.player.stop();
        match train.withdraw_capture(&row.utt_id, "tui_score_review_withdraw", now_ms) {
            Ok(Some(_)) => {
                self.reload(train, now_ms);
                ScoreAction::Toast(format!("✗ Withdrew {}", row.utt_id))
            }
            Ok(None) => ScoreAction::Toast("Recording already withdrawn".into()),
            Err(e) => ScoreAction::Toast(format!("Withdraw failed: {e}")),
        }
    }

    /// Handle keyboard events while `[s]` Recordings Review is open.
    pub fn handle_key(
        &mut self,
        key: KeyEvent,
        train: &mut TrainSession,
        now_ms: u64,
    ) -> ScoreAction {
        match key.code {
            KeyCode::Esc | KeyCode::Char('s') | KeyCode::Char('q') => self.close_view(now_ms, None),
            KeyCode::Up | KeyCode::Char('k') => {
                self.select_delta(-1);
                ScoreAction::None
            }
            KeyCode::Down | KeyCode::Char('j') => {
                self.select_delta(1);
                ScoreAction::None
            }
            KeyCode::PageUp => {
                self.select_delta(-10);
                ScoreAction::None
            }
            KeyCode::PageDown => {
                self.select_delta(10);
                ScoreAction::None
            }
            KeyCode::Home | KeyCode::Char('g') => {
                self.selected = 0;
                ScoreAction::None
            }
            KeyCode::End | KeyCode::Char('G') => {
                if !self.rows.is_empty() {
                    self.selected = self.rows.len() - 1;
                }
                ScoreAction::None
            }
            KeyCode::Char(' ') | KeyCode::Enter | KeyCode::Char('p') => self.toggle_preview(train),
            KeyCode::Char('r') => self.trigger_rerecord(train, now_ms),
            KeyCode::Char('x') | KeyCode::Delete => self.trigger_withdraw(train, now_ms),
            KeyCode::Char('f') => {
                self.filter = self.filter.cycle();
                self.reload(train, now_ms);
                ScoreAction::Toast(format!("Filter → {}", self.filter.label()))
            }
            KeyCode::Char('R') => {
                self.reload(train, now_ms);
                ScoreAction::Toast("Refreshed teacher scores".into())
            }
            _ => ScoreAction::None,
        }
    }

    /// Handle mouse click and scroll wheel events while `[s]` Recordings Review is open.
    pub fn handle_mouse(
        &mut self,
        mouse: MouseEvent,
        train: &mut TrainSession,
        now_ms: u64,
    ) -> ScoreAction {
        let hb = self.hitboxes.borrow().clone();
        let col = mouse.column;
        let row = mouse.row;
        match mouse.kind {
            MouseEventKind::ScrollUp => {
                self.select_delta(-3);
                ScoreAction::None
            }
            MouseEventKind::ScrollDown => {
                self.select_delta(3);
                ScoreAction::None
            }
            MouseEventKind::Down(MouseButton::Left) => {
                if hit(hb.btn_preview, col, row) {
                    return self.toggle_preview(train);
                }
                if hit(hb.btn_rerecord, col, row) {
                    return self.trigger_rerecord(train, now_ms);
                }
                if hit(hb.btn_withdraw, col, row) {
                    return self.trigger_withdraw(train, now_ms);
                }
                if hit(hb.btn_filter, col, row) {
                    self.filter = self.filter.cycle();
                    self.reload(train, now_ms);
                    return ScoreAction::Toast(format!("Filter → {}", self.filter.label()));
                }
                if hit(hb.btn_close, col, row) {
                    return self.close_view(now_ms, None);
                }
                for (idx, rect) in hb.rows {
                    if hit(rect, col, row) {
                        self.selected = idx;
                        return self.toggle_preview(train);
                    }
                }
                ScoreAction::None
            }
            _ => ScoreAction::None,
        }
    }
}

fn hit(rect: Rect, col: u16, row: u16) -> bool {
    rect.width > 0
        && rect.height > 0
        && col >= rect.x
        && col < rect.x.saturating_add(rect.width)
        && row >= rect.y
        && row < rect.y.saturating_add(rect.height)
}

/// Apply a `ScoreAction` to `App`, returning `Some(paused)` when microphone pause state changes.
pub fn apply_score_action(app: &mut super::app::App, action: ScoreAction) -> Option<bool> {
    match action {
        ScoreAction::None => None,
        ScoreAction::Toast(msg) => {
            app.set_toast(msg);
            None
        }
        ScoreAction::PauseMic(paused) => Some(paused),
        ScoreAction::CloseAndResume(toast) => {
            if let Some(msg) = toast {
                app.set_toast(msg);
            }
            None
        }
    }
}

/// Handle a key event while `[s]` Recordings Review is open, returning optional mic pause toggle.
pub fn dispatch_key(app: &mut super::app::App, key: KeyEvent) -> Option<bool> {
    let now = app.now_ms;
    let action = match app.train.as_mut() {
        Some(train) => app.train_scores.handle_key(key, train, now),
        None => app.train_scores.close_view(now, None),
    };
    apply_score_action(app, action)
}

/// Open `[s]` Recordings Review from `F7 Train`, returning optional mic pause toggle.
pub fn open_from_train(app: &mut super::app::App) -> Option<bool> {
    let now = app.now_ms;
    let action = match app.train.as_ref() {
        Some(train) => app.train_scores.open_view(train, now),
        None => ScoreAction::Toast("No training session open".into()),
    };
    apply_score_action(app, action)
}

/// Dispatch a mouse event when `F7 Train` `[s]` Recordings Review is active.
pub fn dispatch_mouse(app: &mut super::app::App, mouse: MouseEvent) -> Option<bool> {
    if !app.train_scores.open {
        return None;
    }
    let now = app.now_ms;
    let action = match app.train.as_mut() {
        Some(train) => app.train_scores.handle_mouse(mouse, train, now),
        None => ScoreAction::None,
    };
    apply_score_action(app, action)
}
