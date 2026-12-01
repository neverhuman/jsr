use super::*;
use crossterm::event::{MouseButton, MouseEventKind};
impl TrainScoresState {
    fn preview(&mut self) -> ScoreAction {
        if !self.parked || self.input_transition_pending() {
            return ScoreAction::Toast(
                "Finishing recording; playback is waiting for the input-release acknowledgment"
                    .into(),
            );
        }
        let Some(row) = self.selected_row().cloned() else {
            return ScoreAction::Toast("No recording selected".into());
        };
        if self.player.playing_utt_id() == Some(row.utt_id.as_str()) {
            return ScoreAction::Toast(
                if self.stop_output() {
                    "Stopped preview"
                } else {
                    "Stop queue busy; retrying while input remains parked"
                }
                .into(),
            );
        }
        let generation = self.player.next_generation();
        self.send_work(Work::Play {
            token: self.token,
            generation,
            utt_id: row.utt_id,
            audio_sha256: row.audio_sha256,
        });
        ScoreAction::None
    }
    fn mutate(&mut self, rerecord: bool, now_ms: u64) -> ScoreAction {
        if !self.parked || self.input_transition_pending() {
            return ScoreAction::Toast("Wait until the input transition finishes".into());
        }
        let Some(row) = self.selected_row().cloned() else {
            return ScoreAction::Toast("No recording selected".into());
        };
        if !self.stop_output() {
            return ScoreAction::Toast(
                "Output stop is queued for retry; choose the change again".into(),
            );
        }
        if self.send_work(Work::Mutate {
            token: self.token,
            utt_id: row.utt_id,
            rerecord,
            now_ms,
        }) {
            self.mutation_pending = true;
        }
        ScoreAction::None
    }
    pub(super) fn key(&mut self, key: KeyEvent, now_ms: u64) -> ScoreAction {
        if self.input_transition_pending()
            && !matches!(
                key.code,
                KeyCode::Esc | KeyCode::Char('s' | 'q' | 'c' | 'p')
            )
        {
            return ScoreAction::Toast(
                "Finishing input transition · c Record · p Dictation".into(),
            );
        }
        match key.code {
            KeyCode::Esc | KeyCode::Char('s') | KeyCode::Char('q') => self.close_view(now_ms, None),
            KeyCode::Char('c') => {
                self.request_resume(true);
                ScoreAction::None
            }
            KeyCode::Char('p') => {
                self.request_resume(false);
                ScoreAction::None
            }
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
                self.stop_output();
                self.selected = 0;
                ScoreAction::None
            }
            KeyCode::End | KeyCode::Char('G') => {
                self.stop_output();
                self.selected = self.rows.len().saturating_sub(1);
                ScoreAction::None
            }
            KeyCode::Char(' ') | KeyCode::Enter => self.preview(),
            KeyCode::Char('r') => self.mutate(true, now_ms),
            KeyCode::Char('x') | KeyCode::Delete => self.mutate(false, now_ms),
            KeyCode::Char('f') => {
                self.filter = self.filter.cycle();
                self.refilter();
                ScoreAction::None
            }
            KeyCode::Char('o') => {
                if self.parked {
                    if let Err(message) = self.player.next_device() {
                        self.error = Some(message);
                        self.stop_retry = true;
                    }
                }
                ScoreAction::None
            }
            _ => ScoreAction::None,
        }
    }
    pub(super) fn mouse(&mut self, mouse: MouseEvent, now_ms: u64) -> ScoreAction {
        let hb = self.hitboxes.borrow().clone();
        let (col, row) = (mouse.column, mouse.row);
        if self.input_transition_pending() {
            return if matches!(mouse.kind, MouseEventKind::Down(MouseButton::Left))
                && hit(hb.btn_close, col, row)
            {
                self.close_view(now_ms, None)
            } else {
                ScoreAction::Toast("Finishing input transition · c Record · p Dictation".into())
            };
        }
        match mouse.kind {
            MouseEventKind::ScrollUp => self.select_delta(-3),
            MouseEventKind::ScrollDown => self.select_delta(3),
            MouseEventKind::Down(MouseButton::Left) => {
                if hit(hb.btn_preview, col, row) {
                    return self.preview();
                }
                if hit(hb.btn_rerecord, col, row) {
                    return self.mutate(true, now_ms);
                }
                if hit(hb.btn_withdraw, col, row) {
                    return self.mutate(false, now_ms);
                }
                if hit(hb.btn_filter, col, row) {
                    self.filter = self.filter.cycle();
                    self.refilter();
                }
                if hit(hb.btn_close, col, row) {
                    return self.close_view(now_ms, None);
                }
                for (index, rect) in hb.rows {
                    if hit(rect, col, row) {
                        self.stop_output();
                        self.selected = index;
                        break;
                    }
                }
            }
            _ => {}
        }
        ScoreAction::None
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
