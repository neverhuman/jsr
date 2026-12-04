//! Transcript event application, bounded history eviction, and scroll management for `App`.
use ultra_engine::telemetry::AttentionSnapshot;

use super::super::sanitize::sanitize_display;
use super::{
    bounded_text, App, Segment, TuiPhase, UiEvent, MAX_HISTORY_BYTES, MAX_SEGMENTS,
    MAX_SPECTRUM_ROWS,
};

impl App {
    pub(crate) fn toggle_phonemes(&mut self) {
        self.show_phonemes = !self.show_phonemes;
        let state = if self.show_phonemes {
            "ON (live acoustic)"
        } else {
            "OFF (low-power)"
        };
        self.set_toast(format!("Live Acoustic Phonemes → {state}"));
    }

    fn segment_mut(&mut self, id: u64) -> &mut Segment {
        let index = self.history.iter().position(|row| row.id == id);
        match index {
            Some(index) => &mut self.history[index],
            None => {
                let index = self
                    .history
                    .iter()
                    .position(|row| row.id > id)
                    .unwrap_or(self.history.len());
                self.history.insert(index, Segment::new(id));
                &mut self.history[index]
            }
        }
    }

    pub fn apply(&mut self, event: UiEvent) -> bool {
        let id = match &event {
            UiEvent::Partial { id, .. }
            | UiEvent::Endpoint { id, .. }
            | UiEvent::Final { id, .. }
            | UiEvent::WordConfidences { id, .. }
            | UiEvent::Phones { id, .. }
            | UiEvent::Incomplete { id, .. } => Some(*id),
            UiEvent::State(_) | UiEvent::Warning(_) | UiEvent::CommitTrace(_) => None,
        };
        if id.is_some_and(|id| self.evicted_through.is_some_and(|through| id <= through)) {
            return false;
        }
        match event {
            UiEvent::Partial { id, text } => {
                if text.is_empty() && !self.history.iter().any(|row| row.id == id) {
                    return false;
                }
                let now_ms = self.now_ms;
                let row = self.segment_mut(id);
                if row.phase != TuiPhase::Provisional || row.text == text {
                    return false;
                }
                row.update_text(text, now_ms);
            }
            UiEvent::Endpoint {
                id,
                start_sample,
                end_sample,
                provisional,
                truncated,
            } => {
                let now_ms = self.now_ms;
                let row = self.segment_mut(id);
                if matches!(row.phase, TuiPhase::Final | TuiPhase::Incomplete) {
                    return false;
                }
                row.start_sample = start_sample;
                row.end_sample = end_sample;
                row.update_text(provisional, now_ms);
                row.phase = if truncated {
                    TuiPhase::Incomplete
                } else {
                    TuiPhase::Pending
                };
                if truncated {
                    row.note = "PCM window truncated; provisional text only".into();
                }
            }
            UiEvent::Final { id, text, wall_ms } => {
                let now_ms = self.now_ms;
                let row = self.segment_mut(id);
                if matches!(row.phase, TuiPhase::Final | TuiPhase::Incomplete) {
                    return false;
                }
                row.update_text(text, now_ms);
                row.phase = TuiPhase::Final;
                self.metrics.refinement_ms = wall_ms;
            }
            UiEvent::WordConfidences { id, words } => {
                let row = self.segment_mut(id);
                if row.words == words {
                    return false;
                }
                row.words = words;
            }
            UiEvent::Phones { id, phones } => {
                let phones = bounded_text(
                    sanitize_display(&phones).into_owned(),
                    MAX_HISTORY_BYTES / 4,
                );
                let row = self.segment_mut(id);
                if row.phones == phones {
                    return false;
                }
                row.phones = phones;
            }
            UiEvent::CommitTrace(trace) => {
                self.last_commit = Some(trace);
            }
            UiEvent::Incomplete { id, reason } => {
                let row = self.segment_mut(id);
                if row.phase == TuiPhase::Final {
                    return false;
                }
                row.phase = TuiPhase::Incomplete;
                row.note = bounded_text(sanitize_display(&reason).into_owned(), 4_096);
            }
            UiEvent::State(state) => {
                if self.state == state {
                    return false;
                }
                self.state = state;
            }
            UiEvent::Warning(warning) => {
                let warning = bounded_text(sanitize_display(&warning).into_owned(), 4_096);
                if self.warning == warning {
                    return false;
                }
                self.warning = warning;
            }
        }
        if id.is_some() {
            self.transcript_epoch = self.transcript_epoch.wrapping_add(1);
            self.invalidate_transcript_layout();
        }
        self.enforce_history_limit();
        true
    }

    pub fn history_bytes(&self) -> usize {
        self.history
            .iter()
            .map(|r| r.text.len() + r.note.len() + r.phones.len())
            .sum()
    }

    fn enforce_history_limit(&mut self) {
        let mut bytes = self.history_bytes();
        while self.history.len() > MAX_SEGMENTS || bytes > MAX_HISTORY_BYTES {
            if let Some(row) = self.history.pop_front() {
                bytes -= row.text.len() + row.note.len();
                self.evicted_through =
                    Some(self.evicted_through.map_or(row.id, |id| id.max(row.id)));
                self.evicted += 1;
            } else {
                break;
            }
        }
    }

    pub fn push_attention(&mut self, snap: AttentionSnapshot) {
        if self
            .attn_history
            .back()
            .is_some_and(|prev| prev.layer != snap.layer)
        {
            self.attn_history.clear();
        }
        if self.attn_history.len() == 32 {
            self.attn_history.pop_front();
        }
        self.attn_history.push_back(snap);
    }

    pub fn push_spectrum(&mut self, bins: &[f32]) {
        if self.spectrum_rows.len() == MAX_SPECTRUM_ROWS {
            self.spectrum_rows.pop_front();
        }
        self.spectrum_rows
            .push_back(bins.iter().copied().take(128).collect());
        self.spectrum_seq = self.spectrum_seq.wrapping_add(1);
    }

    pub fn mark_all_incomplete(&mut self, reason: &str) {
        self.transcript_epoch = self.transcript_epoch.wrapping_add(1);
        self.invalidate_transcript_layout();
        for row in &mut self.history {
            if matches!(row.phase, TuiPhase::Provisional | TuiPhase::Pending) {
                row.phase = TuiPhase::Incomplete;
                row.note = bounded_text(reason.to_owned(), 4_096);
            }
        }
        self.enforce_history_limit();
    }

    /// Existing key routing supplies positive PageUp and negative PageDown.
    pub fn scroll_page(&mut self, delta: i32, height: usize) {
        let amount = height.max(1).saturating_mul(delta.unsigned_abs() as usize);
        let limit = self.transcript_scroll_limit.get().unwrap_or(usize::MAX);
        let current = self.scroll.min(limit);
        self.scroll = if delta < 0 {
            current.saturating_add(amount).min(limit)
        } else {
            current.saturating_sub(amount)
        };
        self.follow = self.scroll == 0;
    }

    fn invalidate_transcript_layout(&mut self) {
        if let Some(limit) = self.transcript_scroll_limit.take() {
            self.scroll = self.scroll.min(limit);
        }
    }

    /// UI-only layout cache; discovering the end does not mutate transcript content.
    pub(crate) fn transcript_scroll_limit(&self) -> Option<usize> {
        self.transcript_scroll_limit.get()
    }

    pub(crate) fn cache_transcript_scroll_limit(&self, limit: Option<usize>) {
        self.transcript_scroll_limit.set(limit);
    }

    pub fn follow(&mut self) {
        self.follow = true;
        self.scroll = 0;
    }
}
