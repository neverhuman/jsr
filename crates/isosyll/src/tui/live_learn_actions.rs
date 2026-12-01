//! Modal key handling, inline transcript editing, clip playback, `[u]` Undo, manual training-set
//! admission (`[d]` Diff Review), and `[D]` Teacher Model Inventory actions for `F1 Cockpit`.
#![forbid(unsafe_code)]

use crossterm::event::{KeyCode, KeyEvent};
use ultra_personal::{DecidedBy, LiveClipDecision, LiveClipState};

use super::super::app::App;
use super::super::input::KeyOutcome;
use super::super::tiers::ViewMode;
use super::{LiveLearnOutcome, LiveLearnState, SnippetFilter, ECHO_GUARD_MS};

/// Dispatch `[L]` Live Learn toggle, `[d]` Diff Review, `[D]` Teacher Models, and modal keys.
/// Returns `Some(KeyOutcome)` if the key was consumed.
pub(crate) fn dispatch_live_learn_key(key: KeyEvent, app: &mut App) -> Option<KeyOutcome> {
    let now = app.now_ms;
    if app.live_learn.models_overlay_open {
        let out = app.live_learn.handle_models_key(key);
        if let Some(toast) = out.toast {
            app.set_toast(toast);
        }
        return Some(KeyOutcome::Continue);
    }
    if app.live_learn.drawer_open {
        let out = app.live_learn.handle_drawer_key(key, now);
        if out.dirty {
            app.transcript_epoch = app.transcript_epoch.wrapping_add(1);
        }
        if let Some(toast) = out.toast {
            app.set_toast(toast);
        }
        return Some(match out.pause_mic {
            Some(p) => KeyOutcome::Pause(p),
            None => KeyOutcome::Continue,
        });
    }
    if app.view == ViewMode::Cockpit && !app.help && !app.visual_drawer && !app.voice_cheatsheet {
        match key.code {
            KeyCode::Char('L') => {
                let enable = !app.live_learn.active;
                let msg = app.live_learn.set_enabled(
                    enable,
                    &app.train_cfg,
                    app.train_device.as_ref(),
                    &app.source,
                    now,
                );
                app.set_toast(msg);
                return Some(KeyOutcome::Continue);
            }
            KeyCode::Char('d') => {
                let _ = app.live_learn.ensure_profile_open(
                    &app.train_cfg,
                    app.train_device.as_ref(),
                    &app.source,
                    now,
                );
                let out = app.live_learn.open_drawer(now);
                if let Some(toast) = out.toast {
                    app.set_toast(toast);
                }
                return Some(KeyOutcome::Continue);
            }
            KeyCode::Char('D') => {
                let _ = app.live_learn.ensure_profile_open(
                    &app.train_cfg,
                    app.train_device.as_ref(),
                    &app.source,
                    now,
                );
                let out = app.live_learn.open_models_overlay();
                if let Some(toast) = out.toast {
                    app.set_toast(toast);
                }
                return Some(KeyOutcome::Continue);
            }
            _ => {}
        }
    }
    None
}

impl LiveLearnState {
    pub fn open_drawer(&mut self, now_ms: u64) -> LiveLearnOutcome {
        self.drawer_open = true;
        self.models_overlay_open = false;
        self.editing = false;
        self.edit_buf.clear();
        self.resume_mic_at_ms = None;
        self.last_poll_ms = now_ms;
        if let Some(inbox) = self.inbox.as_mut() {
            let _ = inbox.reload_scores();
        }
        self.refresh_views();
        if self.selected >= self.visible_snippets.len() {
            self.selected = 0;
        }
        LiveLearnOutcome {
            dirty: true,
            toast: None,
            pause_mic: None,
        }
    }

    pub fn set_snippet_filter(&mut self, filter: SnippetFilter) -> LiveLearnOutcome {
        self.snippet_filter = filter;
        self.selected = 0;
        self.refresh_views();
        LiveLearnOutcome {
            dirty: true,
            ..LiveLearnOutcome::default()
        }
    }

    pub fn close_drawer(&mut self, now_ms: u64) -> LiveLearnOutcome {
        self.drawer_open = false;
        self.editing = false;
        self.edit_buf.clear();
        self.player.stop();
        if self.mic_paused_by_drawer {
            self.resume_mic_at_ms = Some(now_ms.saturating_add(ECHO_GUARD_MS));
        }
        LiveLearnOutcome {
            dirty: true,
            toast: None,
            pause_mic: None,
        }
    }

    pub fn handle_drawer_key(&mut self, key: KeyEvent, now_ms: u64) -> LiveLearnOutcome {
        if self.editing {
            return self.handle_edit_key(key, now_ms);
        }
        match key.code {
            KeyCode::Esc | KeyCode::Char('d') => self.close_drawer(now_ms),
            KeyCode::Char('1') => self.set_snippet_filter(SnippetFilter::NeedsReview),
            KeyCode::Char('2') => self.set_snippet_filter(SnippetFilter::LowConfidence),
            KeyCode::Char('3') => self.set_snippet_filter(SnippetFilter::All),
            KeyCode::Tab => self.set_snippet_filter(self.snippet_filter.next()),
            KeyCode::Char('s') => {
                self.snippet_sort = self.snippet_sort.toggle();
                self.selected = 0;
                self.refresh_views();
                LiveLearnOutcome {
                    dirty: true,
                    ..LiveLearnOutcome::default()
                }
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.selected = self.selected.saturating_sub(1);
                LiveLearnOutcome {
                    dirty: true,
                    ..LiveLearnOutcome::default()
                }
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if !self.visible_snippets.is_empty() {
                    self.selected = (self.selected + 1).min(self.visible_snippets.len() - 1);
                }
                LiveLearnOutcome {
                    dirty: true,
                    ..LiveLearnOutcome::default()
                }
            }
            KeyCode::Char('t') | KeyCode::Enter => {
                let has_teacher = self.selected_snippet().is_some_and(|s| {
                    matches!(s.state, LiveClipState::FlaggedDiff { .. }) || !s.scores.is_empty()
                });
                if has_teacher {
                    self.admit_selected(LiveClipDecision::AcceptedTeacher, None, now_ms)
                } else {
                    self.begin_edit_selected()
                }
            }
            KeyCode::Char('A') => self.admit_all_high_conf_teacher(now_ms),
            KeyCode::Char('f') => self.admit_selected(LiveClipDecision::AcceptedFast, None, now_ms),
            KeyCode::Char('u') => self.undo_last_decision(now_ms),
            KeyCode::Char('e') => self.begin_edit_selected(),
            KeyCode::Char('x') | KeyCode::Backspace => self.discard_selected(now_ms),
            KeyCode::Char(' ') => self.toggle_play_selected(),
            _ => LiveLearnOutcome::default(),
        }
    }

    fn begin_edit_selected(&mut self) -> LiveLearnOutcome {
        if let Some(item) = self.selected_snippet() {
            let seed = match &item.state {
                LiveClipState::FlaggedDiff { teacher_text, .. } => teacher_text.clone(),
                LiveClipState::UserAdmitted { admitted_text, .. } => admitted_text.clone(),
                _ => item
                    .scores
                    .last()
                    .map(|s| s.teacher_text.clone())
                    .unwrap_or_else(|| item.capture.fast_text.clone()),
            };
            self.edit_buf = seed;
            self.editing = true;
        }
        LiveLearnOutcome {
            dirty: true,
            ..LiveLearnOutcome::default()
        }
    }

    fn handle_edit_key(&mut self, key: KeyEvent, now_ms: u64) -> LiveLearnOutcome {
        match key.code {
            KeyCode::Esc => {
                self.editing = false;
                self.edit_buf.clear();
                LiveLearnOutcome {
                    dirty: true,
                    ..LiveLearnOutcome::default()
                }
            }
            KeyCode::Enter => {
                let text = self.edit_buf.trim().to_owned();
                self.editing = false;
                self.edit_buf.clear();
                self.admit_selected(LiveClipDecision::AcceptedEdited, Some(text), now_ms)
            }
            KeyCode::Backspace => {
                self.edit_buf.pop();
                LiveLearnOutcome {
                    dirty: true,
                    ..LiveLearnOutcome::default()
                }
            }
            KeyCode::Char(c) if !c.is_control() => {
                self.edit_buf.push(c);
                LiveLearnOutcome {
                    dirty: true,
                    ..LiveLearnOutcome::default()
                }
            }
            _ => LiveLearnOutcome::default(),
        }
    }

    fn admit_selected(
        &mut self,
        decision: LiveClipDecision,
        edited: Option<String>,
        now_ms: u64,
    ) -> LiveLearnOutcome {
        let Some(diff) = self.selected_diff().cloned() else {
            return LiveLearnOutcome::default();
        };
        let text = match edited {
            Some(t) => t,
            None => match decision {
                LiveClipDecision::AcceptedTeacher => match &diff.state {
                    LiveClipState::FlaggedDiff { teacher_text, .. } => teacher_text.clone(),
                    _ => diff.capture.fast_text.clone(),
                },
                _ => diff.capture.fast_text.clone(),
            },
        };
        let (Some(prof_id), Some(chain_rev)) =
            (self.profile_id.clone(), self.chain_revision_id.clone())
        else {
            return LiveLearnOutcome::default();
        };
        let (Some(inbox), Some(ledger)) = (self.inbox.as_mut(), self.ledger.as_mut()) else {
            return LiveLearnOutcome::default();
        };
        match inbox.admit_manual(
            ledger,
            &diff.capture.clip_id,
            decision,
            &text,
            DecidedBy::UserTui,
            &self.session_id,
            &prof_id,
            &chain_rev,
            now_ms,
        ) {
            Ok(Some(_)) => {
                self.last_undo_clip_id = Some(diff.capture.clip_id.clone());
                inbox.prune_decided_wavs(self.last_undo_clip_id.as_deref());
                self.player.stop();
                self.refresh_views();
                if self.selected >= self.visible_snippets.len() && !self.visible_snippets.is_empty()
                {
                    self.selected = self.visible_snippets.len() - 1;
                }
                LiveLearnOutcome {
                    dirty: true,
                    toast: Some(format!(
                        "★ Added to {prof_id} training set (1.75× weight · [u] undo)"
                    )),
                    pause_mic: None,
                }
            }
            Ok(None) => {
                self.refresh_views();
                LiveLearnOutcome {
                    dirty: true,
                    toast: Some("Skipped (overlapped held-out dev/seal split)".into()),
                    pause_mic: None,
                }
            }
            Err(err) => LiveLearnOutcome {
                dirty: true,
                toast: Some(format!("Add clip failed: {err}")),
                pause_mic: None,
            },
        }
    }

    fn undo_last_decision(&mut self, now_ms: u64) -> LiveLearnOutcome {
        let Some(clip_id) = self.last_undo_clip_id.clone() else {
            return LiveLearnOutcome {
                dirty: true,
                toast: Some("Nothing to undo in Diff Review".into()),
                pause_mic: None,
            };
        };
        let (Some(inbox), Some(ledger)) = (self.inbox.as_mut(), self.ledger.as_mut()) else {
            return LiveLearnOutcome::default();
        };
        match inbox.reopen_clip(ledger, &clip_id, now_ms) {
            Ok(()) => {
                self.last_undo_clip_id = None;
                self.refresh_views();
                if let Some(pos) = self
                    .visible_snippets
                    .iter()
                    .position(|d| d.capture.clip_id == clip_id)
                {
                    self.selected = pos;
                }
                LiveLearnOutcome {
                    dirty: true,
                    toast: Some("↩ Undid last diff decision — clip restored to review".into()),
                    pause_mic: None,
                }
            }
            Err(err) => LiveLearnOutcome {
                dirty: true,
                toast: Some(format!("Undo failed: {err}")),
                pause_mic: None,
            },
        }
    }

    fn admit_all_high_conf_teacher(&mut self, now_ms: u64) -> LiveLearnOutcome {
        let candidates: Vec<(String, String)> = self
            .pending_diffs
            .iter()
            .filter_map(|item| match &item.state {
                LiveClipState::FlaggedDiff {
                    teacher_text,
                    mean_prob,
                    ..
                } if *mean_prob >= 0.90 => {
                    Some((item.capture.clip_id.clone(), teacher_text.clone()))
                }
                _ => None,
            })
            .collect();
        if candidates.is_empty() {
            return LiveLearnOutcome {
                dirty: true,
                toast: Some("No >=90% confidence Teacher diffs to batch-add".into()),
                pause_mic: None,
            };
        }
        let (Some(prof_id), Some(chain_rev)) =
            (self.profile_id.clone(), self.chain_revision_id.clone())
        else {
            return LiveLearnOutcome::default();
        };
        let (Some(inbox), Some(ledger)) = (self.inbox.as_mut(), self.ledger.as_mut()) else {
            return LiveLearnOutcome::default();
        };
        let mut added = 0usize;
        for (clip_id, text) in &candidates {
            if let Ok(Some(_)) = inbox.admit_manual(
                ledger,
                clip_id,
                LiveClipDecision::AcceptedTeacher,
                text,
                DecidedBy::UserTui,
                &self.session_id,
                &prof_id,
                &chain_rev,
                now_ms,
            ) {
                self.last_undo_clip_id = Some(clip_id.clone());
                added += 1;
            }
        }
        inbox.prune_decided_wavs(self.last_undo_clip_id.as_deref());
        self.player.stop();
        self.refresh_views();
        if self.selected >= self.pending_diffs.len() {
            self.selected = self.pending_diffs.len().saturating_sub(1);
        }
        LiveLearnOutcome {
            dirty: true,
            toast: Some(format!(
                "★ Batch-added {added} high-confidence Teacher diff(s) to {prof_id}"
            )),
            pause_mic: None,
        }
    }

    fn discard_selected(&mut self, now_ms: u64) -> LiveLearnOutcome {
        let Some(diff) = self.selected_diff().cloned() else {
            return LiveLearnOutcome::default();
        };
        let Some(inbox) = self.inbox.as_mut() else {
            return LiveLearnOutcome::default();
        };
        match inbox.discard_clip(&diff.capture.clip_id, DecidedBy::UserTui, now_ms) {
            Ok(()) => {
                self.last_undo_clip_id = Some(diff.capture.clip_id.clone());
                inbox.prune_decided_wavs(self.last_undo_clip_id.as_deref());
                self.player.stop();
                self.refresh_views();
                if self.selected >= self.visible_snippets.len() && !self.visible_snippets.is_empty()
                {
                    self.selected = self.visible_snippets.len() - 1;
                }
                LiveLearnOutcome {
                    dirty: true,
                    toast: Some("Discarded live clip ([u] undo)".into()),
                    pause_mic: None,
                }
            }
            Err(err) => LiveLearnOutcome {
                dirty: true,
                toast: Some(format!("Discard failed: {err}")),
                pause_mic: None,
            },
        }
    }

    fn toggle_play_selected(&mut self) -> LiveLearnOutcome {
        if self.player.is_playing() {
            self.player.stop();
            return LiveLearnOutcome {
                dirty: true,
                toast: Some("Stopped clip playback".into()),
                pause_mic: None,
            };
        }
        let (clip_id, wav) = {
            let (Some(inbox), Some(item)) = (self.inbox.as_ref(), self.selected_snippet()) else {
                return LiveLearnOutcome::default();
            };
            let Some(path) = inbox.resolve_clip_wav(&item.capture.clip_id) else {
                return LiveLearnOutcome {
                    dirty: true,
                    toast: Some("Audio WAV unavailable for this clip".into()),
                    pause_mic: None,
                };
            };
            (item.capture.clip_id.clone(), path)
        };
        match self.player.play(&clip_id, &wav) {
            Ok(()) => {
                self.mic_paused_by_drawer = true;
                LiveLearnOutcome {
                    dirty: true,
                    toast: Some("▶ Playing clip (mic paused)".into()),
                    pause_mic: Some(true),
                }
            }
            Err(err) => LiveLearnOutcome {
                dirty: true,
                toast: Some(format!("Playback unavailable: {err}")),
                pause_mic: None,
            },
        }
    }
}
