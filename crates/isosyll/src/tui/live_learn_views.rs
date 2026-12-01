//! Snippet filter/sort views (`[1] Review`, `[2] Low Conf`, `[3] All`, `[s] Lowest Conf`)
//! and `[D]` Offline Teacher Model Inventory key handlers for `F1 Cockpit` Live Learn.
#![forbid(unsafe_code)]

use std::cmp::Ordering;

use crossterm::event::{KeyCode, KeyEvent};
use ultra_personal::{LiveClipState, LiveClipSummary};

use super::io_worker::{
    locate_teacher_binary, query_hf_auth_status, query_teacher_inventory, save_hf_token_via_cli,
    spawn_teacher_worker, stop_teacher_worker,
};
use super::{LiveLearnOutcome, LiveLearnState};

/// Active filter tab inside the `[d]` Snippets & Diffs drawer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SnippetFilter {
    /// Teacher disagreements + unscored low-confidence snippets needing a quick look.
    #[default]
    NeedsReview,
    /// Every non-discarded snippet containing low-confidence words (<75% word or <85% mean).
    LowConfidence,
    /// Every non-discarded captured snippet (queued, diffs, auto-trained, manual).
    All,
}

impl SnippetFilter {
    pub fn next(self) -> Self {
        match self {
            Self::NeedsReview => Self::LowConfidence,
            Self::LowConfidence => Self::All,
            Self::All => Self::NeedsReview,
        }
    }
}

/// Active sort order inside the `[d]` Snippets & Diffs drawer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SnippetSort {
    /// Surface weakest / lowest-confidence recordings first so users find shaky clips fast.
    #[default]
    LowestConf,
    /// Reverse-chronological order (most recently spoken first).
    Newest,
}

impl SnippetSort {
    pub fn toggle(self) -> Self {
        match self {
            Self::LowestConf => Self::Newest,
            Self::Newest => Self::LowestConf,
        }
    }
}

/// Effective confidence score used to bubble shaky recordings to the top when sorting.
pub(super) fn effective_confidence(item: &LiveClipSummary) -> f32 {
    let fast = item.capture.fast_min_conf.min(item.capture.fast_mean_conf);
    match &item.state {
        LiveClipState::FlaggedDiff { mean_prob, .. } => fast.min(*mean_prob),
        _ => fast,
    }
}

/// Filter and sort live inbox summaries for the `[d]` drawer.
pub(super) fn filter_and_sort_snippets(
    summaries: &[LiveClipSummary],
    filter: SnippetFilter,
    sort: SnippetSort,
) -> Vec<LiveClipSummary> {
    let mut items: Vec<LiveClipSummary> = summaries
        .iter()
        .filter(|s| !matches!(s.state, LiveClipState::Discarded { .. }))
        .filter(|s| match filter {
            SnippetFilter::NeedsReview => {
                matches!(s.state, LiveClipState::FlaggedDiff { .. })
                    || (matches!(s.state, LiveClipState::Queued) && s.capture.is_low_confidence())
            }
            SnippetFilter::LowConfidence => s.capture.is_low_confidence(),
            SnippetFilter::All => true,
        })
        .cloned()
        .collect();
    match sort {
        SnippetSort::LowestConf => {
            items.sort_by(|a, b| {
                let ca = effective_confidence(a);
                let cb = effective_confidence(b);
                ca.partial_cmp(&cb)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| b.capture.captured_at_ms.cmp(&a.capture.captured_at_ms))
            });
        }
        SnippetSort::Newest => {
            items.sort_by_key(|b| std::cmp::Reverse(b.capture.captured_at_ms));
        }
    }
    items
}

impl LiveLearnState {
    pub(super) fn reap_worker(&mut self) {
        if let Some(child) = self.worker_child.as_mut() {
            if let Ok(Some(_)) = child.try_wait() {
                self.worker_child = None;
            }
        }
    }

    pub(super) fn restart_worker(&mut self) -> Option<String> {
        if let Some(child) = self.worker_child.take() {
            stop_teacher_worker(self.profile_dir.as_deref(), child);
        }
        self.last_surfaced_worker_err = None;
        self.ensure_worker_running()
    }

    pub(super) fn ensure_worker_running(&mut self) -> Option<String> {
        self.reap_worker();
        if self.worker_child.is_some() {
            return None;
        }
        let dir = self.profile_dir.as_ref()?;
        let Some(bin) = locate_teacher_binary() else {
            let msg =
                "ultra-teacher binary not found — run `cargo build --bin ultra-teacher`".to_owned();
            self.last_error = Some(msg.clone());
            return Some(msg);
        };
        match spawn_teacher_worker(&bin, dir, &self.cfg) {
            Ok(child) => {
                self.worker_child = Some(child);
                None
            }
            Err(err) => {
                self.last_error = Some(err.clone());
                Some(err)
            }
        }
    }

    pub(super) fn sync_required_teachers(&mut self) {
        let count = self
            .cfg
            .teacher_model
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .count()
            .max(1);
        self.agreement_cfg.required_teachers = count;
    }

    pub(super) fn refresh_views(&mut self) {
        self.sync_required_teachers();
        if let Some(ledger) = self.ledger.as_ref() {
            if let Ok(mat) = ledger.materialize() {
                self.profile_train_count = mat.captures.len();
            }
        }
        let Some(inbox) = self.inbox.as_ref() else {
            return;
        };
        let summaries = inbox.summaries(&self.agreement_cfg);
        self.counts = inbox.counts(&self.agreement_cfg);
        self.pending_diffs = summaries
            .iter()
            .filter(|s| matches!(s.state, LiveClipState::FlaggedDiff { .. }))
            .cloned()
            .collect();
        self.review_count = summaries
            .iter()
            .filter(|s| {
                matches!(s.state, LiveClipState::FlaggedDiff { .. })
                    || (matches!(s.state, LiveClipState::Queued) && s.capture.is_low_confidence())
            })
            .count();
        self.low_conf_total = summaries
            .iter()
            .filter(|s| {
                !matches!(s.state, LiveClipState::Discarded { .. }) && s.capture.is_low_confidence()
            })
            .count();
        self.all_snippet_count = summaries
            .iter()
            .filter(|s| !matches!(s.state, LiveClipState::Discarded { .. }))
            .count();
        self.visible_snippets =
            filter_and_sort_snippets(&summaries, self.snippet_filter, self.snippet_sort);
        if self.selected >= self.visible_snippets.len() {
            self.selected = self.visible_snippets.len().saturating_sub(1);
        }
        self.segment_badges.clear();
        self.segment_low_conf.clear();
        for &seg_id in &self.in_flight_segments {
            self.segment_badges.insert(seg_id, LiveClipState::Queued);
        }
        for sum in summaries {
            if sum.capture.session_id == self.session_id {
                if sum.capture.is_low_confidence() {
                    self.segment_low_conf
                        .entry(sum.capture.segment_id)
                        .or_insert(sum.capture.fast_min_conf.min(sum.capture.fast_mean_conf));
                }
                self.segment_badges
                    .entry(sum.capture.segment_id)
                    .or_insert(sum.state);
            }
        }
    }

    pub fn open_models_overlay(&mut self) -> LiveLearnOutcome {
        self.models_overlay_open = true;
        self.drawer_open = false;
        self.hf_token_prompt = false;
        self.hf_token_buf.clear();
        self.refresh_model_inventory();
        LiveLearnOutcome {
            dirty: true,
            toast: None,
            pause_mic: None,
        }
    }

    pub fn refresh_model_inventory(&mut self) {
        self.hf_auth = query_hf_auth_status(self.cfg.teacher_models_dir.as_deref());
        match query_teacher_inventory(self.cfg.teacher_models_dir.as_deref()) {
            Ok(rows) => {
                if let Some(pos) = rows.iter().position(|r| r.alias == self.cfg.teacher_model) {
                    self.model_selected = pos;
                } else if self.model_selected >= rows.len() {
                    self.model_selected = 0;
                }
                self.model_rows = rows;
                self.model_inventory_err = None;
            }
            Err(err) => {
                self.model_inventory_err = Some(err);
            }
        }
    }

    pub fn handle_models_key(&mut self, key: KeyEvent) -> LiveLearnOutcome {
        if self.hf_token_prompt {
            return self.handle_hf_token_prompt_key(key);
        }
        match key.code {
            KeyCode::Esc | KeyCode::Char('D') => {
                self.models_overlay_open = false;
                LiveLearnOutcome {
                    dirty: true,
                    ..LiveLearnOutcome::default()
                }
            }
            KeyCode::Char('h') => {
                self.hf_token_prompt = true;
                self.hf_token_buf.clear();
                LiveLearnOutcome {
                    dirty: true,
                    toast: Some("Paste Hugging Face token (input masked) and press Enter".into()),
                    pause_mic: None,
                }
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.model_selected = self.model_selected.saturating_sub(1);
                LiveLearnOutcome {
                    dirty: true,
                    ..LiveLearnOutcome::default()
                }
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if !self.model_rows.is_empty() {
                    self.model_selected = (self.model_selected + 1).min(self.model_rows.len() - 1);
                }
                LiveLearnOutcome {
                    dirty: true,
                    ..LiveLearnOutcome::default()
                }
            }
            KeyCode::Char('r') => {
                self.refresh_model_inventory();
                LiveLearnOutcome {
                    dirty: true,
                    toast: Some("Refreshed offline teacher model inventory".into()),
                    pause_mic: None,
                }
            }
            KeyCode::Enter => {
                let Some(row) = self.model_rows.get(self.model_selected).cloned() else {
                    return LiveLearnOutcome::default();
                };
                if !row.native_rust_supported {
                    return LiveLearnOutcome {
                        dirty: true,
                        toast: Some(format!(
                            "{} ({}) is scheduled for Phase 2 pure-Rust inference",
                            row.alias, row.arch
                        )),
                        pause_mic: None,
                    };
                }
                self.cfg.teacher_model = row.alias.clone();
                self.cfg.auto_pull = true;
                self.sync_required_teachers();
                let warn = self.restart_worker();
                let toast = warn.unwrap_or_else(|| {
                    format!(
                        "Teacher set to {} ({}) — verifying/pulling in background",
                        row.alias, row.status
                    )
                });
                LiveLearnOutcome {
                    dirty: true,
                    toast: Some(toast),
                    pause_mic: None,
                }
            }
            KeyCode::Char('+') | KeyCode::Char('=') => {
                let Some(row) = self.model_rows.get(self.model_selected).cloned() else {
                    return LiveLearnOutcome::default();
                };
                if !row.native_rust_supported {
                    return LiveLearnOutcome {
                        dirty: true,
                        toast: Some(format!(
                            "{} ({}) is scheduled for Phase 3 pure-Rust inference",
                            row.alias, row.arch
                        )),
                        pause_mic: None,
                    };
                }
                let mut list: Vec<String> = self
                    .cfg
                    .teacher_model
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect();
                if let Some(pos) = list.iter().position(|m| m == &row.alias) {
                    if list.len() > 1 {
                        list.remove(pos);
                    }
                } else {
                    list.push(row.alias.clone());
                }
                self.cfg.teacher_model = list.join(",");
                self.cfg.auto_pull = true;
                self.sync_required_teachers();
                let warn = self.restart_worker();
                let toast = warn.unwrap_or_else(|| {
                    if list.len() >= 2 {
                        format!("★ {}-Family Consensus ON: {}", list.len(), list.join(" + "))
                    } else {
                        format!("Single teacher mode: {}", self.cfg.teacher_model)
                    }
                });
                LiveLearnOutcome {
                    dirty: true,
                    toast: Some(toast),
                    pause_mic: None,
                }
            }
            _ => LiveLearnOutcome::default(),
        }
    }

    fn handle_hf_token_prompt_key(&mut self, key: KeyEvent) -> LiveLearnOutcome {
        match key.code {
            KeyCode::Esc => {
                self.hf_token_prompt = false;
                self.hf_token_buf.clear();
                LiveLearnOutcome {
                    dirty: true,
                    toast: Some("HF token entry cancelled".into()),
                    pause_mic: None,
                }
            }
            KeyCode::Enter => {
                let raw = std::mem::take(&mut self.hf_token_buf);
                self.hf_token_prompt = false;
                let res = save_hf_token_via_cli(&raw, self.cfg.teacher_models_dir.as_deref());
                drop(raw);
                match res {
                    Ok(st) => {
                        let path = st.token_path.clone();
                        self.hf_auth = Some(st);
                        if self.active {
                            let _ = self.restart_worker();
                        }
                        LiveLearnOutcome {
                            dirty: true,
                            toast: Some(format!("Saved HF token privately (0600) to {path}")),
                            pause_mic: None,
                        }
                    }
                    Err(err) => LiveLearnOutcome {
                        dirty: true,
                        toast: Some(err),
                        pause_mic: None,
                    },
                }
            }
            KeyCode::Backspace => {
                self.hf_token_buf.pop();
                LiveLearnOutcome {
                    dirty: true,
                    ..LiveLearnOutcome::default()
                }
            }
            KeyCode::Char(c) if !c.is_control() && self.hf_token_buf.len() < 512 => {
                self.hf_token_buf.push(c);
                LiveLearnOutcome {
                    dirty: true,
                    ..LiveLearnOutcome::default()
                }
            }
            _ => LiveLearnOutcome::default(),
        }
    }
}
