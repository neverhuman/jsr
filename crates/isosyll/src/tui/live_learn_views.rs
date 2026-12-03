//! Snippet filter/sort views (`[1] Review`, `[2] Low Conf`, `[3] Auto-Bank`, `[4] Trained`,
//! `[5] All`, `[s]` Quality/Confidence ranking) and `[D]` Offline Teacher Model Inventory.
#![forbid(unsafe_code)]

use std::cmp::Ordering;

use crossterm::event::{KeyCode, KeyEvent};
use ultra_personal::{AgreementConfig, LiveClipState, LiveClipSummary};

use super::io_worker::{
    locate_teacher_binary, query_hf_auth_status, query_teacher_inventory, save_hf_token_via_cli,
    spawn_teacher_worker, stop_teacher_worker,
};
use super::{LiveLearnOutcome, LiveLearnState};

/// Active filter tab inside the `[d]` Audio Bank & Review Studio drawer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SnippetFilter {
    /// Teacher disagreements, borderline teacher confidence, and unscored low-conf snippets.
    NeedsReview,
    /// Low teacher confidence / split teachers (or unscored low fast confidence) for chasing weak clips.
    LowConfidence,
    /// High-confidence teacher auto-accepted clips (spot-check, listen, and edit any errors).
    AutoBank,
    /// All admitted clips in `ledger.jsonl` (auto-accepted + manually accepted/edited).
    Trained,
    /// Full Audio Bank: every non-discarded captured clip across the profile.
    #[default]
    All,
}

impl SnippetFilter {
    pub fn next(self) -> Self {
        match self {
            Self::NeedsReview => Self::LowConfidence,
            Self::LowConfidence => Self::AutoBank,
            Self::AutoBank => Self::Trained,
            Self::Trained => Self::All,
            Self::All => Self::NeedsReview,
        }
    }
}

/// Active sort order inside the `[d]` Audio Bank & Review Studio drawer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SnippetSort {
    /// Highest teacher quality/confidence & consensus at the top (scored clips before unscored).
    #[default]
    HighestQuality,
    /// Lowest teacher confidence / split teachers first so users can chase weak clips fast.
    LowestTeacherConf,
    /// Highest Fast-vs-Teacher disagreement weighted by teacher confidence (highest training value).
    HighestImpact,
    /// Reverse-chronological order (most recently spoken first).
    Newest,
}

impl SnippetSort {
    pub fn next(self) -> Self {
        match self {
            Self::HighestQuality => Self::LowestTeacherConf,
            Self::LowestTeacherConf => Self::HighestImpact,
            Self::HighestImpact => Self::Newest,
            Self::Newest => Self::HighestQuality,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::HighestQuality => "High Quality ↓",
            Self::LowestTeacherConf => "Low T-Conf ↑",
            Self::HighestImpact => "Impact (WER) ↓",
            Self::Newest => "Newest ↓",
        }
    }
}

/// Ranking key for `HighestQuality`: `(is_scored, score)` so teacher-scored clips always rank
/// ahead of unscored clips, with highest teacher quality/confidence at the top.
pub(super) fn highest_quality_key(item: &LiveClipSummary) -> (u8, f32) {
    match item.quality_score() {
        Some(q) => (1, q),
        None => (0, item.capture.fast_mean_conf.clamp(0.0, 1.0)),
    }
}

/// Ranking key for `LowestTeacherConf`: surfaces split/uncertain teacher clips first,
/// falling back to fast confidence when unscored.
pub(super) fn lowest_confidence_key(item: &LiveClipSummary) -> f32 {
    match item.quality_score() {
        Some(q) => q,
        None => item.capture.fast_min_conf.min(item.capture.fast_mean_conf),
    }
}

/// Ranking key for `HighestImpact`: prioritizes confident teacher corrections where real-time erred.
pub(super) fn impact_key(item: &LiveClipSummary) -> f32 {
    let wer = item.max_wer_vs_fast().unwrap_or(0.0) as f32;
    let q = item.quality_score().unwrap_or(0.0);
    wer.min(2.0) * (0.25 + 0.75 * q)
}

/// Filter and sort live inbox summaries for the `[d]` Audio Bank drawer.
pub(super) fn filter_and_sort_snippets(
    summaries: &[LiveClipSummary],
    filter: SnippetFilter,
    sort: SnippetSort,
    cfg: &AgreementConfig,
) -> Vec<LiveClipSummary> {
    let mut items: Vec<LiveClipSummary> = summaries
        .iter()
        .filter(|s| !matches!(s.state, LiveClipState::Discarded { .. }))
        .filter(|s| match filter {
            SnippetFilter::NeedsReview => {
                matches!(s.state, LiveClipState::FlaggedDiff { .. })
                    || (matches!(s.state, LiveClipState::Queued) && s.capture.is_low_confidence())
            }
            SnippetFilter::LowConfidence => s.is_teacher_low_confidence(cfg),
            SnippetFilter::AutoBank => matches!(s.state, LiveClipState::AutoAdmitted { .. }),
            SnippetFilter::Trained => matches!(
                s.state,
                LiveClipState::AutoAdmitted { .. } | LiveClipState::UserAdmitted { .. }
            ),
            SnippetFilter::All => true,
        })
        .cloned()
        .collect();
    match sort {
        SnippetSort::HighestQuality => {
            items.sort_by(|a, b| {
                let (sa, qa) = highest_quality_key(a);
                let (sb, qb) = highest_quality_key(b);
                sb.cmp(&sa)
                    .then_with(|| qb.partial_cmp(&qa).unwrap_or(Ordering::Equal))
                    .then_with(|| b.capture.captured_at_ms.cmp(&a.capture.captured_at_ms))
            });
        }
        SnippetSort::LowestTeacherConf => {
            items.sort_by(|a, b| {
                let ca = lowest_confidence_key(a);
                let cb = lowest_confidence_key(b);
                ca.partial_cmp(&cb)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| b.capture.captured_at_ms.cmp(&a.capture.captured_at_ms))
            });
        }
        SnippetSort::HighestImpact => {
            items.sort_by(|a, b| {
                let ia = impact_key(a);
                let ib = impact_key(b);
                ib.partial_cmp(&ia)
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
                !matches!(s.state, LiveClipState::Discarded { .. })
                    && s.is_teacher_low_confidence(&self.agreement_cfg)
            })
            .count();
        self.auto_bank_count = summaries
            .iter()
            .filter(|s| matches!(s.state, LiveClipState::AutoAdmitted { .. }))
            .count();
        self.trained_count = summaries
            .iter()
            .filter(|s| {
                matches!(
                    s.state,
                    LiveClipState::AutoAdmitted { .. } | LiveClipState::UserAdmitted { .. }
                )
            })
            .count();
        self.all_snippet_count = summaries
            .iter()
            .filter(|s| !matches!(s.state, LiveClipState::Discarded { .. }))
            .count();
        self.visible_snippets = filter_and_sort_snippets(
            &summaries,
            self.snippet_filter,
            self.snippet_sort,
            &self.agreement_cfg,
        );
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
