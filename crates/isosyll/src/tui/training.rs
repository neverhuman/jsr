//! Prompt metadata travels beside audio; recognizers never receive prompt text.

use super::app::App;
use ultra_engine::commit::CommitSnapshot;
use ultra_personal::TrainingContext;

/// The router can replay at most one second when it wakes. Awake inference uses
/// its actual retained PCM watermark instead of imposing this delay per prompt.
#[cfg(test)]
const MAX_PRE_ROLL: u64 = crate::sleep::REPLAY_SAMPLES;

pub(super) fn same_attempt(a: &TrainingContext, b: &TrainingContext) -> bool {
    a.session_id == b.session_id && a.generation == b.generation && a.attempt_id == b.attempt_id
}

#[derive(Default)]
pub(super) struct TrainingBridge {
    requested: Option<TrainingContext>,
    fenced: Option<TrainingContext>,
    active: Option<TrainingContext>,
}

impl TrainingBridge {
    pub(super) fn request(&mut self, requested: Option<TrainingContext>) {
        let unchanged = match (&self.requested, &requested) {
            (Some(a), Some(b)) => same_attempt(a, b),
            (None, None) => true,
            _ => false,
        };
        if !unchanged || requested.is_none() {
            self.fenced = None;
            self.active = None;
        }
        self.requested = requested;
    }

    /// Called by the source owner, after the prompt's actual completed draw.
    pub(super) fn fence(&mut self, source_fence: u64) {
        if self.fenced.is_none() {
            let Some(mut context) = self.requested.clone() else {
                return;
            };
            context.source_fence = source_fence.max(1);
            self.fenced = Some(context);
        }
    }

    /// Arm only after actual retained PCM has crossed the native source fence.
    /// For a sleeping router the caller supplies its earliest possible wake PCM.
    pub(super) fn ready(&self, retained_start: u64, speech_armed: bool) -> Option<TrainingContext> {
        let context = self.fenced.as_ref()?;
        if self.active.is_none() && !speech_armed && retained_start >= context.source_fence {
            return Some(context.clone());
        }
        None
    }

    pub(super) fn activate(&mut self, context: TrainingContext) {
        if self
            .requested
            .as_ref()
            .is_some_and(|request| same_attempt(request, &context))
        {
            self.active = Some(context);
        }
    }

    pub(super) fn active(&self) -> Option<TrainingContext> {
        self.active.clone()
    }

    /// Keep the last eligible association for audio already captured when q
    /// stops the device. No new presentation/fence may arm during the drain.
    pub(super) fn begin_drain(&mut self) {
        self.requested = None;
        self.fenced = None;
    }
}

/// Frozen beside a segment before refinement; the final worker returns it unchanged.
pub(super) struct TrainingTake {
    pub(super) context: TrainingContext,
    pub(super) logical_start: u64,
    pub(super) retained_start: u64,
    pub(super) end_sample: u64,
    pub(super) truncated: bool,
    pub(super) discontinuous: bool,
}

/// Bounded recovery copy for a take whose consuming session operation failed.
/// Kept only in memory; no automatic retry or publication is allowed.
pub(super) struct FailedTrainingTake {
    take: TrainingTake,
    text: String,
    pcm_16k: Vec<i16>,
}

pub(super) enum TrainingAction {
    Undo,
    Keep,
    Skip,
    Redo,
    CycleRate,
    Hangover(i32),
}

impl App {
    /// Every Train exit invalidates in-flight results and withdraws unsaved PCM.
    pub fn cancel_training(&mut self) {
        self.train_requested = false;
        if self.train_error.is_some() {
            if let Some(train) = self.train.as_mut() {
                train.invalidate_contexts();
            }
            self.train_profile_overlay = false;
            return; // Retain uncertain pending PCM and its writer state; never retry automatically.
        }
        if let Some(train) = self.train.as_mut() {
            train.cancel_unsaved();
        }
        self.train = None;
        self.train_profile_overlay = false;
    }

    pub(super) fn training_enabled(&self) -> bool {
        self.train_error.is_none() && self.train_requested && self.train.is_some()
    }

    pub(super) fn training_pending_count(&self) -> usize {
        self.train
            .as_ref()
            .map_or(0, |train| train.pending_saves().len())
            + usize::from(self.train_recovery.is_some())
    }

    pub(super) fn pause_training(&mut self, error: String) {
        if self.train_error.is_none() {
            let error = if let Some(train) = self.train.as_ref() {
                let root = self
                    .train_cfg
                    .personal_dir
                    .clone()
                    .unwrap_or_else(ultra_personal::ProfileStore::default_root);
                let path = root.join("profiles").join(&train.profile().profile_id);
                format!("{error} · Profile data: {}", path.display())
            } else {
                error
            };
            if let Some(train) = self.train.as_mut() {
                train.invalidate_contexts();
            }
            self.train_error = Some(error);
        }
        self.train_requested = false;
        self.set_toast(
            "Training paused after a storage failure · dictation continues · F7 details",
        );
    }

    pub(super) fn receive_training_take(
        &mut self,
        take: TrainingTake,
        text: String,
        pcm_16k: Vec<i16>,
        now: u64,
    ) {
        if self.train_error.is_some() || self.train.is_none() {
            return;
        }
        self.train_recovery = Some(FailedTrainingTake {
            take,
            text,
            pcm_16k,
        });
        let failed = self.train_recovery.as_ref().expect("retained take");
        let train = self.train.as_mut().expect("active session");
        let result = train.on_context_segment_complete(
            &failed.take.context,
            failed.take.retained_start,
            failed.take.end_sample,
            failed.take.logical_start,
            failed.take.truncated,
            failed.take.discontinuous,
            &failed.text,
            failed.pcm_16k.clone(),
            now,
        );
        match result {
            Ok(()) => self.train_recovery = None,
            Err(error) => self.pause_training(format!("Take was not saved: {error}")),
        }
    }

    pub(super) fn tick_training_commits(&mut self, now: u64) -> bool {
        if self.train_error.is_some() {
            return false;
        }
        let Some(train) = self.train.as_mut() else {
            return false;
        };
        match train.tick_commits(now) {
            Ok(saved) => !saved.is_empty(),
            Err(error) => {
                self.pause_training(format!("Pending take was not saved: {error}"));
                true
            }
        }
    }

    pub(super) fn training_action(&mut self, action: TrainingAction) {
        if self.train_error.is_some() {
            self.set_toast("Training is paused; unsaved takes retained · dictation continues");
            return;
        }
        let now = self.now_ms;
        let Some(train) = self.train.as_mut() else {
            return;
        };
        let result = match action {
            TrainingAction::Undo => train.undo_latest(now).map(|changed| {
                if changed {
                    "Went back — previous prompt restored to top".to_owned()
                } else {
                    "Nothing to undo yet".to_owned()
                }
            }),
            TrainingAction::Keep => train.force_keep(now).map(|count| {
                if count > 0 {
                    format!("Saved {count} pending take(s)")
                } else {
                    "Kept take — queued for save".to_owned()
                }
            }),
            TrainingAction::Skip => train.skip_top(now).map(|()| "Skipped prompt".to_owned()),
            TrainingAction::Redo => {
                train.redo_current();
                Ok("Re-armed top prompt".to_owned())
            }
            TrainingAction::CycleRate => {
                let rate = train.cycle_target_rate();
                Ok(format!(
                    "Read-rate → {} (hangover {} ms)",
                    rate.display_badge(),
                    train.hangover_ms()
                ))
            }
            TrainingAction::Hangover(delta) => Ok(format!(
                "Endpoint hangover → {} ms",
                train.adjust_hangover_ms(delta)
            )),
        };
        match result {
            Ok(notice) => self.set_toast(notice),
            Err(error) => self.pause_training(format!(
                "Training action failed; pending data retained: {error}"
            )),
        }
    }

    /// A clean q cannot claim success when training data is still unsavable.
    pub(super) fn finish_training(&mut self, now: u64) -> Result<(), String> {
        if let Some(error) = &self.train_error {
            return Err(format!(
                "Training stopped with unsaved or unverified data: {error}"
            ));
        }
        if let Some(train) = self.train.as_mut() {
            if let Err(error) = train.flush_pending(now) {
                self.pause_training(format!("Training final save failed: {error}"));
                return Err(self
                    .train_error
                    .clone()
                    .expect("recorded final save failure"));
            }
        }
        Ok(())
    }
}

impl TrainingTake {
    pub(super) fn freeze(
        context: TrainingContext,
        snapshot: &CommitSnapshot,
        discontinuous: bool,
    ) -> Self {
        Self {
            context,
            logical_start: snapshot.start_sample,
            retained_start: snapshot
                .end_sample
                .saturating_sub(snapshot.pcm.len() as u64),
            end_sample: snapshot.end_sample,
            truncated: snapshot.pcm_truncated,
            discontinuous,
        }
    }
}

#[cfg(test)]
#[path = "training_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "training_failure_tests.rs"]
mod failure_tests;
