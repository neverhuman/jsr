//! Immutable prompt presentation and source fence lifecycle.
use super::*;

/// Immutable association frozen before a segment enters decoding/refinement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainingContext {
    pub session_id: String,
    pub generation: u64,
    pub attempt_id: u64,
    pub prompts: Vec<PromptItem>,
    pub target_rate: RateBucket,
    pub chain_revision_id: String,
    pub presented_attempt_id: u64,
    pub source_fence: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainingPhase {
    Arming,
    Read,
    Processing,
}

impl TrainSession {
    pub fn mark_source_ready(&mut self, source_fence: u64) {
        if self.presented_attempt_id == self.attempt_id && source_fence > 0 && !self.draining {
            self.source_fence = Some(source_fence);
        }
    }

    pub fn phase(&self) -> TrainingPhase {
        if self.processing {
            TrainingPhase::Processing
        } else if self.presented_attempt_id == self.attempt_id
            && self.source_fence.is_some()
            && !self.draining
        {
            TrainingPhase::Read
        } else {
            TrainingPhase::Arming
        }
    }

    pub fn capture_context(&self, source_fence: u64) -> Option<TrainingContext> {
        if self.draining
            || self.processing
            || self.match_state.is_mismatch()
            || self.presented_attempt_id != self.attempt_id
            || self.queue.is_empty()
        {
            return None;
        }
        Some(TrainingContext {
            session_id: self.session_id.clone(),
            generation: self.generation,
            attempt_id: self.attempt_id,
            prompts: self.queue.iter().cloned().collect(),
            target_rate: self.target_rate,
            chain_revision_id: self.profile.chain_revision_id.clone(),
            presented_attempt_id: self.presented_attempt_id,
            source_fence,
        })
    }

    fn context_matches(&self, context: &TrainingContext) -> bool {
        context.session_id == self.session_id
            && context.generation == self.generation
            && context.attempt_id == self.attempt_id
            && context.presented_attempt_id == self.attempt_id
            && context.chain_revision_id == self.profile.chain_revision_id
            && context.target_rate == self.target_rate
            && context.prompts == self.queue.iter().cloned().collect::<Vec<_>>()
    }

    pub fn mark_processing(&mut self, context: &TrainingContext) -> bool {
        if self.context_matches(context) {
            self.processing = true;
            true
        } else {
            false
        }
    }

    pub fn note_early_speech(&mut self) {
        self.last_notice = Some(TrainNotice {
            text: "Speech arrived before READ — please retry the displayed prompt".into(),
            is_warn: true,
        });
    }

    /// Invalidate all decoder results associated with the previous presentation.
    pub fn invalidate_contexts(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.attempt_id = self.attempt_id.wrapping_add(1);
        self.presented_attempt_id = 0;
        self.source_fence = None;
        self.processing = false;
        self.last_rejected = None;
        self.live_partial.clear();
    }

    /// Stop issuing new contexts while allowing the already frozen final to drain on normal q.
    pub fn begin_drain(&mut self) {
        self.draining = true;
    }

    /// Explicit Record return begins a fresh prompt epoch; input release/reopen is
    /// acknowledged by the source owner before supplying a new source fence.
    pub fn resume_recording(&mut self) {
        self.draining = false;
        self.invalidate_contexts();
    }

    /// Every Train exit and fatal/interrupt shutdown discards unsaved PCM and restores prompts once.
    pub fn cancel_unsaved(&mut self) {
        self.invalidate_contexts();
        self.draining = false;
        let pending = self.pending_saves.drain_all();
        for take in pending.into_iter().rev() {
            self.restore_read(take.prompt);
        }
        if let Some(top) = self.queue.front() {
            self.prefix_tracker.reset(top);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn on_context_segment_complete(
        &mut self,
        context: &TrainingContext,
        retained_start: u64,
        end: u64,
        logical_start: u64,
        truncated: bool,
        discontinuous: bool,
        hypothesis: &str,
        pcm_16k: Vec<i16>,
        now_ms: u64,
    ) -> Result<(), String> {
        if !self.context_matches(context) {
            self.last_notice = Some(TrainNotice {
                text: "Discarded stale or duplicate training result — retry the displayed prompt"
                    .into(),
                is_warn: true,
            });
            return Ok(());
        }
        if self
            .source_fence
            .is_none_or(|fence| context.source_fence < fence)
            || context.source_fence == 0
            || retained_start < context.source_fence
            || logical_start > retained_start
            || end.checked_sub(pcm_16k.len() as u64) != Some(retained_start)
            || truncated
            || discontinuous
            || pcm_16k.is_empty()
        {
            self.invalidate_contexts();
            self.note_early_speech();
            return Ok(());
        }
        self.processing = false;
        self.on_frozen_segment(context, hypothesis, pcm_16k, now_ms)?;
        // Each context is consumed once, including rejected takes; a retry needs a fresh presentation/fence.
        if self.attempt_id == context.attempt_id {
            let held = self.last_rejected.take();
            self.invalidate_contexts();
            self.last_rejected = held;
        }
        Ok(())
    }
}
