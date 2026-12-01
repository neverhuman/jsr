//! Bounded, restartable prompt replenishment without changing historical capture rows.
use super::*;
use crate::bank::{ordinal_from_id, ContinuousPrompts, DataSplit};
use crate::ledger::MaterializedDataset;
use crate::text::{normalise_text, word_six_grams};
use std::path::Path;

const BATCH_SIZE: usize = 64;
const RESTART_LOOKBACK: u64 = 128;

#[derive(Debug)]
pub(super) struct ContinuousCurriculum {
    stream: ContinuousPrompts,
    known_texts: BTreeSet<String>,
    held_out_grams: BTreeSet<String>,
}

impl ContinuousCurriculum {
    pub(super) fn new(bank: &[PromptItem], history: &MaterializedDataset) -> Self {
        let high_water = history
            .captures
            .iter()
            .filter_map(|capture| ordinal_from_id(&capture.prompt_id))
            .chain(
                history
                    .skipped_prompt_ids
                    .iter()
                    .filter_map(|id| ordinal_from_id(id)),
            )
            .max();
        // Reconsider the last small window on restart; durable completion/skip sets
        // still exclude saved IDs. No cursor sidecar or ledger migration is needed.
        let start = high_water.map_or(0, |n| n.saturating_sub(RESTART_LOOKBACK));
        let mut out = Self {
            stream: ContinuousPrompts::new(start),
            known_texts: BTreeSet::new(),
            held_out_grams: BTreeSet::new(),
        };
        for prompt in bank {
            out.remember(&prompt.spoken_text, prompt.split);
        }
        for capture in &history.captures {
            out.remember(&capture.spoken_text, capture.split);
        }
        out
    }

    fn remember(&mut self, text: &str, split: DataSplit) {
        self.known_texts.insert(normalise_text(text));
        if split != DataSplit::Train {
            self.held_out_grams.extend(word_six_grams(text));
        }
    }

    pub(super) fn remember_prompt(&mut self, prompt: &PromptItem) {
        self.remember(&prompt.spoken_text, prompt.split);
    }

    pub(super) fn protect_held_out_history(&mut self, captures: &[CaptureRecord]) {
        for capture in captures
            .iter()
            .filter(|capture| capture.split != DataSplit::Train)
        {
            self.remember(&capture.spoken_text, capture.split);
        }
    }

    pub(super) fn is_exhausted(&self) -> bool {
        self.stream.is_exhausted()
    }

    fn replenish(&mut self, scheduler: &mut PromptScheduler) -> bool {
        scheduler.discard_finished_generated();
        // Bounded work even if a held-out import overlaps many generated variants.
        // An empty queue retries on the next tick, without arming a capture context.
        for _ in 0..2 {
            let candidates = self.stream.next_batch(BATCH_SIZE);
            let accepted: Vec<_> = candidates
                .into_iter()
                .filter(|prompt| {
                    prompt.split == DataSplit::Train
                        && !scheduler.knows_prompt(&prompt.id)
                        && !word_six_grams(&prompt.spoken_text)
                            .iter()
                            .any(|gram| self.held_out_grams.contains(gram))
                        && self.known_texts.insert(normalise_text(&prompt.spoken_text))
                })
                .collect();
            if !accepted.is_empty() {
                scheduler.add_prompts(accepted);
                return true;
            }
            if self.stream.is_exhausted() {
                break;
            }
        }
        false
    }
}

pub(super) fn load_bank(profile_dir: &Path) -> Result<Vec<PromptItem>, String> {
    let mut bank = builtin_starter_prompts();
    let path = storage::confined_path(profile_dir, Path::new("personal_bank.jsonl"))
        .map_err(|e| e.to_string())?;
    if !path.exists() {
        return Ok(bank);
    }
    let mut ids: BTreeSet<_> = bank.iter().map(|p| p.id.clone()).collect();
    let mut texts: BTreeSet<_> = bank
        .iter()
        .map(|p| normalise_text(&p.spoken_text))
        .collect();
    for line in std::fs::read_to_string(path)
        .map_err(|e| e.to_string())?
        .lines()
        .filter(|line| !line.trim().is_empty())
    {
        let prompt = crate::bank::parse_personal_prompt_json(line).map_err(|e| e.to_string())?;
        if !crate::bank::valid_prompt_split(prompt.tier, &prompt.family_id, prompt.split) {
            return Err("imported prompt has inconsistent family split".into());
        }
        if ids.insert(prompt.id.clone()) && texts.insert(normalise_text(&prompt.spoken_text)) {
            bank.push(prompt);
        }
    }
    Ok(bank)
}

impl TrainSession {
    pub(super) fn refill_queue(&mut self) {
        let mut in_q: BTreeSet<_> = self.queue.iter().map(|p| p.id.clone()).collect();
        while self.queue.len() < LOOKAHEAD_LEN {
            if let Some(prompt) = self.scheduler.next_prompt(&in_q) {
                in_q.insert(prompt.id.clone());
                self.queue.push_back(prompt);
            } else if !matches!(
                self.scheduler.category_focus(),
                crate::bank_gen::PromptCategory::AutoMix
                    | crate::bank_gen::PromptCategory::CoreEveryday
            ) || !self.curriculum.replenish(&mut self.scheduler)
            {
                break;
            }
        }
    }
}

#[cfg(test)]
#[path = "curriculum_tests.rs"]
mod tests;
