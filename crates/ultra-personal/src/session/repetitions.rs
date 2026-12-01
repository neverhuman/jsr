//! Two independent recordings per prompt, with reversible acceptance progress.
use super::*;

const REQUIRED_READS: u8 = 2;

impl TrainSession {
    /// The next read to record for the displayed prompt (`1/2`, then `2/2`).
    pub fn current_read_number(&self) -> u8 {
        self.top_prompt()
            .and_then(|prompt| self.accepted_reads.get(&prompt.id))
            .copied()
            .unwrap_or(0)
            .saturating_add(1)
            .min(REQUIRED_READS)
    }

    pub fn required_reads(&self) -> u8 {
        REQUIRED_READS
    }

    /// Logical acceptance happens before durable save. Each read still has its own
    /// attempt, PCM, Undo deadline and eventual utterance ID.
    pub(super) fn accept_read(&mut self, prompt: &PromptItem) -> u8 {
        self.curriculum.remember_prompt(prompt);
        let count = self.accepted_reads.entry(prompt.id.clone()).or_default();
        *count = count.saturating_add(1).min(REQUIRED_READS);
        let read = *count;
        if read == REQUIRED_READS {
            self.scheduler.mark_completed(prompt);
        } else {
            // A lookahead read becomes the displayed prompt for the second clip.
            self.queue.retain(|queued| queued.id != prompt.id);
            self.queue.push_front(prompt.clone());
        }
        read
    }

    /// Undo/cancellation reverses exactly one accepted clip, preserving any other
    /// accepted read and restoring the prompt only once.
    pub(super) fn restore_read(&mut self, prompt: PromptItem) {
        if let Some(count) = self.accepted_reads.get_mut(&prompt.id) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.accepted_reads.remove(&prompt.id);
            }
        }
        self.scheduler.mark_uncompleted(&prompt.id);
        self.scheduler.add_prompts(vec![prompt.clone()]);
        self.queue.retain(|queued| queued.id != prompt.id);
        self.queue.push_front(prompt);
        // Keep every context label visible in the three-slot renderer. Displaced
        // prompts remain scheduler candidates, including retired generated items.
        self.queue.truncate(LOOKAHEAD_LEN);
    }
}

#[cfg(test)]
#[path = "repetitions_tests.rs"]
mod tests;
