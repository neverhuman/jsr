//! Lazy, original read-verbatim curriculum. Version one is immutable: template,
//! vocabulary and slot order, permutation, family hints and IDs must not change.
//! Extend the curriculum with a new version rather than reinterpreting old IDs.

use super::{assign_split, DataSplit, PromptItem, PromptTier};
use crate::text::{normalise_text, sha256_hex};

mod frames;
mod phrases;
mod scenes;
mod technical;
mod vocabulary;

/// Exclusive raw-ordinal ceiling. Slots interleave sixteen structures and include
/// held-out families and padding after shorter structures run out. This is not
/// the count of available prompts; batches jump over those slots without scanning.
pub const GENERATOR_CAPACITY: u64 = 16 * 524_288;

/// A restartable cursor; construction never allocates the complete curriculum.
#[derive(Debug, Clone)]
pub struct ContinuousPrompts {
    next_ordinal: u64,
    admitted: [bool; 16],
}

impl ContinuousPrompts {
    pub fn new(start_ordinal: u64) -> Self {
        Self {
            next_ordinal: start_ordinal.min(GENERATOR_CAPACITY),
            admitted: std::array::from_fn(|frame| training_family(frames::FAMILIES[frame])),
        }
    }

    /// Return at most `limit` training prompts, skipping held-out families.
    /// An empty positive-size batch means exhaustion; a zero limit is a no-op.
    pub fn next_batch(&mut self, limit: usize) -> Vec<PromptItem> {
        let mut batch = Vec::with_capacity(limit.min(64));
        while batch.len() < limit {
            let Some(ordinal) = self.next_live_ordinal() else {
                self.next_ordinal = GENERATOR_CAPACITY;
                break;
            };
            self.next_ordinal = ordinal + 1;
            if let Some(item) = prompt_at(ordinal) {
                batch.push(item);
            }
        }
        batch
    }

    pub fn is_exhausted(&self) -> bool {
        self.next_live_ordinal().is_none()
    }

    /// At most sixteen comparisons, even at the padded tail or after held-out
    /// structures exhaust. No unbounded ordinal scan runs on the caller's thread.
    fn next_live_ordinal(&self) -> Option<u64> {
        let round = self.next_ordinal / 16;
        let frame_start = self.next_ordinal % 16;
        frames::COUNTS
            .iter()
            .enumerate()
            .filter_map(|(frame, &count)| {
                let next_round = round + u64::from((frame as u64) < frame_start);
                (self.admitted[frame] && next_round < count)
                    .then_some(next_round * 16 + frame as u64)
            })
            .min()
    }
}

/// Recognize only canonical version-one IDs, including their content checksum.
/// Unrelated, malformed, out-of-range and held-out IDs cannot move a restart cursor.
pub fn ordinal_from_id(id: &str) -> Option<u64> {
    let suffix = id.strip_prefix("p_c1_")?;
    let (ordinal, digest) = suffix.split_once('_')?;
    if ordinal.len() != 16 || digest.len() != 12 {
        return None;
    }
    let ordinal = u64::from_str_radix(ordinal, 16).ok()?;
    let item = prompt_at(ordinal)?;
    (item.id == id).then_some(ordinal)
}

fn slot<'a>(choices: &'a [&'a str], index: &mut u64) -> &'a str {
    let radix = choices.len() as u64;
    let selected = choices[(*index % radix) as usize];
    *index /= radix;
    selected
}

fn training_family(family: &str) -> bool {
    let hint = format!("continuous-reading-v1:{family}");
    let family_id = format!("fam_{}", &sha256_hex(hint.as_bytes())[..10]);
    assign_split(&family_id) == DataSplit::Train
}

fn prompt_at(ordinal: u64) -> Option<PromptItem> {
    let (text, family) = frames::sentence_at(ordinal)?;
    // Every variant of this structure keeps the same family. A held-out family
    // is skipped, never renamed or salted until it lands in the training split.
    let family_hint = format!("continuous-reading-v1:{family}");
    let mut item = PromptItem::new(
        PromptTier::CorePhonetic,
        format!("generated_reading_v1:{ordinal}"),
        &text,
        &text,
        Some(&family_hint),
    );
    if assign_split(&item.family_id) != DataSplit::Train {
        return None;
    }
    let digest = sha256_hex(normalise_text(&text).as_bytes());
    item.id = format!("p_c1_{ordinal:016x}_{}", &digest[..12]);
    Some(item)
}

#[cfg(test)]
#[path = "continuous/continuous_tests.rs"]
mod tests;
