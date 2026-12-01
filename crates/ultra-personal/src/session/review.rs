//! Explicit recording withdrawal and exact-prompt recall while capture is parked.
use super::*;
use crate::bank::DataSplit;

impl TrainSession {
    /// Withdraw from future datasets only; historical ledger rows and WAVs remain retained.
    pub fn withdraw_capture(
        &mut self,
        utt_id: &str,
        reason: &str,
        _now_ms: u64,
    ) -> Result<Option<CaptureRecord>, String> {
        let materialized = self
            .ledger
            .materialize()
            .map_err(|error| error.to_string())?;
        let Some(record) = materialized
            .captures
            .into_iter()
            .find(|record| record.utt_id == utt_id)
        else {
            return Ok(None);
        };
        if record.split != DataSplit::Train {
            return Err("Held-out recordings cannot be changed through recording review".into());
        }
        self.ledger
            .append_undo(
                &record.utt_id,
                &record.prompt_id,
                reason,
                storage::unix_ms().map_err(|error| error.to_string())?,
            )
            .map_err(|error| error.to_string())?;
        if let Some(count) = self.counts_by_rate.get_mut(&record.rate.measured_bucket) {
            *count = count.saturating_sub(1);
        }
        if self.recent_saved.iter().any(|saved| saved.utt_id == utt_id) {
            self.session_saved = self.session_saved.saturating_sub(1);
        }
        self.recent_saved.retain(|saved| saved.utt_id != utt_id);
        self.last_notice = Some(TrainNotice {
            text: "Withdrew recording from future datasets; original WAV retained".into(),
            is_warn: false,
        });
        Ok(Some(record))
    }

    /// Recall the stored immutable prompt, including its original ID, family and
    /// partition. Do not feed the stored family ID back through the family hash.
    pub fn rerecord_capture(&mut self, utt_id: &str, now_ms: u64) -> Result<bool, String> {
        let Some(record) = self.withdraw_capture(utt_id, "rerecord_from_review", now_ms)? else {
            return Ok(false);
        };
        let prompt = PromptItem {
            id: record.prompt_id,
            tier: record.tier,
            family_id: record.family_id,
            source: "rerecord".into(),
            display_text: record.display_text,
            spoken_text: record.spoken_text,
            critical_spans: Vec::new(),
            split: record.split,
            sampling: record.sampling,
        };
        self.restore_read(prompt.clone());
        self.invalidate_contexts();
        self.prefix_tracker.reset(&prompt);
        self.last_notice = Some(TrainNotice {
            text: "Exact prompt restored for a fresh recording; original WAV retained".into(),
            is_warn: false,
        });
        Ok(true)
    }
}

#[cfg(test)]
#[path = "review_tests.rs"]
mod tests;
