//! Inbox decisions and verified review PCM; durable ledger WAVs are never pruned.
use super::*;

impl LiveInboxStore {
    /// Owned, strictly verified original PCM for an explicit off-UI review action.
    pub fn verified_clip_pcm(&self, clip_id: &str) -> Result<Vec<i16>, String> {
        let capture = self.find_capture(clip_id)?;
        let admitted = self
            .decisions
            .get(clip_id)
            .and_then(|(_, _, id, _)| id.as_deref());
        io_store::verified_clip_pcm(&self.profile_dir, &capture, admitted)
    }
    pub fn discard_clip(
        &mut self,
        clip_id: &str,
        decided_by: DecidedBy,
        now_ms: u64,
    ) -> Result<(), String> {
        let cap = self.find_capture(clip_id)?;
        self.record_decision(
            &cap,
            LiveClipDecision::Discarded,
            "",
            None,
            decided_by,
            now_ms,
        )
        .map_err(|e| e.to_string())
    }

    /// Reopen a decided clip: tombstones any ledger record and logs `Reopened`.
    pub fn reopen_clip(
        &mut self,
        ledger: &mut ProfileLedger,
        clip_id: &str,
        now_ms: u64,
    ) -> Result<(), String> {
        let (dec, prev_txt, utt_id, _) = self
            .decisions
            .get(clip_id)
            .cloned()
            .ok_or_else(|| format!("clip '{clip_id}' has no decision to undo"))?;
        if let Some(uid) = utt_id {
            let prompt_id = io_store::stored_prompt_id(ledger, &uid)?;
            ledger
                .append_undo(&uid, &prompt_id, "live_diff_undo", now_ms)
                .map_err(|e| e.to_string())?;
        }
        let ev = LiveInboxEvent::Reopened {
            clip_id: clip_id.to_owned(),
            at_ms: now_ms,
        };
        io_store::append_inbox_event(&self.inbox_path, ev).map_err(|e| e.to_string())?;
        self.decisions.remove(clip_id);
        self.reopened_clips.insert(clip_id.to_owned());
        if dec == LiveClipDecision::AutoAdmitted {
            if let Some(c) = self.auto_phrase_counts.get_mut(&normalise_text(&prev_txt)) {
                *c = c.saturating_sub(1);
            }
        }
        Ok(())
    }

    /// Compatibility notification: count decided captures retained on disk; never delete their audio.
    pub fn prune_decided_wavs(&self, keep_clip_id: Option<&str>) -> usize {
        self.captures
            .iter()
            .filter(|cap| {
                self.decisions.contains_key(&cap.clip_id)
                    && keep_clip_id != Some(cap.clip_id.as_str())
            })
            .count()
    }

    pub(super) fn record_decision(
        &mut self,
        cap: &LiveClipCapture,
        decision: LiveClipDecision,
        admitted_text: &str,
        admitted_utt_id: Option<String>,
        decided_by: DecidedBy,
        at_ms: u64,
    ) -> io::Result<()> {
        crate::storage::check_failure("live_decision_append")?;
        io_store::append_inbox_event(
            &self.inbox_path,
            LiveInboxEvent::Decision {
                clip_id: cap.clip_id.clone(),
                audio_sha256: cap.audio_sha256.clone(),
                decision,
                admitted_text: admitted_text.to_owned(),
                admitted_utt_id: admitted_utt_id.clone(),
                decided_by,
                at_ms,
            },
        )?;
        if let Some((LiveClipDecision::AutoAdmitted, prev_txt, _, _)) =
            self.decisions.get(&cap.clip_id)
        {
            if let Some(c) = self.auto_phrase_counts.get_mut(&normalise_text(prev_txt)) {
                *c = c.saturating_sub(1);
            }
        }
        if decision == LiveClipDecision::AutoAdmitted {
            *self
                .auto_phrase_counts
                .entry(normalise_text(admitted_text))
                .or_insert(0) += 1;
        }
        self.reopened_clips.remove(&cap.clip_id);
        self.decisions.insert(
            cap.clip_id.clone(),
            (
                decision,
                admitted_text.to_owned(),
                admitted_utt_id,
                decided_by,
            ),
        );
        Ok(())
    }
}
