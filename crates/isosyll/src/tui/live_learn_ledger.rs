//! Borrow the current recording lease or acquire one only for a single inbox operation.
use super::LiveLearnState;
use ultra_personal::{LiveInboxStore, ProfileLedger, TrainSession};

impl LiveLearnState {
    pub(super) fn with_ledger<R>(
        &mut self,
        session: Option<&mut TrainSession>,
        operation: impl FnOnce(&mut LiveInboxStore, &mut ProfileLedger) -> Result<R, String>,
    ) -> Result<R, String> {
        let profile = self
            .profile_id
            .as_deref()
            .ok_or("Live Learn profile unavailable")?;
        let chain = self
            .chain_revision_id
            .as_deref()
            .ok_or("Live Learn capture chain unavailable")?;
        let inbox = self.inbox.as_mut().ok_or("Live Learn inbox unavailable")?;
        let apply = |ledger: &mut ProfileLedger| {
            let value = operation(inbox, ledger)?;
            self.profile_train_count = ledger
                .materialize()
                .map_err(|e| e.to_string())?
                .captures
                .len();
            Ok(value)
        };
        if let Some(session) = session {
            session.with_live_inbox_ledger(profile, chain, apply)
        } else {
            let dir = self
                .profile_dir
                .as_ref()
                .ok_or("Live Learn profile unavailable")?;
            let mut ledger = ProfileLedger::open(dir).map_err(|e| e.to_string())?;
            apply(&mut ledger)
        }
    }
}
