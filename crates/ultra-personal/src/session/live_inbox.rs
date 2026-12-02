//! Bounded supervised inbox mutation borrows the session's sole writer without an epoch change.
use super::*;

impl TrainSession {
    pub fn with_live_inbox_ledger<R>(
        &mut self,
        profile_id: &str,
        chain_revision_id: &str,
        operation: impl FnOnce(&mut ProfileLedger) -> Result<R, String>,
    ) -> Result<R, String> {
        if self.profile.profile_id != profile_id
            || self.profile.chain_revision_id != chain_revision_id
            || self.profile.device != self.live_device
            || self.live_device.chain_revision_id() != chain_revision_id
        {
            return Err(
                "live inbox mutation does not match the training microphone profile/chain".into(),
            );
        }
        self.ledger
            .ensure_certain()
            .map_err(|error| error.to_string())?;
        operation(&mut self.ledger)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_profile_chain_required_and_session_writer_remains_resident() {
        let tmp = tempfile::tempdir().unwrap();
        let store = ProfileStore::new(tmp.path().canonicalize().unwrap());
        let device = DeviceIdentity {
            os: "fixture".into(),
            backend: "mic".into(),
            device_id: Some("stable".into()),
            device_name: "fixture".into(),
            sample_rate_hz: 48_000,
            channels: 1,
            sample_format: "f32".into(),
            channel_policy: "mono".into(),
        };
        let profile = store
            .open_or_create_for_device("speaker", device.clone(), 1)
            .unwrap();
        let mut session = TrainSession::open(
            store,
            "speaker",
            device,
            Some(&profile.profile_id),
            RateBucket::Normal,
            None,
            2,
        )
        .unwrap();
        let touched = std::cell::Cell::new(false);
        assert!(session
            .with_live_inbox_ledger("foreign", &profile.chain_revision_id, |_| {
                touched.set(true);
                Ok(())
            })
            .is_err());
        assert!(session
            .with_live_inbox_ledger(&profile.profile_id, "foreign", |_| {
                touched.set(true);
                Ok(())
            })
            .is_err());
        assert!(!touched.get());
        let pending = session.pending_saves().len();
        session
            .with_live_inbox_ledger(&profile.profile_id, &profile.chain_revision_id, |ledger| {
                ledger
                    .append_skip("supervised-fixture", 3)
                    .map_err(|error| error.to_string())
            })
            .unwrap();
        assert!(ProfileLedger::open(session.profile_dir()).is_err());
        assert_eq!(session.pending_saves().len(), pending);
        assert!(session
            .ledger
            .materialize()
            .unwrap()
            .skipped_prompt_ids
            .contains("supervised-fixture"));
    }
}
