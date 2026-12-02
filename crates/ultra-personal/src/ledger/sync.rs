//! Verified append-only cursor synchronization; never trusts unchanged file length.
use super::*;

impl ProfileLedger {
    /// Refresh after an externally published append while retaining this handle's writer lease.
    /// A replaced prefix, malformed tail, uncertainty marker or changed historical WAV fails closed.
    pub fn sync_from_disk(&mut self) -> Result<(), LedgerError> {
        self.ensure_certain()?;
        self.verified_for_append().map(|_| ())
    }

    pub(super) fn verified_for_append(&mut self) -> Result<Vec<LedgerEntry>, LedgerError> {
        let entries = read_verified_entries(&self.ledger_path, Some(&self.profile_dir))?;
        if self.last_seq > 0 {
            let previous = usize::try_from(self.last_seq - 1)
                .ok()
                .and_then(|index| entries.get(index));
            if previous.is_none_or(|entry| entry.entry_sha256 != self.last_sha256) {
                return Err(LedgerError::Integrity(
                    "ledger history changed beneath its writer".into(),
                ));
            }
        }
        self.last_seq = entries.last().map_or(0, |entry| entry.seq);
        self.last_sha256 = entries
            .last()
            .map_or_else(|| "0".repeat(64), |entry| entry.entry_sha256.clone());
        Ok(entries)
    }
}
