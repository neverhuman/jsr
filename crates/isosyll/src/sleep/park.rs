//! Temporary drain boundaries preserve model residency and absolute source time.

use super::*;

impl Route {
    pub(crate) fn park_input(&mut self, token: u64) -> Result<(), String> {
        if token == 0 {
            return Err("park token must be nonzero".into());
        }
        if let Some(current) = self.park_token {
            return if current == token {
                Ok(())
            } else {
                Err("another park is active".into())
            };
        }
        if self.eof {
            return Err("cannot park completed input".into());
        }
        // Reuse detector-only tail padding and short-chunk draining. is_done
        // distinguishes this temporary boundary from permanent input completion.
        self.finish_input()?;
        self.park_token = Some(token);
        self.park_boundary_taken = false;
        Ok(())
    }

    /// Called by the sole inference consumer, after its final copied chunk completes.
    pub(crate) fn take_park_boundary(&mut self) -> Option<u64> {
        if self.cursor != self.journal.end()
            || self.in_flight_end.is_some()
            || self.park_boundary_taken
        {
            return None;
        }
        let token = self.park_token?;
        self.park_boundary_taken = true;
        Some(token)
    }

    pub(crate) fn resume_input(&mut self, token: u64) -> Result<(), String> {
        self.can_resume(token)?;
        let end = self.journal.end();
        self.journal.clear_retained();
        self.detectors = detectors::Detectors::default();
        self.detector_epoch_start = end;
        self.eof = false;
        self.park_token = None;
        self.park_boundary_taken = false;
        self.ended_at = None;
        self.pending_wake = None;
        self.last_detector_activity = end;
        self.last_model_activity = end;
        self.speech_armed = false;
        self.begin_epoch = true;
        self.transition(if self.enabled && !self.detector_failed {
            ModelState::Sleeping
        } else {
            ModelState::Active
        });
        Ok(())
    }

    pub(crate) fn can_resume(&self, token: u64) -> Result<(), String> {
        if self.fatal.is_some()
            || self.park_token != Some(token)
            || !self.park_boundary_taken
            || self.cursor != self.journal.end()
            || self.in_flight_end.is_some()
        {
            return Err("source park token/boundary does not match".into());
        }
        Ok(())
    }

    pub(crate) fn finish_parked_input(&mut self) -> Result<(), String> {
        self.park_token = None;
        self.park_boundary_taken = false;
        self.finish_input()
    }
}

#[cfg(test)]
#[path = "park_tests.rs"]
mod tests;
