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

    /// Close the current acquisition epoch at a recoverable hardware disconnect.
    /// Preserves model residency and monotonic coordinates so capture can reconnect.
    pub(crate) fn disconnect_input(&mut self, reason: String) -> Result<(), String> {
        if let Some(fatal) = &self.fatal {
            return Err(fatal.clone());
        }
        if self.disconnect_reason.is_some() {
            return Ok(());
        }
        if self.park_token.is_some() {
            return Err("cannot disconnect while input is parked".into());
        }
        if self.eof {
            return Err("cannot disconnect completed input".into());
        }
        self.eof = true;
        if self.state == ModelState::Sleeping {
            self.skip_to(self.journal.end());
        } else {
            self.transition(ModelState::Draining);
        }
        if self.cursor == self.journal.end() && self.in_flight_end.is_none() {
            self.ended_at = Some(Instant::now());
        }
        self.disconnect_reason = Some(reason);
        self.disconnect_boundary_taken = false;
        Ok(())
    }

    /// Called by the sole inference consumer once all pre-disconnect chunks finish.
    pub(crate) fn take_disconnect_boundary(&mut self) -> Option<String> {
        if self.cursor != self.journal.end()
            || self.in_flight_end.is_some()
            || self.disconnect_boundary_taken
        {
            return None;
        }
        let reason = self.disconnect_reason.clone()?;
        self.disconnect_boundary_taken = true;
        Some(reason)
    }

    pub(crate) fn can_reconnect(&self) -> bool {
        self.fatal.is_none()
            && self.disconnect_reason.is_some()
            && self.disconnect_boundary_taken
            && self.cursor == self.journal.end()
            && self.in_flight_end.is_none()
    }

    pub(crate) fn reconnect_input(&mut self) -> Result<(), String> {
        if !self.can_reconnect() {
            return Err("disconnect boundary is not drained".into());
        }
        let end = self.journal.end();
        self.journal.clear_retained();
        self.detectors = detectors::Detectors::default();
        self.detector_epoch_start = end;
        self.eof = false;
        self.disconnect_reason = None;
        self.disconnect_boundary_taken = false;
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

    pub(crate) fn park_disconnected_input(&mut self, token: u64) -> Result<(), String> {
        if token == 0 {
            return Err("park token must be nonzero".into());
        }
        if !self.can_reconnect() {
            return Err("disconnect boundary is not drained".into());
        }
        self.disconnect_reason = None;
        self.disconnect_boundary_taken = false;
        self.park_token = Some(token);
        self.park_boundary_taken = false;
        Ok(())
    }

    pub(crate) fn finish_disconnected_input(&mut self) -> Result<(), String> {
        self.disconnect_reason = None;
        self.disconnect_boundary_taken = false;
        self.finish_input()
    }
}

#[cfg(test)]
#[path = "park_tests.rs"]
mod tests;
