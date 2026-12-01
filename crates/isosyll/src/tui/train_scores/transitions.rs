//! Nonblocking admission and retry of output/lease transitions.
use super::*;
impl TrainScoresState {
    /// Ownership transfer follows source/refinement drain, input release and remaining capture Undo windows.
    pub fn accept_parked(
        &mut self,
        token: u64,
        session: TrainSession,
    ) -> Result<(), Box<TrainSession>> {
        if token != self.token || !self.holding {
            return Err(Box::new(session));
        }
        match self.worker.priority.try_send(Work::Park {
            token,
            session: Box::new(session),
        }) {
            Ok(()) => Ok(()),
            Err(error) => {
                self.error = Some(
                    match &error {
                        crossbeam_channel::TrySendError::Full(_) => {
                            "Review queue busy; recording state retained for retry"
                        }
                        _ => "Review worker unavailable; recording state retained",
                    }
                    .into(),
                );
                match error.into_inner() {
                    Work::Park { session, .. } => Err(session),
                    _ => unreachable!(),
                }
            }
        }
    }
    pub fn request_resume(&mut self, record: bool) {
        if !self.holding {
            return;
        }
        if self.returning {
            if self.resume_retry_ready {
                self.resume_retry_ready = false;
                self.phase = "Retrying fresh input epoch".into();
                self.requests.push_back(ReviewRequest::ResumeReady {
                    token: self.token,
                    record,
                });
            }
            return;
        }
        if let Some((_, requested_record)) = self.pending_resume.as_mut() {
            // c/p may change the requested mode, and q always chooses no
            // recording, but repeated ticks must retain the original stop/tail.
            *requested_record = record;
            return;
        }
        self.open = false;
        self.phase = "Stopping output and waiting for playback tail".into();
        self.resume_when_parked = Some(record);
        self.retry_commands();
    }
    pub(super) fn stop_output(&mut self) -> bool {
        match self.player.stop() {
            Ok(_) => {
                self.stop_retry = false;
                true
            }
            Err(message) => {
                self.stop_retry = true;
                self.error = Some(message);
                false
            }
        }
    }
    pub(super) fn send_work(&mut self, work: Work) -> bool {
        match self.worker.send.try_send(work) {
            Ok(()) => true,
            Err(error) => {
                self.error = Some(
                    match error {
                        crossbeam_channel::TrySendError::Full(_) => {
                            "Review queue busy; action not accepted; choose it again"
                        }
                        _ => "Review worker unavailable; action not accepted",
                    }
                    .into(),
                );
                false
            }
        }
    }
    pub(super) fn retry_commands(&mut self) {
        if self.parked && !self.returning && !self.player.armed_for(self.token) {
            if let Err(message) = self.player.arm(self.token) {
                self.error = Some(message);
                return;
            }
        }
        if let Some(record) = self
            .resume_when_parked
            .filter(|_| self.parked && self.player.armed_for(self.token))
        {
            match self.player.stop() {
                Ok(generation) => {
                    self.pending_resume = Some((generation, record));
                    self.resume_when_parked = None;
                    self.output_drained = false;
                    self.stop_retry = false;
                }
                Err(message) => self.error = Some(message),
            }
        } else if self.stop_retry && self.pending_resume.is_none() && !self.returning {
            self.stop_output();
        }
        if self.output_drained
            && self.pending_resume.is_some()
            && !self.returning
            && !self.mutation_pending
        {
            match self.worker.priority.try_send(Work::Return(self.token)) {
                Ok(()) => self.returning = true,
                Err(error) => self.error = Some(match error { crossbeam_channel::TrySendError::Full(_) => "Review return queue busy; drained output and session retained for retry", _ => "Review worker unavailable; session remains parked" }.into()),
            }
        }
    }
}
