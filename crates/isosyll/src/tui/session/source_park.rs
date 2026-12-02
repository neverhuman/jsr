//! Token admission is independent of device and inference timing.

#[derive(Default)]
pub(super) struct SourcePark {
    token: Option<u64>,
    drained: bool,
}

impl SourcePark {
    pub(super) fn request(&mut self, token: u64) -> Result<bool, String> {
        if token == 0 {
            return Err("park token must be nonzero".into());
        }
        if let Some(current) = self.token {
            return if current == token {
                Ok(false)
            } else {
                Err("another source park is active".into())
            };
        }
        self.token = Some(token);
        self.drained = false;
        Ok(true)
    }
    pub(super) fn active(&self) -> bool {
        self.token.is_some()
    }
    pub(super) fn parked(&self) -> bool {
        self.token.is_some() && self.drained
    }
    pub(super) fn drain_complete(&mut self) -> Option<u64> {
        self.drained = self.token.is_some();
        self.token
    }
    pub(super) fn can_resume(&self, token: u64) -> Result<(), String> {
        if self.parked() && self.token == Some(token) {
            Ok(())
        } else {
            Err("resume does not match a drained source park".into())
        }
    }
    pub(super) fn clear(&mut self) {
        self.token = None;
        self.drained = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_stale_and_early_controls_cannot_open_a_source() {
        let mut park = SourcePark::default();
        assert!(park.request(0).is_err());
        for token in 1..=4 {
            assert!(park.request(token).unwrap());
            assert!(!park.request(token).unwrap());
            assert!(park.can_resume(token).is_err());
            assert!(park.request(token + 1).is_err());
            assert_eq!(park.drain_complete(), Some(token));
            assert!(park.can_resume(token + 1).is_err());
            assert!(park.can_resume(token).is_ok());
            park.clear();
            assert!(!park.active());
        }
    }

    #[test]
    fn refinement_fifo_cannot_ack_park_before_frozen_training_result() {
        use crate::tui::session::{final_worker, RefineOutput, TapControl, Wire};
        use crate::tui::training::TrainingTake;
        use crossbeam_channel::bounded;
        use std::sync::{atomic::AtomicBool, Arc};
        use ultra_engine::commit::CommitSnapshot;
        use ultra_personal::{RateBucket, TrainingContext};

        let (tx, rx) = bounded(16);
        let (started_tx, started) = bounded(1);
        let (release_tx, release) = bounded(1);
        let (queue, handle) = final_worker(
            tx,
            Arc::new(AtomicBool::new(false)),
            Arc::new(TapControl::new(0, 0)),
            move |_| {
                started_tx.send(()).unwrap();
                release.recv().unwrap();
                Ok(RefineOutput {
                    text: "synthetic".into(),
                    wall_ms: 1.0,
                    trace: None,
                    words: Vec::new(),
                })
            },
        );
        let snapshot = CommitSnapshot {
            provisional: String::new(),
            pcm: vec![0; 320],
            pcm_truncated: false,
            start_sample: 0,
            end_sample: 320,
            forced_advances: 0,
        };
        let context = TrainingContext {
            session_id: "synthetic".into(),
            generation: 1,
            attempt_id: 1,
            prompts: Vec::new(),
            target_rate: RateBucket::Normal,
            chain_revision_id: "synthetic".into(),
            presented_attempt_id: 1,
            source_fence: 0,
        };
        let take = TrainingTake::freeze(context, &snapshot, false);
        queue.submit_training(0, snapshot, Some(take)).unwrap();
        started.recv().unwrap();
        queue.park_fence(41).unwrap();
        assert!(
            rx.try_recv().is_err(),
            "blocked refinement must withhold acknowledgement"
        );
        release_tx.send(()).unwrap();
        drop(queue);
        handle.join().unwrap();
        let events: Vec<_> = rx.try_iter().collect();
        let training = events
            .iter()
            .position(|event| matches!(event, Wire::TrainSegment { .. }))
            .unwrap();
        let parked = events
            .iter()
            .position(|event| matches!(event, Wire::Parked(41)))
            .unwrap();
        assert!(training < parked);
    }
}
