//! Source-coordinate speech routing for the existing live/endpointer policy.
//!
//! Acquisition owns detection and the journal; inference takes a bounded copy and
//! releases the caller's lock before accepting PCM. A sleeping consumer blocks on
//! the orchestrator's coalesced notification rather than polling this module.
#![forbid(unsafe_code)]

mod detectors;
mod journal;
mod panic_recovery;
mod park;
mod types;

pub(crate) use panic_recovery::is_recoverable as detector_panic_is_recoverable;
#[cfg(test)]
pub(crate) use panic_recovery::panicking_route_for_test;
pub use types::{Chunk, ModelState, SleepStats, WakeReason, WakeRecord};

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use detectors::Detection;
use journal::Journal;

pub const JOURNAL_SAMPLES: usize = 30 * 16_000;
pub const REPLAY_SAMPLES: u64 = 16_000;
pub const QUIET_SAMPLES: u64 = 32_000;
pub const CHUNK_SAMPLES: usize = 320;

pub struct Route {
    journal: Journal,
    detectors: detectors::Detectors,
    enabled: bool,
    detector_failed: bool,
    detector_epoch_start: u64,
    state: ModelState,
    state_since: Instant,
    state_durations: [Duration; 5],
    cursor: u64,
    last_forwarded_end: u64,
    forwarded: u64,
    skipped: u64,
    last_detector_activity: u64,
    last_model_activity: u64,
    speech_armed: bool,
    begin_epoch: bool,
    in_flight_end: Option<u64>,
    eof: bool,
    park_token: Option<u64>,
    park_boundary_taken: bool,
    disconnect_reason: Option<String>,
    disconnect_boundary_taken: bool,
    wake_count: u64,
    last_wake: Option<WakeReason>,
    pending_wake: Option<(u64, WakeReason, Instant)>,
    wake_records: VecDeque<WakeRecord>,
    warning: Option<String>,
    fatal: Option<String>,
    max_backlog: u64,
    high_water: usize,
    ended_at: Option<Instant>,
}

impl Route {
    pub fn new(enabled: bool) -> Self {
        Self {
            journal: Journal::new(JOURNAL_SAMPLES),
            detectors: detectors::Detectors::default(),
            enabled,
            detector_failed: false,
            detector_epoch_start: 0,
            state: if enabled {
                ModelState::Sleeping
            } else {
                ModelState::Active
            },
            state_since: Instant::now(),
            state_durations: [Duration::ZERO; 5],
            cursor: 0,
            last_forwarded_end: 0,
            forwarded: 0,
            skipped: 0,
            last_detector_activity: 0,
            last_model_activity: 0,
            speech_armed: false,
            begin_epoch: enabled,
            in_flight_end: None,
            eof: false,
            park_token: None,
            park_boundary_taken: false,
            disconnect_reason: None,
            disconnect_boundary_taken: false,
            wake_count: 0,
            last_wake: None,
            pending_wake: None,
            wake_records: VecDeque::with_capacity(256),
            warning: None,
            fatal: None,
            max_backlog: 0,
            high_water: 0,
            ended_at: None,
        }
    }

    fn transition(&mut self, state: ModelState) {
        if state != self.state {
            self.state_durations[self.state.index()] += self.state_since.elapsed();
            self.state_since = Instant::now();
            self.state = state;
        }
    }

    fn skip_to(&mut self, cursor: u64) {
        debug_assert!(cursor >= self.cursor);
        self.skipped += cursor - self.cursor;
        self.cursor = cursor;
    }

    fn wake(&mut self, reason: WakeReason) {
        if self.state == ModelState::Sleeping {
            // These bounds are in original capture coordinates, never ASR-local time.
            let start = self.next_wake_start();
            self.skip_to(start);
            self.begin_epoch = true;
            self.wake_count += 1;
            self.last_wake = Some(reason);
            self.pending_wake = Some((self.journal.end(), reason, Instant::now()));
            self.transition(ModelState::Waking);
        }
    }

    /// Earliest PCM the next wake can replay, in absolute capture coordinates.
    /// The training presentation bridge reads this without waking or decoding.
    pub(crate) fn next_wake_start(&self) -> u64 {
        self.journal
            .base()
            .max(self.journal.end().saturating_sub(REPLAY_SAMPLES))
            .max(self.last_forwarded_end)
            .max(self.cursor)
    }

    fn detection(&mut self, detection: Detection) {
        let reason = match (detection.earshot, detection.sentinel) {
            (true, true) => Some(WakeReason::Both),
            (true, false) => Some(WakeReason::Earshot),
            (false, true) => Some(WakeReason::Sentinel),
            (false, false) => detection
                .startup_audible
                .then_some(WakeReason::StartupAudible),
        };
        if let Some(reason) = reason {
            self.last_detector_activity = self.journal.end();
            self.wake(reason);
        }
    }

    fn detector_fallback(&mut self, reason: String) {
        self.detector_failed = true;
        self.warning = Some(format!(
            "speech detector failed; continuous ASR enabled: {reason}"
        ));
        // Already skipped silence stays skipped, but every still-pending retained
        // source sample is replayed. Future samples are all required.
        if self.state == ModelState::Sleeping {
            self.begin_epoch = true;
            self.wake_count += 1;
            self.last_wake = Some(WakeReason::DetectorFailure);
            self.pending_wake = Some((
                self.journal.end(),
                WakeReason::DetectorFailure,
                Instant::now(),
            ));
            self.transition(ModelState::Waking);
        }
    }

    /// Append captured real PCM. A required unread sample is never overwritten.
    pub fn ingest(&mut self, pcm: &[i16]) -> Result<(), String> {
        if self.eof {
            return Err("audio received after end of input".into());
        }
        if let Some(reason) = &self.fatal {
            return Err(reason.clone());
        }
        for &sample in pcm {
            let new_end = self
                .journal
                .end()
                .checked_add(1)
                .ok_or("capture sample counter exhausted")?;
            let new_base = new_end.saturating_sub(self.journal.capacity() as u64);
            if self.state != ModelState::Sleeping && new_base > self.cursor {
                let reason = format!("speech journal full: required unread sample {} would be overwritten; input stopped incomplete", self.cursor);
                self.fail(reason.clone());
                return Err(reason);
            }
            self.journal.push(sample)?;
            if self.enabled && !self.detector_failed {
                match self.detectors.push(
                    sample,
                    self.journal.end().saturating_sub(self.detector_epoch_start),
                ) {
                    Ok(detection) => self.detection(detection),
                    Err(reason) => self.detector_fallback(reason),
                }
            }
            if self.state == ModelState::Sleeping {
                let retain = self
                    .journal
                    .end()
                    .saturating_sub(REPLAY_SAMPLES)
                    .max(self.cursor);
                self.skip_to(retain);
            }
            self.high_water = self.high_water.max(self.journal.len());
            self.max_backlog = self.max_backlog.max(self.journal.end() - self.cursor);
        }
        Ok(())
    }

    /// EOF padding affects detector state only. It is never journaled or forwarded.
    pub fn finish_input(&mut self) -> Result<(), String> {
        if let Some(reason) = &self.fatal {
            return Err(reason.clone());
        }
        if self.eof {
            return Ok(());
        }
        if self.enabled && !self.detector_failed {
            match self.detectors.finish() {
                Ok(detection) => self.detection(detection),
                Err(reason) => self.detector_fallback(reason),
            }
            if self.state == ModelState::Sleeping && self.journal.audible_tail(1_280) {
                self.wake(WakeReason::EofAudible);
            }
        }
        self.eof = true;
        if self.state == ModelState::Sleeping {
            self.skip_to(self.journal.end());
        }
        self.transition(ModelState::Draining);
        if self.cursor == self.journal.end() && self.in_flight_end.is_none() {
            self.ended_at = Some(Instant::now());
        }
        Ok(())
    }

    /// One inference consumer only. Complete the previous copy before taking another.
    pub fn next_chunk(&mut self) -> Result<Option<Chunk>, String> {
        if let Some(reason) = &self.fatal {
            return Err(reason.clone());
        }
        if self.in_flight_end.is_some() {
            return Err("previous speech chunk is still in flight".into());
        }
        if self.state == ModelState::Sleeping || self.cursor == self.journal.end() {
            return Ok(None);
        }
        let len = (self.journal.end() - self.cursor).min(CHUNK_SAMPLES as u64) as usize;
        if len < CHUNK_SAMPLES && !self.eof {
            return Ok(None);
        }
        let mut pcm = vec![0; len];
        self.journal.copy(self.cursor, &mut pcm)?;
        let chunk = Chunk {
            pcm,
            start_sample: self.cursor,
            begin_epoch: std::mem::take(&mut self.begin_epoch),
        };
        self.cursor += len as u64;
        self.last_forwarded_end = self.cursor;
        self.forwarded += len as u64;
        self.in_flight_end = Some(self.cursor);
        if let Some((source_sample, reason, started)) = self.pending_wake.take() {
            if self.wake_records.len() == 256 {
                self.wake_records.pop_front();
            }
            self.wake_records.push_back(WakeRecord {
                source_sample,
                reason,
                detector_to_first_forward_ms: started.elapsed().as_secs_f64() * 1_000.0,
                capture_samples_at_first_forward: self.journal.end(),
            });
        }
        Ok(Some(chunk))
    }

    /// Feed only the existing live segmenter's activity and endpointer state back.
    pub fn complete_chunk(
        &mut self,
        end_sample: u64,
        speech_armed: bool,
        model_activity: bool,
    ) -> Result<(), String> {
        if self.in_flight_end != Some(end_sample) {
            return Err("speech chunk completion does not match the in-flight source range".into());
        }
        self.in_flight_end = None;
        self.speech_armed = speech_armed;
        if model_activity {
            self.last_model_activity = end_sample;
        }
        if self.eof || self.state == ModelState::Failed {
            if self.eof && self.cursor == self.journal.end() {
                self.ended_at = Some(Instant::now());
            }
            return Ok(());
        }
        if self.state == ModelState::Waking {
            self.transition(ModelState::Active);
        }
        let quiet_since = self.last_detector_activity.max(self.last_model_activity);
        if self.enabled
            && !self.detector_failed
            && !speech_armed
            && self.journal.end() - self.cursor < CHUNK_SAMPLES as u64
            && end_sample.saturating_sub(quiet_since) >= QUIET_SAMPLES
        {
            self.transition(ModelState::Sleeping);
        }
        Ok(())
    }

    pub fn is_done(&self) -> bool {
        self.park_token.is_none()
            && self.disconnect_reason.is_none()
            && self.eof
            && self.cursor == self.journal.end()
            && self.in_flight_end.is_none()
    }

    /// Notification predicate: silence does not wake a parked inference worker.
    pub fn has_work(&self) -> bool {
        self.fatal.is_some()
            || self.eof
            || (self.state != ModelState::Sleeping
                && self.journal.end() - self.cursor >= CHUNK_SAMPLES as u64)
    }

    /// Fatal capture/inference discontinuities never enter detector fallback.
    pub fn fail(&mut self, reason: String) {
        self.fatal = Some(reason);
        self.transition(ModelState::Failed);
        self.ended_at = Some(Instant::now());
    }

    pub fn stats(&self) -> SleepStats {
        let mut durations = self.state_durations;
        durations[self.state.index()] += self
            .ended_at
            .unwrap_or_else(Instant::now)
            .saturating_duration_since(self.state_since);
        let total: f64 = durations.iter().map(Duration::as_secs_f64).sum();
        let busy =
            durations[1].as_secs_f64() + durations[2].as_secs_f64() + durations[3].as_secs_f64();
        SleepStats {
            state: self.state,
            enabled: self.enabled,
            captured_samples: self.journal.end(),
            forwarded_samples: self.forwarded,
            skipped_samples: self.skipped,
            pending_samples: self.journal.end() - self.cursor,
            journal_samples: self.journal.len(),
            journal_capacity: self.journal.capacity(),
            required_backlog_samples: if self.state == ModelState::Sleeping {
                0
            } else {
                self.journal.end() - self.cursor
            },
            max_backlog_samples: self.max_backlog,
            journal_high_water: self.high_water,
            wake_count: self.wake_count,
            earshot_frames: self.detectors.earshot_frames,
            sentinel_hops: self.detectors.sentinel_hops,
            padded_earshot_samples: self.detectors.padded_earshot_samples,
            padded_sentinel_samples: self.detectors.padded_sentinel_samples,
            last_wake_reason: self.last_wake,
            wake_records: self.wake_records.clone(),
            detector_failed: self.detector_failed,
            duty_cycle: if total > 0.0 { busy / total } else { 0.0 },
            state_durations_ms: durations
                .map(|duration| duration.as_millis().min(u128::from(u64::MAX)) as u64),
            warning: self.warning.clone().or_else(|| self.fatal.clone()),
            measured_at: self.ended_at.is_none().then(Instant::now),
        }
    }
}

#[cfg(test)]
mod tests;
