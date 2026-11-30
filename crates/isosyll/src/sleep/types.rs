//! Bounded speech-routing status and owned inference packets.

use std::collections::VecDeque;
use std::time::Instant;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum ModelState {
    #[default]
    Sleeping,
    Waking,
    Active,
    Draining,
    Failed,
}

impl ModelState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Sleeping => "SLEEPING",
            Self::Waking => "WAKING",
            Self::Active => "ACTIVE",
            Self::Draining => "DRAINING",
            Self::Failed => "FAILED",
        }
    }

    pub(super) fn index(self) -> usize {
        match self {
            Self::Sleeping => 0,
            Self::Waking => 1,
            Self::Active => 2,
            Self::Draining => 3,
            Self::Failed => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum WakeReason {
    Earshot,
    Sentinel,
    Both,
    StartupAudible,
    EofAudible,
    DetectorFailure,
}

impl WakeReason {
    pub fn label(self) -> &'static str {
        match self {
            Self::Earshot => "speech classifier",
            Self::Sentinel => "acoustic onset",
            Self::Both => "speech + acoustic onset",
            Self::StartupAudible => "startup audible tail",
            Self::EofAudible => "EOF audible tail",
            Self::DetectorFailure => "detector fallback",
        }
    }
}

#[derive(Debug, Clone)]
pub struct WakeRecord {
    pub source_sample: u64,
    pub reason: WakeReason,
    pub detector_to_first_forward_ms: f64,
    pub capture_samples_at_first_forward: u64,
}

#[derive(Debug, Clone, Default)]
pub struct SleepStats {
    pub state: ModelState,
    pub enabled: bool,
    pub captured_samples: u64,
    pub forwarded_samples: u64,
    pub skipped_samples: u64,
    pub pending_samples: u64,
    pub journal_samples: usize,
    pub journal_capacity: usize,
    pub required_backlog_samples: u64,
    pub max_backlog_samples: u64,
    pub journal_high_water: usize,
    pub wake_count: u64,
    pub earshot_frames: u64,
    pub sentinel_hops: u64,
    pub padded_earshot_samples: u64,
    pub padded_sentinel_samples: u64,
    pub last_wake_reason: Option<WakeReason>,
    pub wake_records: VecDeque<WakeRecord>,
    pub detector_failed: bool,
    pub duty_cycle: f64,
    pub state_durations_ms: [u64; 5],
    pub warning: Option<String>,
    #[doc(hidden)]
    pub measured_at: Option<Instant>,
}

impl SleepStats {
    /// Refresh dwell time in an acquisition snapshot without doing any OS or DSP work.
    pub fn refreshed(&self) -> Self {
        let mut stats = self.clone();
        if let Some(at) = self.measured_at {
            let dwell = at.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
            let index = stats.state.index();
            stats.state_durations_ms[index] = stats.state_durations_ms[index].saturating_add(dwell);
            stats.measured_at = Some(Instant::now());
            let total: u64 = stats.state_durations_ms.iter().copied().sum();
            let busy = stats.state_durations_ms[1..4].iter().copied().sum::<u64>();
            stats.duty_cycle = if total > 0 {
                busy as f64 / total as f64
            } else {
                0.0
            };
        }
        stats
    }
}

/// An owned bounded copy; safe to pass to inference after releasing the route lock.
pub struct Chunk {
    pub pcm: Vec<i16>,
    pub start_sample: u64,
    pub begin_epoch: bool,
}

impl Chunk {
    pub fn end_sample(&self) -> u64 {
        self.start_sample + self.pcm.len() as u64
    }
}
