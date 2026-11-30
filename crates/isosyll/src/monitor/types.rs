//! Fixed, audio-free resource records shared by collection, persistence and presentation.

use std::collections::VecDeque;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use ultra_engine::run_info::ProcessMetrics;

pub const ENERGY_SCOPE: &str = "App CPU energy · OS estimate";
pub const HISTORY_LIMIT: usize = 3_600;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RawCounters {
    pub cpu_ns: u64,
    pub energy_nj: Option<u64>,
    pub rss_bytes: Option<u64>,
    pub footprint_bytes: Option<u64>,
    pub threads: Option<u32>,
    pub logical_cpus: Option<usize>,
    pub package_idle_wakeups: Option<u64>,
    pub interrupt_wakeups: Option<u64>,
    pub source: String,
    pub energy_source: Option<String>,
}

impl From<ProcessMetrics> for RawCounters {
    fn from(value: ProcessMetrics) -> Self {
        Self {
            cpu_ns: value.cpu_ns,
            energy_nj: value.energy_nj,
            rss_bytes: value.rss_bytes,
            footprint_bytes: value.physical_footprint_bytes,
            threads: value.threads,
            logical_cpus: value.logical_cpus,
            package_idle_wakeups: value.package_idle_wakeups,
            interrupt_wakeups: value.interrupt_wakeups,
            source: value.source.into(),
            energy_source: value
                .energy_nj
                .map(|_| "macOS rusage V6 CPU nanojoules".into()),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum ModelState {
    Sleeping,
    Waking,
    #[default]
    Active,
    Draining,
    Failed,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum WakeReason {
    Earshot,
    Sentinel,
    Both,
    DetectorFailure,
    Continuous,
    StartupAudible,
    EofAudible,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Activity {
    pub model_state: ModelState,
    pub captured_samples: u64,
    #[serde(default)]
    pub unrouted_samples: u64,
    pub forwarded_samples: u64,
    pub skipped_samples: u64,
    pub pending_samples: u64,
    pub buffer_samples: u64,
    pub buffer_high_water: u64,
    pub wakes: u64,
    pub detector_frames: u64,
    pub active_ns: u64,
    pub sleeping_ns: u64,
    /// Sleeping, Waking, Active, Draining, Failed, in that order.
    pub state_ns: [u64; 5],
    pub last_wake_reason: Option<WakeReason>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ResourceSnapshot {
    pub elapsed_ns: u64,
    pub unix_ms: u64,
    pub raw: Option<RawCounters>,
    pub cpu_percent: Option<f64>,
    pub core_equivalents: Option<f64>,
    pub watts: Option<f64>,
    pub joules: Option<f64>,
    /// Actual energy differencing interval; can exceed one second after a missed read.
    pub interval_s: Option<f64>,
    pub cpu_interval_s: Option<f64>,
    pub age_s: f64,
    pub energy_age_s: f64,
    pub energy_available: bool,
    pub gap: bool,
    pub epoch: u64,
    pub activity: Activity,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ResourceTotals {
    pub joules: Option<f64>,
    pub cpu_s: f64,
    pub peak_rss_bytes: Option<u64>,
    pub peak_watts: Option<f64>,
    pub samples: u64,
    pub gaps: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ResourceView {
    pub samples: VecDeque<ResourceSnapshot>,
    pub totals: ResourceTotals,
    pub warning: Option<String>,
    pub log_path: Option<PathBuf>,
    pub persistence_enabled: bool,
}

impl ResourceView {
    pub fn latest(&self) -> Option<&ResourceSnapshot> {
        self.samples.back()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SavedSession {
    pub id: String,
    pub started_unix_ms: u64,
    pub path: PathBuf,
}
