//! Core display types (`Segment`, `UiEvent`, `Metrics`, `SourceState`, `TrainUiConfig`).
use std::path::PathBuf;
use ultra_engine::telemetry::CommitTrace;
use ultra_engine::WordConfidence;
use ultra_personal::RateBucket;
use unicode_segmentation::UnicodeSegmentation;

use super::super::cadence::UiTimingSnapshot;
use super::super::sanitize::sanitize_display;

#[derive(Debug, Clone)]
pub struct TrainUiConfig {
    pub profile: Option<String>,
    pub rate: RateBucket,
    pub undo_window_ms: Option<u64>,
    pub personal_dir: Option<PathBuf>,
}

impl Default for TrainUiConfig {
    fn default() -> Self {
        Self {
            profile: None,
            rate: RateBucket::Normal,
            undo_window_ms: None,
            personal_dir: None,
        }
    }
}

pub const MAX_SEGMENTS: usize = 2_000;
pub const MAX_HISTORY_BYTES: usize = 4 * 1_024 * 1_024;
pub const MAX_SPECTRUM_ROWS: usize = 240;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceState {
    Listening,
    Paused,
    Reconnecting,
    Draining,
    Finished,
    Cancelled,
    Failed,
}

impl SourceState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Listening => "LISTENING",
            Self::Paused => "PAUSED",
            Self::Reconnecting => "RECONNECTING",
            Self::Draining => "DRAINING",
            Self::Finished => "FINISHED",
            Self::Cancelled => "CANCELLED",
            Self::Failed => "FAILED",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TuiPhase {
    Provisional,
    Pending,
    Final,
    Incomplete,
}

#[derive(Debug, Clone)]
pub struct Segment {
    pub id: u64,
    pub start_sample: u64,
    pub end_sample: u64,
    pub text: String,
    pub stable_prefix_bytes: usize,
    pub revisions: u64,
    pub last_revised_ms: u64,
    pub phase: TuiPhase,
    pub note: String,
    /// Per-word real acoustic+beam confidences (empty when unavailable or synthetic bookmark).
    pub words: Vec<WordConfidence>,
    /// True real-time acoustic ARPAbet phonemes from optional `phone_head.safetensors`.
    pub phones: String,
}

impl Segment {
    pub(super) fn new(id: u64) -> Self {
        Self {
            id,
            start_sample: 0,
            end_sample: 0,
            text: String::new(),
            stable_prefix_bytes: 0,
            revisions: 0,
            last_revised_ms: 0,
            phase: TuiPhase::Provisional,
            note: String::new(),
            words: Vec::new(),
            phones: String::new(),
        }
    }

    pub(super) fn update_text(&mut self, text: String, now_ms: u64) {
        let text = bounded_text(sanitize_display(&text).into_owned(), MAX_HISTORY_BYTES / 2);
        if text != self.text {
            if !self.text.is_empty() {
                self.revisions += 1;
                self.last_revised_ms = now_ms;
            }
            self.stable_prefix_bytes = common_prefix_bytes(&self.text, &text);
            self.text = text;
        }
    }
}

/// Lexical stability is a display comparison, not an acoustic probability.
pub fn common_prefix_bytes(a: &str, b: &str) -> usize {
    a.graphemes(true)
        .zip(b.graphemes(true))
        .take_while(|(a, b)| a == b)
        .map(|(_, b)| b.len())
        .sum()
}

pub(super) fn bounded_text(value: String, maximum: usize) -> String {
    if value.len() <= maximum {
        return value;
    }
    let mut end = maximum.saturating_sub(" … [display clipped]".len());
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    format!("{} … [display clipped]", &value[..end])
}

pub enum UiEvent {
    Partial {
        id: u64,
        text: String,
    },
    Endpoint {
        id: u64,
        start_sample: u64,
        end_sample: u64,
        provisional: String,
        truncated: bool,
    },
    Final {
        id: u64,
        text: String,
        wall_ms: f64,
    },
    WordConfidences {
        id: u64,
        words: Vec<WordConfidence>,
    },
    Phones {
        id: u64,
        phones: String,
    },
    CommitTrace(CommitTrace),
    Incomplete {
        id: u64,
        reason: String,
    },
    State(SourceState),
    Warning(String),
}

#[derive(Debug, Default, Clone)]
pub struct Metrics {
    pub process_cpu_percent: Option<f64>,
    pub rss_bytes: Option<u64>,
    pub package_idle_wakeups: Option<u64>,
    pub interrupt_wakeups: Option<u64>,
    pub chunk_p50_ms: f64,
    pub chunk_p95_ms: f64,
    pub live_decode_calls: u64,
    pub refinement_ms: f64,
    /// Input frames awaiting ingestion; the input format supplies their sample rate.
    pub backlog: usize,
    pub endpoint_remaining_ms: Option<u64>,
    pub queued_refinements: usize,
    pub draws: u64,
    /// Normalized source sample clock, independent of pause time and wall time.
    pub audio_samples: u64,
    /// Age since publication by the live worker; not capture-to-text latency.
    pub source_age_ms: Option<f64>,
    pub ui_timing: UiTimingSnapshot,
}
