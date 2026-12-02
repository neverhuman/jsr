//! Hardware mismatch is distinct from speech-only advisory feedback.
use serde::{Deserialize, Serialize};

/// Live microphone & acoustic lock state displayed in the TUI Self-Train header.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ProfileMatchState {
    Uncalibrated,
    Locked {
        score: f32,
    },
    SoftDrift {
        score: f32,
        reason: String,
    },
    /// Speech-only variation on the same stable device; capture and dataset inclusion stay enabled.
    AcousticAdvisory {
        score: f32,
        reason: String,
    },
    Mismatch {
        reason: String,
    },
}

impl ProfileMatchState {
    pub fn is_mismatch(&self) -> bool {
        matches!(self, Self::Mismatch { .. })
    }

    pub fn is_drift(&self) -> bool {
        matches!(self, Self::SoftDrift { .. })
    }

    pub fn badge(&self) -> String {
        match self {
            Self::Uncalibrated => "CALIBRATING".to_owned(),
            Self::Locked { score } => format!("LOCKED {:.0}%", score * 100.0),
            Self::SoftDrift { reason, .. } => format!("DRIFT: {reason}"),
            Self::AcousticAdvisory { reason, .. } => format!("ADVISORY: {reason}"),
            Self::Mismatch { reason } => format!("MISMATCH: {reason}"),
        }
    }
}
