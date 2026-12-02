//! Pure-Rust SafeTensors open-weight ASR teacher suite:
//! - Hugging Face Hub leaderboard registry & resumable `HF_TOKEN`-aware downloader (`registry`, `download`)
//! - Validating multi-dtype SafeTensors reader/writer/repacker (`safetensors_io`)
//! - 128-bin Whisper/Qwen3/Parakeet log-Mel frontend (`mel`), HF BPE tokenizer (`tokenizer`), and SIMD math (`math`)
//! - Strictly reference-blind pure-Rust inference engines (`infer`)
//! - One-time cached personal training-set sanity checker & spot-check playback (`sanity`)
//! - Single-speaker, single-microphone personal WER leaderboard (`benchmark`)
#![forbid(unsafe_code)]

pub mod benchmark;
pub mod download;
pub mod ensure_model;
pub mod hf_auth;
pub mod infer;
pub mod live_queue;
pub mod live_queue_cli;
pub mod math;
pub mod mel;
pub mod model_identity;
pub mod profile_input;
pub mod registry;
pub mod safetensors_io;
pub mod sanity;
pub mod tokenizer;

#[cfg(test)]
mod tests;

use thiserror::Error;

/// Errors returned by teacher model download, SafeTensors loading, inference, or scoring.
#[derive(Debug, Error)]
pub enum TeacherError {
    #[error("teacher model registry/config error: {0}")]
    Config(String),
    #[error("license restriction: {0}")]
    License(String),
    #[error("download/network error: {0}")]
    Download(String),
    #[error("insufficient free disk space on {path}: need {need_bytes} B, have {avail_bytes} B")]
    DiskSpace {
        path: String,
        need_bytes: u64,
        avail_bytes: u64,
    },
    #[error("safetensors/format error: {0}")]
    Format(String),
    #[error("inference error: {0}")]
    Inference(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

impl TeacherError {
    /// Structured repair guidance (`docs/errors.md`).
    pub fn repair(&self) -> ultra_core::repair::RepairHint {
        match self {
            Self::License(_) => ultra_core::repair::RepairHint {
                purpose: "enforce commercial-use license hygiene on downloaded open-weight models",
                reason: "model uses a non-commercial license (e.g. CC BY-NC 4.0)",
                common_fixes: &[
                    "pass --allow-noncommercial for personal non-commercial checks",
                    "choose an Apache-2.0 or CC BY 4.0 model such as thewhisper-large-v3-turbo or musci-qwen3-asr",
                ],
                docs_url: "docs/errors.md",
                repair_hint: "ultra-teacher list",
            },
            Self::DiskSpace { .. } => ultra_core::repair::RepairHint {
                purpose: "prevent large teacher weights from filling the root filesystem",
                reason: "target models directory lacks 1.5x free disk space for download",
                common_fixes: &[
                    "store teacher weights on the data drive: --models-dir /mnt/xbabe3-external/jsr/teacher-models",
                    "set JSR_TEACHER_MODELS_DIR=/mnt/xbabe3-external/jsr/teacher-models",
                ],
                docs_url: "docs/architecture.md",
                repair_hint: "df -h /mnt/xbabe3-external",
            },
            Self::Download(_) => ultra_core::repair::RepairHint {
                purpose: "download verified SafeTensors weights from Hugging Face Hub",
                reason: "curl HTTP request failed, timed out, or SHA-256 verification failed",
                common_fixes: &[
                    "export HF_TOKEN=<your_token> for full Hugging Face Hub rate limits",
                    "re-run `ultra-teacher download <model>` to resume partial downloads cleanly",
                ],
                docs_url: "docs/errors.md",
                repair_hint: "ultra-teacher list",
            },
            Self::Config(_) | Self::Format(_) | Self::Inference(_) | Self::Io(_) | Self::Json(_) => {
                ultra_core::repair::RepairHint {
                    purpose: "run pure-Rust SafeTensors teacher inference and sanity checks",
                    reason: "model directory is incomplete, corrupted, or unsupported by current engine",
                    common_fixes: &[
                        "re-run `ultra-teacher download <model>` to verify MANIFEST.sha256",
                        "run `ultra-teacher list` to check native Rust inference support",
                    ],
                    docs_url: "docs/errors.md",
                    repair_hint: "cargo test -p ultra-teachers",
                }
            }
        }
    }
}
