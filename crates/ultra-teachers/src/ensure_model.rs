//! Model presence detection, retained SHA-256 verification, and safe automatic Hugging Face
//! SafeTensors weight pulling for the `F1 Cockpit` Live Learn teacher pipeline.
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::download::{
    download_model_with_progress, ensure_outside_git_repo, locate_downloaded_model,
    DownloadedModelMeta,
};
use crate::model_identity::verify_downloaded_model;
use crate::registry::{TeacherModelSpec, LEADERBOARD_MODELS};
use crate::TeacherError;

/// Local presence and verification state of one leaderboard teacher model.
#[derive(Debug, Clone)]
pub enum ModelAvailability {
    Ready {
        dir: PathBuf,
        meta: DownloadedModelMeta,
    },
    Missing {
        alias: &'static str,
        approx_gib: f32,
        license: &'static str,
    },
    Corrupt {
        dir: PathBuf,
        reason: String,
    },
}

/// Summary row for CLI/TUI model-inventory status displays.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInventoryRow {
    pub rank: u8,
    pub alias: String,
    pub repo_id: String,
    pub wer_pct: f32,
    pub approx_gib: f32,
    pub license: String,
    pub commercial_ok: bool,
    pub arch: String,
    pub native_rust_supported: bool,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub directory: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Check whether `spec` is present under `models_dir` and matches its retained SHA-256 manifest.
pub fn check_model_availability(spec: &TeacherModelSpec, models_dir: &Path) -> ModelAvailability {
    let Some(dir) = locate_downloaded_model(spec, models_dir) else {
        return ModelAvailability::Missing {
            alias: spec.alias,
            approx_gib: spec.approx_gib,
            license: spec.license,
        };
    };
    match verify_downloaded_model(spec, &dir) {
        Ok(meta) => ModelAvailability::Ready { dir, meta },
        Err(err) => ModelAvailability::Corrupt {
            dir,
            reason: err.to_string(),
        },
    }
}

/// Inspect every registered leaderboard model under `models_dir` (read-only).
pub fn inspect_model_inventory(models_dir: &Path) -> Vec<ModelInventoryRow> {
    LEADERBOARD_MODELS
        .iter()
        .map(|spec| match check_model_availability(spec, models_dir) {
            ModelAvailability::Ready { dir, meta } => ModelInventoryRow {
                rank: spec.leaderboard_rank,
                alias: spec.alias.to_owned(),
                repo_id: spec.repo_id.to_owned(),
                wer_pct: spec.leaderboard_avg_wer_pct,
                approx_gib: spec.approx_gib,
                license: spec.license.to_owned(),
                commercial_ok: spec.commercial_ok,
                arch: spec.arch.as_str().to_owned(),
                native_rust_supported: spec.arch.rust_native_supported(),
                status: "ready".to_owned(),
                directory: Some(dir.display().to_string()),
                revision: Some(meta.revision),
                error: None,
            },
            ModelAvailability::Missing { .. } => ModelInventoryRow {
                rank: spec.leaderboard_rank,
                alias: spec.alias.to_owned(),
                repo_id: spec.repo_id.to_owned(),
                wer_pct: spec.leaderboard_avg_wer_pct,
                approx_gib: spec.approx_gib,
                license: spec.license.to_owned(),
                commercial_ok: spec.commercial_ok,
                arch: spec.arch.as_str().to_owned(),
                native_rust_supported: spec.arch.rust_native_supported(),
                status: "missing".to_owned(),
                directory: None,
                revision: None,
                error: None,
            },
            ModelAvailability::Corrupt { dir, reason } => ModelInventoryRow {
                rank: spec.leaderboard_rank,
                alias: spec.alias.to_owned(),
                repo_id: spec.repo_id.to_owned(),
                wer_pct: spec.leaderboard_avg_wer_pct,
                approx_gib: spec.approx_gib,
                license: spec.license.to_owned(),
                commercial_ok: spec.commercial_ok,
                arch: spec.arch.as_str().to_owned(),
                native_rust_supported: spec.arch.rust_native_supported(),
                status: "corrupt".to_owned(),
                directory: Some(dir.display().to_string()),
                revision: None,
                error: Some(reason),
            },
        })
        .collect()
}

/// Ensure a native-Rust teacher model is present and verified under `models_dir`.
///
/// - If present & verified: returns immediately with zero network traffic.
/// - If present & corrupt: fails closed without silently overwriting or trusting damaged files.
/// - If missing & `auto_pull == true`: pulls from Hugging Face Hub (enforcing outside-git,
///   license, and 1.5x disk-space checks), verifies `MANIFEST.sha256`, and returns the directory.
/// - If missing & `auto_pull == false`: returns an actionable configuration error.
pub fn ensure_model_ready<F>(
    spec: &TeacherModelSpec,
    models_dir: &Path,
    auto_pull: bool,
    allow_noncommercial: bool,
    token: Option<&str>,
    mut on_status: F,
) -> Result<(PathBuf, DownloadedModelMeta), TeacherError>
where
    F: FnMut(&str),
{
    if !spec.arch.rust_native_supported() {
        return Err(TeacherError::Config(format!(
            "model '{}' ({}) is registered for Phase 2/3 pure-Rust inference; use `thewhisper-large-v3-turbo` today",
            spec.alias,
            spec.arch.as_str()
        )));
    }
    ensure_outside_git_repo(models_dir)?;
    on_status(&format!("Checking local model {}…", spec.alias));
    match check_model_availability(spec, models_dir) {
        ModelAvailability::Ready { dir, meta } => Ok((dir, meta)),
        ModelAvailability::Corrupt { dir, reason } => Err(TeacherError::Format(format!(
            "refusing to use damaged model directory '{}': {reason}",
            dir.display()
        ))),
        ModelAvailability::Missing {
            alias, approx_gib, ..
        } => {
            if !auto_pull {
                return Err(TeacherError::Config(format!(
                    "model '{alias}' ({approx_gib:.2} GiB) not downloaded under {} — pass --auto-pull or run `ultra-teacher download {alias}`",
                    models_dir.display()
                )));
            }
            if !spec.commercial_ok && !allow_noncommercial {
                return Err(TeacherError::License(format!(
                    "{} ({}) is licensed {} — pass --allow-noncommercial to auto-pull",
                    spec.alias, spec.repo_id, spec.license
                )));
            }
            on_status(&format!(
                "Pulling {} ({:.2} GiB) from Hugging Face…",
                spec.alias, spec.approx_gib
            ));
            let dest = download_model_with_progress(
                spec,
                models_dir,
                allow_noncommercial,
                token,
                &mut on_status,
            )?;
            on_status(&format!("Verifying SHA-256 manifest for {}…", spec.alias));
            let meta = verify_downloaded_model(spec, &dest)?;
            Ok((dest, meta))
        }
    }
}
