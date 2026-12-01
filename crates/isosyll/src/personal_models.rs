//! DEV-qualified per-microphone model pointers; selection never creates a profile.
use std::fs;
use std::path::{Path, PathBuf};
use ultra_personal::{DeviceIdentity, ProfileRecord, ProfileStore, RateBucket};

#[path = "personal_models/evidence.rs"]
mod evidence;
#[path = "personal_models/paths.rs"]
mod paths;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelCommand {
    Activate {
        personal_dir: Option<PathBuf>,
        profile: String,
        evaluation: PathBuf,
        rate: RateBucket,
    },
    Deactivate {
        personal_dir: Option<PathBuf>,
        profile: String,
        rate: RateBucket,
    },
}

pub(super) fn parse(
    sub: &str,
    mut args: std::slice::Iter<'_, String>,
) -> Result<Option<ModelCommand>, String> {
    let (mut personal_dir, mut profile, mut evaluation, mut rate) = (None, None, None, None);
    while let Some(raw) = args.next() {
        if raw == "--help" || raw == "-h" {
            return Ok(None);
        }
        let (flag, inline) = super::split_flag(raw);
        let value = super::next_flag_val(flag, inline, &mut args)?;
        match flag {
            "--personal-dir" if personal_dir.is_none() => personal_dir = Some(PathBuf::from(value)),
            "--profile" if profile.is_none() => profile = Some(value),
            "--evaluation" if sub == "model-activate" && evaluation.is_none() => {
                evaluation = Some(PathBuf::from(value))
            }
            "--rate" if rate.is_none() => rate = Some(value.parse::<RateBucket>()?),
            _ => return Err(format!("unknown or duplicate model argument '{flag}'")),
        }
    }
    let profile = profile.ok_or("model command requires --profile ID")?;
    let rate = rate.unwrap_or(RateBucket::All);
    Ok(Some(if sub == "model-activate" {
        ModelCommand::Activate {
            personal_dir,
            profile,
            evaluation: evaluation.ok_or("model-activate requires --evaluation ABS_DIR")?,
            rate,
        }
    } else {
        ModelCommand::Deactivate {
            personal_dir,
            profile,
            rate,
        }
    }))
}

pub(super) fn run(command: &ModelCommand) -> Result<(), String> {
    match command {
        ModelCommand::Activate {
            personal_dir,
            profile,
            evaluation,
            rate,
        } => {
            let store = super::store_for(personal_dir.as_ref());
            paths::durable(store.root())?;
            let record = store.load_profile(profile).map_err(|e| e.to_string())?;
            let evaluation = paths::durable(evaluation)?;
            let current_executable =
                crate::model::sha256_file(&std::env::current_exe().map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
            let admitted = evidence::admit(&evaluation, &record, &current_executable, *rate)?;
            for path in [
                &admitted.model_dir,
                &admitted.proof.snapshot_dir,
                &admitted.proof.baseline_dir,
            ] {
                paths::durable(path)?;
            }
            let outcome = store
                .activate_model(profile, *rate, admitted.model_dir, admitted.proof)
                .map_err(|e| e.to_string())?;
            let slot = outcome.value;
            println!(
                "Activated {} for profile {} ({}) · Intended-prompt DEV WER; no significance claim",
                slot.generation,
                profile,
                rate.as_str()
            );
            if slot
                .binding
                .as_ref()
                .is_some_and(|binding| binding.proof.limited_clusters)
            {
                println!("LIMITED: too few independent session/family clusters; interval is inconclusive");
            }
            if outcome.cleanup_uncertain {
                println!("COMMITTED; intent cleanup is uncertain. Automatic selection may remain blocked; explicitly model-deactivate this profile/rate to recover.");
            }
        }
        ModelCommand::Deactivate {
            personal_dir,
            profile,
            rate,
        } => {
            let store = super::store_for(personal_dir.as_ref());
            paths::durable(store.root())?;
            let outcome = store
                .deactivate_model(profile, *rate)
                .map_err(|e| e.to_string())?;
            println!(
                "Profile {} ({}) pointer {} · models and receipts retained",
                profile,
                rate.as_str(),
                if outcome.value {
                    "deactivated"
                } else {
                    "already inactive"
                }
            );
            if outcome.cleanup_uncertain {
                println!("DEACTIVATION COMMITTED; intent cleanup is uncertain. Retry explicit deactivation for this profile/rate; generations and receipts remain retained.");
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub(crate) struct Selection {
    pub model_dir: PathBuf,
    pub profile_id: String,
    pub manifest_sha256: String,
    pub device: DeviceIdentity,
}

/// Exact requested rate, then the explicitly bound All slot. Unbound legacy slots are ignored.
pub(crate) fn select(
    store: &ProfileStore,
    profile_id: Option<&str>,
    device: &DeviceIdentity,
    rate: RateBucket,
) -> Result<Option<Selection>, String> {
    if device
        .device_id
        .as_deref()
        .is_none_or(|id| id.trim().is_empty())
    {
        return Err("Automatic microphone models require a stable device identity".into());
    }
    if profile_id.is_none_or(|id| id.eq_ignore_ascii_case("auto"))
        && !store.root().try_exists().map_err(|e| e.to_string())?
    {
        return Ok(None);
    }
    paths::durable(store.root())?;
    let profile = if let Some(id) = profile_id.filter(|id| !id.eq_ignore_ascii_case("auto")) {
        Some(store.load_profile(id).map_err(|e| e.to_string())?)
    } else {
        store
            .find_matching_profile(device, None)
            .map_err(|e| e.to_string())?
    };
    let Some(profile) = profile else {
        return Ok(None);
    };
    if profile.device != *device || profile.chain_revision_id != device.chain_revision_id() {
        return Err(
            "Selected model profile does not match the complete microphone capture chain".into(),
        );
    }
    store
        .ensure_model_update_certain(&profile.profile_id)
        .map_err(|e| e.to_string())?;
    if let Some((selected_rate, slot)) = profile.bound_model_for_rate(rate) {
        store
            .verify_model_binding(&profile, selected_rate, slot)
            .map_err(|e| e.to_string())?;
        let binding = slot.binding.as_ref().ok_or("verified binding missing")?;
        let model_dir = paths::durable(&slot.model_dir)?;
        let identity = evidence::complete_model(&model_dir)?;
        if identity.manifest_sha256 != binding.proof.model_manifest_sha256 {
            return Err("Bound microphone model manifest changed".into());
        }
        verify_retained_proof(&profile, &binding.proof)?;
        return Ok(Some(Selection {
            model_dir,
            profile_id: profile.profile_id.clone(),
            manifest_sha256: identity.manifest_sha256,
            device: device.clone(),
        }));
    }
    Ok(None)
}

fn verify_retained_proof(
    profile: &ProfileRecord,
    proof: &ultra_personal::ModelEvaluationProof,
) -> Result<(), String> {
    proof.validate(profile).map_err(|e| e.to_string())?;
    for (root, file, hash) in [
        (&proof.evaluation_dir, "REPORT.json", &proof.report_sha256),
        (
            &proof.evaluation_dir,
            "PROTOCOL.json",
            &proof.protocol_sha256,
        ),
        (
            &proof.snapshot_dir,
            "MANIFEST.json",
            &proof.snapshot_manifest_sha256,
        ),
        (
            &proof.baseline_dir,
            "MANIFEST",
            &proof.baseline_manifest_sha256,
        ),
    ] {
        let root = paths::durable(root)?;
        let file = ultra_personal::storage::confined_path(&root, Path::new(file))
            .map_err(|e| e.to_string())?;
        if crate::model::sha256_file(&file).map_err(|e| e.to_string())? != *hash {
            return Err("Retained microphone-model evaluation provenance changed".into());
        }
    }
    let report: serde_json::Value = serde_json::from_slice(
        &fs::read(
            ultra_personal::storage::confined_path(&proof.evaluation_dir, Path::new("REPORT.json"))
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    for (file, field) in [
        ("baseline.jsonl", "baseline_predictions_sha256"),
        ("candidate.jsonl", "candidate_predictions_sha256"),
    ] {
        let expected = report[field]
            .as_str()
            .ok_or("retained paired prediction hash missing")?;
        let file = ultra_personal::storage::confined_path(&proof.evaluation_dir, Path::new(file))
            .map_err(|e| e.to_string())?;
        if crate::model::sha256_file(&file).map_err(|e| e.to_string())? != expected {
            return Err("Retained paired evaluation predictions changed".into());
        }
    }
    let status =
        ultra_personal::storage::confined_path(&proof.evaluation_dir, Path::new("STATUS.json"))
            .map_err(|e| e.to_string())?;
    let status: serde_json::Value =
        serde_json::from_slice(&fs::read(status).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    if status["schema"] != "isosyll.personal-eval-status/v1"
        || status["partition"] != "dev"
        || status["decoder"] != "live"
        || status["reference_basis"] != "intended_prompt_not_verified_verbatim"
        || status["state"] != "completed"
        || status["stage"] != "completed"
    {
        return Err("Bound microphone evaluation is no longer completed".into());
    }
    Ok(())
}

#[cfg(test)]
#[path = "personal_models/evidence_tests.rs"]
mod evidence_tests;
#[cfg(test)]
#[path = "personal_models/tests.rs"]
mod tests;
