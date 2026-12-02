//! Read-only qualification of completed native paired DEV evaluations.
use super::*;
use crate::personal_eval::inputs::{self, ModelIdentity, Snapshot};
use serde_json::Value;
use ultra_eval::score::{ScoreRecord, ScoreReport};
use ultra_personal::{sha256_hex, storage, ModelEvaluationProof, ModelRateEvidence};

pub(super) struct Admitted {
    pub model_dir: PathBuf,
    pub proof: ModelEvaluationProof,
}

fn read(root: &Path, name: &str) -> Result<Vec<u8>, String> {
    fs::read(storage::confined_path(root, Path::new(name)).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())
}

fn json(root: &Path, name: &str) -> Result<(Value, String), String> {
    let bytes = read(root, name)?;
    Ok((
        serde_json::from_slice(&bytes).map_err(|e| e.to_string())?,
        sha256_hex(&bytes),
    ))
}

fn text<'a>(value: &'a Value, key: &str) -> Result<&'a str, String> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("evaluation requires string {key}"))
}

fn labels(value: &Value, schema: &str) -> Result<(), String> {
    if value["schema"] != schema
        || value["partition"] != "dev"
        || value["decoder"] != "live"
        || value["reference_basis"] != "intended_prompt_not_verified_verbatim"
    {
        return Err("model activation requires native Intended-prompt DEV/live evidence".into());
    }
    Ok(())
}

pub(super) fn complete_model(root: &Path) -> Result<ModelIdentity, String> {
    let identity = inputs::model(root)?;
    let dir = crate::model::ModelDir {
        root: identity.root.clone(),
    };
    for path in dir.final_files() {
        if !path.is_file() {
            return Err("adapted model lacks complete retained final/LM assets".into());
        }
    }
    Ok(identity)
}

fn predictions(
    root: &Path,
    name: &str,
    expected_hash: &str,
    snapshot: &Snapshot,
) -> Result<Vec<ScoreRecord>, String> {
    let bytes = read(root, name)?;
    if sha256_hex(&bytes) != expected_hash {
        return Err("evaluation predictions changed".into());
    }
    let rows =
        ultra_eval::score::parse_jsonl(std::str::from_utf8(&bytes).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    if rows.len() != snapshot.clips.len() {
        return Err("evaluation is not paired on every eligible DEV capture".into());
    }
    for (row, clip) in rows.iter().zip(&snapshot.clips) {
        if row.id != clip.row.utt_id
            || row.speaker != clip.row.profile_id
            || row.dataset != "personal-dev"
            || row.reference != clip.row.text
            || row.cluster_id.as_deref() != Some(clip.cluster.as_str())
            || row.session_id.as_deref() != Some(clip.row.session_id.as_str())
            || row.rate_bucket.as_deref() != Some(clip.row.measured_rate.as_str())
            || row.duration_s != Some(clip.pcm.len() as f64 / 16_000.0)
        {
            return Err(
                "prediction identity/reference/cluster differs from immutable DEV snapshot".into(),
            );
        }
    }
    Ok(rows)
}

fn pooled(rows: &[ScoreRecord]) -> Result<f64, String> {
    let scored = ultra_eval::score::score_records(rows);
    ultra_eval::corpus::pooled_wer(&ultra_eval::corpus::pool(&scored))
        .filter(|wer| wer.is_finite() && *wer >= 0.0)
        .ok_or_else(|| "evaluation WER must be finite and scorable".into())
}

pub(super) fn admit(
    root: &Path,
    profile: &ProfileRecord,
    executable_sha256: &str,
    rate: RateBucket,
) -> Result<Admitted, String> {
    let (status, _) = json(root, "STATUS.json")?;
    labels(&status, "isosyll.personal-eval-status/v1")?;
    if status["state"] != "completed"
        || status["stage"] != "completed"
        || root.join("FAILURE.json").exists()
    {
        return Err(
            "model activation requires a completed evaluation without failure artifacts".into(),
        );
    }
    let (protocol, protocol_sha256) = json(root, "PROTOCOL.json")?;
    let (report, report_sha256) = json(root, "REPORT.json")?;
    labels(&protocol, "isosyll.personal-eval-protocol/v1")?;
    labels(&report, "isosyll.personal-eval-report/v1")?;
    if report["protocol_sha256"] != protocol_sha256
        || protocol["executable_sha256"] != executable_sha256
        || protocol["normaliser_id"] != ultra_eval::normalise::NORMALISER_ID
        || protocol["normaliser_sha256"] != ultra_eval::normalise::normaliser_sha256()
        || protocol["metric_label"] != "Intended-prompt WER"
        || report["metric_label"] != "Intended-prompt WER"
        || protocol["sealed_look"] != false
        || protocol["activated"] != false
        || report["activated"] != false
        || protocol["threads"] != 1
        || protocol["selection"] != "all active eligible DEV clips; no hypothesis-based exclusions"
        || protocol["cluster_policy"] != "connected components sharing session or prompt family"
        || protocol["bootstrap"]
            != serde_json::json!({"alpha":0.05,"seed":20_261_130u64,"replicates":ultra_eval::bootstrap::recommended_replicates(0.05)})
    {
        return Err(
            "evaluation protocol/executable/normaliser identity differs from native activation"
                .into(),
        );
    }
    let snapshot_dir = PathBuf::from(text(&protocol["snapshot"], "root")?);
    let snapshot = inputs::snapshot(&snapshot_dir)?;
    if snapshot.profile_id != profile.profile_id
        || protocol["snapshot"] != serde_json::to_value(&snapshot).map_err(|e| e.to_string())?
    {
        return Err("evaluation snapshot identity changed or belongs to another profile".into());
    }
    let source_profile: ProfileRecord =
        serde_json::from_slice(&read(&snapshot.root, "profile.json")?)
            .map_err(|e| e.to_string())?;
    if source_profile.schema_version != profile.schema_version
        || source_profile.profile_id != profile.profile_id
        || source_profile.device != profile.device
        || source_profile.chain_revision_id != profile.chain_revision_id
        || source_profile.speaker_id != profile.speaker_id
    {
        return Err("immutable snapshot belongs to a different microphone chain".into());
    }
    let metadata = read(&snapshot.root, "meta.jsonl")?;
    for line in std::str::from_utf8(&metadata)
        .map_err(|e| e.to_string())?
        .lines()
    {
        let row: inputs::Row = serde_json::from_str(line).map_err(|e| e.to_string())?;
        if row.profile_id != profile.profile_id
            || row.chain_revision_id != profile.chain_revision_id
        {
            return Err("snapshot contains a foreign profile or microphone chain".into());
        }
    }
    let models: Vec<ModelIdentity> =
        serde_json::from_value(protocol["models"].clone()).map_err(|e| e.to_string())?;
    if models.len() != 2 {
        return Err("activation requires paired baseline and candidate models".into());
    }
    let baseline = complete_model(&models[0].root)?;
    let candidate = complete_model(&models[1].root)?;
    if baseline != models[0] || candidate != models[1] {
        return Err("evaluated model inventory changed".into());
    }
    let a = predictions(
        root,
        "baseline.jsonl",
        text(&report, "baseline_predictions_sha256")?,
        &snapshot,
    )?;
    let b = predictions(
        root,
        "candidate.jsonl",
        text(&report, "candidate_predictions_sha256")?,
        &snapshot,
    )?;
    let baseline_wer = pooled(&a)?;
    let candidate_wer = pooled(&b)?;
    let slices_a = ultra_eval::score::score_rate_slices(&a);
    let slices_b = ultra_eval::score::score_rate_slices(&b);
    if report["rate_slices"]["baseline"]
        != serde_json::to_value(&slices_a).map_err(|e| e.to_string())?
        || report["rate_slices"]["candidate"]
            != serde_json::to_value(&slices_b).map_err(|e| e.to_string())?
    {
        return Err("evaluation rate slices differ from frozen predictions".into());
    }
    let mut rates = std::collections::BTreeMap::new();
    for bucket in [RateBucket::Normal, RateBucket::Fast, RateBucket::Turbo] {
        if let (Some(a), Some(b)) = (slices_a.get(bucket.as_str()), slices_b.get(bucket.as_str())) {
            if let (Some(baseline_wer), Some(candidate_wer)) = (a.wer, b.wer) {
                rates.insert(
                    bucket,
                    ModelRateEvidence {
                        utterances: a.utterances,
                        baseline_wer,
                        candidate_wer,
                    },
                );
            }
        }
    }
    let score: ScoreReport =
        serde_json::from_value(report["score"].clone()).map_err(|e| e.to_string())?;
    let compared = score
        .comparison
        .as_ref()
        .ok_or("paired evaluation comparison missing")?;
    let system_b = score
        .system_b
        .as_ref()
        .ok_or("candidate evaluation score missing")?;
    if score.schema != ultra_eval::score::SCORE_SCHEMA
        || score.normaliser_id != ultra_eval::normalise::NORMALISER_ID
        || score.normaliser_sha256 != ultra_eval::normalise::normaliser_sha256()
        || score.system_a.utterances != a.len() as u64
        || system_b.utterances != b.len() as u64
        || score.system_a.pooled_wer != Some(baseline_wer)
        || system_b.pooled_wer != Some(candidate_wer)
        || candidate_wer > baseline_wer
    {
        return Err(
            "candidate Intended-prompt DEV WER is invalid, changed or worse than baseline".into(),
        );
    }
    inputs::postflight(&snapshot, &[baseline.clone(), candidate.clone()])?;
    if json(root, "PROTOCOL.json")?.1 != protocol_sha256
        || json(root, "REPORT.json")?.1 != report_sha256
    {
        return Err("evaluation proof changed during activation admission".into());
    }
    let proof = ModelEvaluationProof {
        profile_id: profile.profile_id.clone(),
        chain_revision_id: profile.chain_revision_id.clone(),
        model_manifest_sha256: candidate.manifest_sha256,
        baseline_manifest_sha256: baseline.manifest_sha256,
        snapshot_manifest_sha256: snapshot.manifest_sha256,
        protocol_sha256,
        report_sha256,
        executable_sha256: executable_sha256.into(),
        evaluation_dir: root.to_path_buf(),
        snapshot_dir: snapshot.root,
        baseline_dir: baseline.root,
        baseline_wer,
        candidate_wer,
        limited_clusters: compared.pooled_delta.limited,
        rates,
    };
    proof.validate(profile).map_err(|e| e.to_string())?;
    proof.validate_rate(rate).map_err(|e| e.to_string())?;
    Ok(Admitted {
        model_dir: candidate.root,
        proof,
    })
}
