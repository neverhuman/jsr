//! Private, DEV-only live-decoder WER against frozen intended-prompt references.
#![forbid(unsafe_code)]

use std::fs::{self, OpenOptions};
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::{json, Value};
use ultra_eval::bootstrap::{recommended_replicates, BootstrapConfig};
use ultra_eval::corpus::MacroWeights;
use ultra_eval::score::{score_rate_slices, score_report, ScoreRecord};
use ultra_personal::{sha256_hex, storage};

pub(crate) mod inputs;
use inputs::{Clip, ModelIdentity};

pub(super) struct EvalArgs {
    pub snapshot: PathBuf,
    pub baseline: PathBuf,
    pub candidate: Option<PathBuf>,
    pub out: PathBuf,
}

const REFERENCE_BASIS: &str = "intended_prompt_not_verified_verbatim";
const DATASET: &str = "personal-dev";
const SEED: u64 = 20_261_130;
const ALPHA: f64 = 0.05;

fn err(error: impl std::fmt::Display) -> String {
    error.to_string()
}

trait Decoder {
    fn decode(&mut self, pcm: &[i16]) -> Result<String, String>;
}

impl Decoder for crate::decode::LiveDecoder {
    fn decode(&mut self, pcm: &[i16]) -> Result<String, String> {
        crate::decode::LiveDecoder::decode(self, pcm)
    }
}

fn put(root: &Path, name: &str, value: &impl Serialize) -> Result<(), String> {
    let data = serde_json::to_vec_pretty(value).map_err(err)?;
    storage::atomic_write_new(&root.join(name), &data).map_err(err)
}

fn status(root: &Path, state: &str, stage: &str, detail: Option<&str>) -> Result<(), String> {
    let value = json!({"schema":"isosyll.personal-eval-status/v1", "state":state,
                      "stage":stage,"detail":detail,"reference_basis":REFERENCE_BASIS,
                      "partition":"dev","decoder":"live","activated":false});
    storage::atomic_replace(
        &root.join("STATUS.json"),
        &serde_json::to_vec_pretty(&value).map_err(err)?,
    )
    .map_err(err)
}

fn fresh_output(out: &Path, roots: &[&Path]) -> Result<PathBuf, String> {
    let out = std::path::absolute(out).map_err(err)?;
    if out
        .components()
        .any(|part| matches!(part, std::path::Component::ParentDir))
    {
        return Err("evaluation output must not contain parent traversal".into());
    }
    let parent = out
        .parent()
        .ok_or("evaluation output requires a parent directory")?;
    let name = out
        .file_name()
        .ok_or("evaluation output requires a fresh directory name")?;
    storage::confined_path(parent, Path::new(name)).map_err(err)?;
    if roots.iter().any(|root| out.starts_with(root)) {
        return Err("evaluation output must be outside the snapshot and model directories".into());
    }
    let mut parents = fs::DirBuilder::new();
    parents.recursive(true);
    #[cfg(unix)]
    parents.mode(0o700);
    parents.create(parent).map_err(err)?;
    let absolute = parent.canonicalize().map_err(err)?.join(name);
    if roots.iter().any(|root| absolute.starts_with(root)) {
        return Err("evaluation output must be outside the snapshot and model directories".into());
    }
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    builder.mode(0o700);
    builder.create(&absolute).map_err(err)?;
    storage::sync_dir(parent).map_err(err)?;
    Ok(absolute)
}

fn predict(
    root: &Path,
    name: &str,
    clips: &[Clip],
    decoder: &mut dyn Decoder,
) -> Result<Vec<ScoreRecord>, String> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    options.mode(0o600);
    let mut file = options.open(root.join(name)).map_err(err)?;
    storage::sync_dir(root).map_err(err)?;
    let mut rows = Vec::with_capacity(clips.len());
    for clip in clips {
        let record = ScoreRecord {
            id: clip.row.utt_id.clone(),
            speaker: clip.row.profile_id.clone(),
            dataset: DATASET.into(),
            reference: clip.row.text.clone(),
            hyp: decoder.decode(&clip.pcm)?.trim().to_owned(),
            duration_s: Some(clip.pcm.len() as f64 / 16_000.0),
            cluster_id: Some(clip.cluster.clone()),
            session_id: Some(clip.row.session_id.clone()),
            rate_bucket: Some(clip.row.measured_rate.clone()),
        };
        serde_json::to_writer(&mut file, &record).map_err(err)?;
        file.write_all(b"\n").map_err(err)?;
        file.sync_all().map_err(err)?;
        rows.push(record);
    }
    Ok(rows)
}

fn load_predict(
    root: &Path,
    name: &str,
    clips: &[Clip],
    identity: &ModelIdentity,
    factory: &mut impl FnMut(&crate::model::ModelDir) -> Result<Box<dyn Decoder>, String>,
) -> Result<Vec<ScoreRecord>, String> {
    let mut decoder = factory(&crate::model::ModelDir {
        root: identity.root.clone(),
    })?;
    if inputs::model(&identity.root)? != *identity {
        return Err("model changed while the decoder was loading".into());
    }
    predict(root, name, clips, decoder.as_mut())
}

fn run_with(
    args: &EvalArgs,
    mut factory: impl FnMut(&crate::model::ModelDir) -> Result<Box<dyn Decoder>, String>,
) -> Result<Value, String> {
    let snapshot = inputs::snapshot(&args.snapshot)?;
    let mut models = vec![inputs::model(&args.baseline)?];
    if let Some(candidate) = &args.candidate {
        models.push(inputs::model(candidate)?);
    }
    let mut roots: Vec<_> = models.iter().map(|model| model.root.as_path()).collect();
    roots.push(&snapshot.root);
    let out = fresh_output(&args.out, &roots)?;
    let mut stage = "protocol";
    let result = (|| -> Result<Value, String> {
        status(&out, "running", stage, None)?;
        let executable = std::env::current_exe().map_err(err)?;
        let protocol = json!({"schema":"isosyll.personal-eval-protocol/v1",
            "reference_basis":REFERENCE_BASIS,"metric_label":"Intended-prompt WER",
            "partition":"dev","decoder":"live","threads":1,"snapshot":snapshot,
            "models":models,"executable_sha256":crate::model::sha256_file(&executable).map_err(err)?,
            "source_commit":option_env!("ISOSYLL_BUILD_COMMIT").unwrap_or("unknown"),
            "normaliser_id":ultra_eval::normalise::NORMALISER_ID,
            "normaliser_sha256":ultra_eval::normalise::normaliser_sha256(),
            "cluster_policy":"connected components sharing session or prompt family",
            "leakage_check":"DEV versus train PCM, normalized reference and family within this snapshot; external training and replay history not certified",
            "bootstrap":{"alpha":ALPHA,"seed":SEED,"replicates":recommended_replicates(ALPHA)},
            "selection":"all active eligible DEV clips; no hypothesis-based exclusions",
            "sealed_look":false,"activated":false});
        put(&out, "PROTOCOL.json", &protocol)?;
        stage = "baseline-decoding";
        status(&out, "running", stage, None)?;
        let baseline = load_predict(
            &out,
            "baseline.jsonl",
            &snapshot.clips,
            &models[0],
            &mut factory,
        )?;
        let candidate = if let Some(model) = models.get(1) {
            stage = "candidate-decoding";
            status(&out, "running", stage, None)?;
            Some(load_predict(
                &out,
                "candidate.jsonl",
                &snapshot.clips,
                model,
                &mut factory,
            )?)
        } else {
            None
        };
        stage = "postflight-integrity";
        status(&out, "running", stage, None)?;
        inputs::postflight(&snapshot, &models)?;
        let weights = MacroWeights::equal([DATASET.to_owned()]).map_err(err)?;
        let config = BootstrapConfig {
            replicates: recommended_replicates(ALPHA),
            seed: SEED,
            alpha: ALPHA,
        };
        let score =
            score_report(&baseline, candidate.as_deref(), &weights, &config).map_err(err)?;
        let report = json!({"schema":"isosyll.personal-eval-report/v1",
            "metric_label":"Intended-prompt WER","reference_basis":REFERENCE_BASIS,
            "partition":"dev","decoder":"live","score":score,
            "rate_slices":{"baseline":score_rate_slices(&baseline),
                "candidate":candidate.as_deref().map(score_rate_slices)},
            "protocol_sha256":crate::model::sha256_file(&out.join("PROTOCOL.json")).map_err(err)?,
            "baseline_predictions_sha256":crate::model::sha256_file(&out.join("baseline.jsonl")).map_err(err)?,
            "candidate_predictions_sha256":candidate.as_ref().map(|_| crate::model::sha256_file(&out.join("candidate.jsonl"))).transpose().map_err(err)?,
            "activated":false});
        stage = "report-publication";
        put(&out, "REPORT.json", &report)?;
        status(&out, "completed", "completed", None)?;
        Ok(report)
    })();
    if let Err(reason) = &result {
        let _ = put(
            &out,
            "FAILURE.json",
            &json!({"stage":stage,"reason":reason}),
        );
        let _ = status(&out, "failed", stage, Some(reason));
    }
    result.map_err(|reason| format!("{reason}; evaluation outputs retained at {}", out.display()))
}

pub(super) fn run(args: &EvalArgs) -> Result<(), String> {
    let report = run_with(args, |dir| {
        Ok(Box::new(crate::decode::LiveDecoder::new(dir, 1)?) as Box<dyn Decoder>)
    })?;
    let score = &report["score"];
    println!(
        "Intended-prompt WER · DEV · live decoder · {} utterances",
        score["system_a"]["utterances"]
    );
    println!("Baseline: {}", score["system_a"]["pooled_wer"]);
    if args.candidate.is_some() {
        println!("Candidate: {}", score["system_b"]["pooled_wer"]);
        if score["comparison"]["pooled_delta"]["limited"] == true {
            println!("Comparison interval: LIMITED (too few independent session/family clusters)");
        }
    }
    println!(
        "Private protocol, predictions and report: {}",
        args.out.display()
    );
    Ok(())
}

#[cfg(test)]
#[path = "personal_eval/tests.rs"]
mod tests;
