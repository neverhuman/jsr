//! Fully synthetic proof fixture: actual snapshot verification and Rust scoring, no inference.
use super::*;
use crate::personal_eval::inputs;
use serde_json::{json, Value};
use ultra_eval::score::ScoreRecord;
use ultra_personal::{sha256_hex, DataSplit, PendingSave, ProfileLedger, PromptItem, PromptTier};

fn model(root: &Path, name: &str) -> PathBuf {
    let root = root.join(name);
    let mut manifest = String::new();
    for path in [
        "arch.json",
        "weights.int8.safetensors",
        "tokens.txt",
        "bpe.model",
        "mel_fbank.f32",
        "lm/live.ulm",
        "lm/final.ulm",
        "lm/t2.utfr",
        "final/arch.json",
        "final/weights.int8.safetensors",
        "final/content-fit.json",
        "final/content-lexicon.json",
    ] {
        let file = root.join(path);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        let bytes = format!("synthetic {name} {path}");
        fs::write(file, &bytes).unwrap();
        manifest.push_str(&format!("{}  {path}\n", sha256_hex(bytes.as_bytes())));
    }
    fs::write(root.join("MANIFEST"), manifest).unwrap();
    root
}

fn put(root: &Path, name: &str, value: &Value) -> String {
    let bytes = serde_json::to_vec_pretty(value).unwrap();
    fs::write(root.join(name), &bytes).unwrap();
    sha256_hex(&bytes)
}

fn fixture() -> (tempfile::TempDir, PathBuf, ProfileRecord, String) {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let device = DeviceIdentity {
        os: "fixture".into(),
        backend: "mic".into(),
        device_id: Some("stable".into()),
        device_name: "fixture".into(),
        sample_rate_hz: 48_000,
        channels: 1,
        sample_format: "f32".into(),
        channel_policy: "mono".into(),
    };
    let store = ProfileStore::new(root.join("private"));
    let profile = store
        .open_or_create_for_device("speaker", device, 1)
        .unwrap();
    let mut ledger = ProfileLedger::open(store.profile_dir(&profile.profile_id).unwrap()).unwrap();
    for (index, rate) in [RateBucket::Normal, RateBucket::Fast, RateBucket::Turbo]
        .into_iter()
        .enumerate()
    {
        let text = format!("Synthetic held out reference number {}", index);
        let prompt = (0..1024)
            .map(|n| {
                PromptItem::new(
                    PromptTier::CorePhonetic,
                    "fixture",
                    &text,
                    &text,
                    Some(&format!("independent-family-{index}-{n}")),
                )
            })
            .find(|p| p.split == DataSplit::Dev)
            .unwrap();
        let pcm = vec![index as i16 + 1; 3200];
        let mut measured = ultra_personal::measure_rate(&text, &pcm);
        measured.measured_bucket = rate;
        let pending = PendingSave {
            attempt_id: index as u64,
            prompt,
            live_hyp: text,
            final_hyp: None,
            pcm_16k: pcm,
            word_sim: 1.0,
            char_sim: 1.0,
            rate: measured,
            target_rate: rate,
            high_value_error: false,
            acoustic_drift: false,
            note: "synthetic".into(),
            captured_at_ms: 0,
            commit_deadline_ms: 0,
        };
        ledger
            .commit_pending(
                &pending,
                "same-dependent-session",
                &profile.profile_id,
                &profile.chain_revision_id,
                1,
            )
            .unwrap();
    }
    let snapshot_dir = root.join("snapshot");
    ledger
        .export_portable_snapshot("fixture", &snapshot_dir)
        .unwrap();
    drop(ledger);
    let snapshot = inputs::snapshot(&snapshot_dir).unwrap();
    let baseline = evidence::complete_model(&model(&root, "baseline")).unwrap();
    let candidate = evidence::complete_model(&model(&root, "candidate")).unwrap();
    let out = root.join("evaluation");
    fs::create_dir(&out).unwrap();
    let executable = "f".repeat(64);
    let protocol = json!({"schema":"isosyll.personal-eval-protocol/v1","metric_label":"Intended-prompt WER",
        "partition":"dev","decoder":"live","reference_basis":"intended_prompt_not_verified_verbatim",
        "normaliser_id":ultra_eval::normalise::NORMALISER_ID,"normaliser_sha256":ultra_eval::normalise::normaliser_sha256(),
        "sealed_look":false,"activated":false,"threads":1,
        "selection":"all active eligible DEV clips; no hypothesis-based exclusions",
        "cluster_policy":"connected components sharing session or prompt family",
        "bootstrap":{"alpha":0.05,"seed":20_261_130u64,"replicates":ultra_eval::bootstrap::recommended_replicates(0.05)},
        "snapshot":snapshot,"models":[baseline,candidate],"executable_sha256":executable});
    let protocol_hash = put(&out, "PROTOCOL.json", &protocol);
    let rows = |candidate: bool| {
        snapshot
            .clips
            .iter()
            .map(|clip| ScoreRecord {
                id: clip.row.utt_id.clone(),
                speaker: clip.row.profile_id.clone(),
                dataset: "personal-dev".into(),
                reference: clip.row.text.clone(),
                hyp: if candidate {
                    clip.row.text.clone()
                } else {
                    "wrong".into()
                },
                duration_s: Some(clip.pcm.len() as f64 / 16_000.0),
                cluster_id: Some(clip.cluster.clone()),
                session_id: Some(clip.row.session_id.clone()),
                rate_bucket: Some(clip.row.measured_rate.clone()),
            })
            .collect::<Vec<_>>()
    };
    let a = rows(false);
    let b = rows(true);
    let predictions = |name: &str, rows: &[ScoreRecord]| {
        let bytes = rows
            .iter()
            .map(|row| serde_json::to_string(row).unwrap() + "\n")
            .collect::<String>();
        fs::write(out.join(name), &bytes).unwrap();
        sha256_hex(bytes.as_bytes())
    };
    let a_hash = predictions("baseline.jsonl", &a);
    let b_hash = predictions("candidate.jsonl", &b);
    let score = ultra_eval::score::score_report(
        &a,
        Some(&b),
        &ultra_eval::corpus::MacroWeights::equal(["personal-dev".into()]).unwrap(),
        &ultra_eval::bootstrap::BootstrapConfig {
            replicates: ultra_eval::bootstrap::recommended_replicates(0.05),
            seed: 20_261_130,
            alpha: 0.05,
        },
    )
    .unwrap();
    put(
        &out,
        "REPORT.json",
        &json!({"schema":"isosyll.personal-eval-report/v1","metric_label":"Intended-prompt WER",
        "partition":"dev","decoder":"live","reference_basis":"intended_prompt_not_verified_verbatim", "score":score,
        "protocol_sha256":protocol_hash,"baseline_predictions_sha256":a_hash,"candidate_predictions_sha256":b_hash,
        "activated":false,"rate_slices":{"baseline":ultra_eval::score::score_rate_slices(&a),"candidate":ultra_eval::score::score_rate_slices(&b)}}),
    );
    put(
        &out,
        "STATUS.json",
        &json!({"schema":"isosyll.personal-eval-status/v1","partition":"dev","decoder":"live",
        "reference_basis":"intended_prompt_not_verified_verbatim","state":"completed","stage":"completed"}),
    );
    (tmp, out, profile, executable)
}

#[test]
fn complete_paired_proof_admits_all_rates_and_preserves_limited_cluster_label() {
    let (_tmp, out, profile, executable) = fixture();
    let admitted = evidence::admit(&out, &profile, &executable, RateBucket::All).unwrap();
    assert_eq!(admitted.proof.candidate_wer, 0.0);
    assert_eq!(admitted.proof.rates.len(), 3);
    assert!(admitted.proof.limited_clusters);
    assert_eq!(admitted.proof.profile_id, profile.profile_id);
}

#[test]
fn altered_predictions_weights_executable_and_foreign_profile_fail_admission() {
    for mutation in ["predictions", "model", "executable", "profile"] {
        let (_tmp, out, mut profile, mut executable) = fixture();
        match mutation {
            "predictions" => {
                fs::write(out.join("candidate.jsonl"), b"changed predictions").unwrap()
            }
            "model" => fs::write(
                out.parent()
                    .unwrap()
                    .join("candidate/weights.int8.safetensors"),
                b"changed",
            )
            .unwrap(),
            "executable" => executable = "0".repeat(64),
            _ => profile.profile_id = "foreign-profile".into(),
        }
        assert!(
            evidence::admit(&out, &profile, &executable, RateBucket::All).is_err(),
            "{mutation}"
        );
    }
}
