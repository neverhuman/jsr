use std::collections::BTreeMap;
use std::fs;

use ultra_personal::{
    AgreementConfig, AgreementOutcome, DeviceIdentity, LiveInboxStore, LiveWorkerStatus,
    ProfileLedger, ProfileRecord,
};

use crate::download::DownloadedModelMeta;
use crate::ensure_model::{check_model_availability, ensure_model_ready, ModelAvailability};
use crate::infer::{TeacherEngine, TeacherOutput};
use crate::live_queue::run_live_queue_with_engines;
use crate::math::PrecisionMode;
use crate::registry::lookup_model;
use crate::TeacherError;

struct MockTeacher {
    text: String,
    mean_prob: f32,
}

impl TeacherEngine for MockTeacher {
    fn model_id(&self) -> &str {
        "thewhisper-large-v3-turbo"
    }
    fn model_rev(&self) -> &str {
        "2495b5a00a3bafe2f9320f99ca8913201f6a7b91"
    }
    fn precision(&self) -> PrecisionMode {
        PrecisionMode::Int8
    }
    fn transcribe_pcm16k(&mut self, _pcm_16k: &[i16]) -> Result<TeacherOutput, TeacherError> {
        Ok(TeacherOutput {
            text: self.text.clone(),
            tokens: Vec::new(),
            word_scores: Vec::new(),
            mean_token_prob: self.mean_prob,
            min_token_prob: self.mean_prob - 0.05,
            avg_logprob: -0.05,
            no_speech_prob: Some(0.01),
            compression_ratio: 1.0,
            infer_ms: 12,
        })
    }
}

fn synthetic_pcm(secs: f32) -> Vec<i16> {
    let n = (secs * 16_000.0) as usize;
    (0..n)
        .map(|i| (((i % 70) as f32 / 70.0 - 0.5) * 8_000.0) as i16)
        .collect()
}

fn write_synthetic_profile(dir: &std::path::Path) -> ProfileRecord {
    let profile = ProfileRecord::new(
        "test-speaker",
        DeviceIdentity {
            os: "test".into(),
            backend: "synthetic".into(),
            device_id: Some("synthetic:live-queue".into()),
            device_name: "Synthetic queue source".into(),
            sample_rate_hz: 16_000,
            channels: 1,
            sample_format: "i16".into(),
            channel_policy: "mono".into(),
        },
        1_000,
    );
    fs::write(
        dir.join("profile.json"),
        serde_json::to_vec(&profile).unwrap(),
    )
    .unwrap();
    profile
}

#[test]
fn live_queue_scores_captured_clips_and_reconciles_auto_admit_end_to_end() {
    let tmp = tempfile::tempdir().unwrap();
    let profile = write_synthetic_profile(tmp.path());
    let mut ledger = ProfileLedger::open(tmp.path()).unwrap();
    let mut inbox = LiveInboxStore::open(tmp.path()).unwrap();

    let pcm = synthetic_pcm(2.0);
    let cap = inbox
        .capture_clip(
            "sess_live",
            1,
            0,
            pcm.len() as u64,
            "YESTERDAY WAS TERRIBLE",
            0.93,
            0.85,
            &pcm,
            1_000,
        )
        .unwrap()
        .unwrap();

    let mut engines: Vec<Box<dyn TeacherEngine>> = vec![Box::new(MockTeacher {
        text: "Yesterday was terrible.".into(),
        mean_prob: 0.96,
    })];
    let summary =
        run_live_queue_with_engines(tmp.path(), &mut engines, false, 100, 0, Some(1)).unwrap();
    assert_eq!(summary.newly_scored, 1);
    assert_eq!(summary.remaining, 0);

    let status = LiveWorkerStatus::load(tmp.path()).unwrap();
    assert_eq!(status.state, "idle");

    let cfg = AgreementConfig::default();
    let (auto, flagged) = inbox
        .reconcile_scores(
            &mut ledger,
            "sess_live",
            &profile.profile_id,
            &profile.chain_revision_id,
            &cfg,
            2_000,
        )
        .unwrap();
    assert_eq!(auto, vec![cap.clip_id]);
    assert!(flagged.is_empty());
    let captures = ledger.materialize().unwrap().captures;
    assert_eq!(captures.len(), 1);
    assert_eq!(captures[0].profile_id, profile.profile_id);
    assert_eq!(captures[0].chain_revision_id, profile.chain_revision_id);
}

#[test]
fn ensure_model_reports_missing_and_refuses_corrupt_weights_fail_closed() {
    let tmp = tempfile::tempdir().unwrap();
    let spec = lookup_model("thewhisper-large-v3-turbo").unwrap();
    assert!(matches!(
        check_model_availability(spec, tmp.path()),
        ModelAvailability::Missing { .. }
    ));
    let err = ensure_model_ready(spec, tmp.path(), false, false, None, |_| {}).unwrap_err();
    assert!(err.to_string().contains("--auto-pull"));

    // Create a corrupt model directory (wrong manifest hash) -> must fail closed!
    let rev = "2495b5a00a3bafe2f9320f99ca8913201f6a7b91";
    let dir = tmp
        .path()
        .join(format!("{}@{}", spec.dir_prefix(), &rev[..12]));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("model.safetensors"), b"corrupt").unwrap();
    let mut files = BTreeMap::new();
    files.insert("model.safetensors".to_owned(), "0".repeat(64));
    let meta = DownloadedModelMeta {
        alias: spec.alias.to_owned(),
        repo_id: spec.repo_id.to_owned(),
        revision: rev.to_owned(),
        license: spec.license.to_owned(),
        commercial_ok: spec.commercial_ok,
        arch: spec.arch.as_str().to_owned(),
        downloaded_at_ms: 1,
        files,
    };
    fs::write(
        dir.join("model_meta.json"),
        serde_json::to_vec(&meta).unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("MANIFEST.sha256"),
        format!("{}  model.safetensors\n", "0".repeat(64)),
    )
    .unwrap();
    assert!(matches!(
        check_model_availability(spec, tmp.path()),
        ModelAvailability::Corrupt { .. }
    ));
    let err = ensure_model_ready(spec, tmp.path(), true, false, None, |_| {}).unwrap_err();
    assert!(err.to_string().contains("damaged model"));
    let _ = AgreementOutcome::SkipNoise {
        reason: String::new(),
    };
}

#[test]
fn watch_mode_skips_poison_clip_and_scores_healthy_clips() {
    let tmp = tempfile::tempdir().unwrap();
    write_synthetic_profile(tmp.path());
    // Also plant a stale lock with an impossible dead PID to verify reclamation.
    fs::write(tmp.path().join("live_worker.lock"), b"pid=99999999\n").unwrap();
    let mut inbox = LiveInboxStore::open(tmp.path()).unwrap();
    let pcm: Vec<i16> = (0..32_000).map(|i| ((i % 120) as i16) * 80).collect();

    let healthy = inbox
        .capture_clip(
            "s1",
            1,
            0,
            pcm.len() as u64,
            "healthy clip gets scored",
            0.94,
            0.88,
            &pcm,
            1_000,
        )
        .unwrap()
        .unwrap();
    let broken = inbox
        .capture_clip(
            "s1",
            2,
            0,
            pcm.len() as u64,
            "broken clip has missing wav",
            0.94,
            0.88,
            &pcm,
            2_000,
        )
        .unwrap()
        .unwrap();
    fs::remove_file(tmp.path().join(&broken.audio_relpath)).unwrap();

    let mut engines: Vec<Box<dyn TeacherEngine>> = vec![Box::new(MockTeacher {
        text: "Healthy clip gets scored.".into(),
        mean_prob: 0.96,
    })];
    let summary =
        run_live_queue_with_engines(tmp.path(), &mut engines, true, 100, 10, Some(1)).unwrap();
    assert_eq!(summary.newly_scored, 1);
    assert_eq!(summary.errors, 2);

    let reloaded = LiveInboxStore::open(tmp.path()).unwrap();
    assert!(reloaded
        .next_unscored_clip(
            "thewhisper-large-v3-turbo",
            "2495b5a00a3bafe2f9320f99ca8913201f6a7b91",
            "int8"
        )
        .is_some_and(|c| c.clip_id == broken.clip_id));
    assert_ne!(healthy.clip_id, broken.clip_id);
}
