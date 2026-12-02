//! Idle-aware single-input background teacher queue for `F1 Cockpit` natural live speech.
//!
//! Concurrency & safety invariants:
//! - Strictly read-only on `ledger.jsonl` and `live_inbox.jsonl`.
//! - Sole writer of `<profile_dir>/live_teacher_scores.jsonl` and `live_worker.status.json`.
//! - Yields CPU while `<profile_dir>/live_asr_awake.flag` is present (with bounded defer cap)
//!   so live transcription never suffers audio backlog.
//! - Exits cleanly after `idle_exit_sec` with an empty queue to release multi-GiB teacher RAM.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ultra_frontend::read_audio_16k_mono;
use ultra_personal::{
    sha256_hex, LiveClipCapture, LiveInboxStore, LiveTeacherScore, LiveWorkerStatus,
};

use crate::download::resolve_hf_token;
use crate::ensure_model::ensure_model_ready_in_dirs;
use crate::infer::{load_teacher_engine, TeacherEngine};
use crate::math::PrecisionMode;
use crate::registry::{lookup_model, search_models_dirs};
use crate::TeacherError;

const MAX_ASR_DEFER_MS: u64 = 12_000;
const MAX_CLIP_RETRIES: u32 = 2;
const STOP_SIGNAL_FILE: &str = "live_worker.stop";

/// Configuration for `ultra-teacher live-queue`.
#[derive(Debug, Clone)]
pub struct LiveQueueConfig {
    pub models_csv: String,
    pub models_dir: Option<PathBuf>,
    pub precision: PrecisionMode,
    pub threads: usize,
    pub auto_pull: bool,
    pub allow_noncommercial: bool,
    pub token_file: Option<PathBuf>,
    pub watch: bool,
    pub poll_ms: u64,
    pub idle_exit_sec: u64,
}

#[derive(Debug, Clone, Default)]
pub struct LiveQueueSummary {
    pub captured_clips: usize,
    pub newly_scored: usize,
    pub remaining: usize,
    pub errors: usize,
}

struct LiveWorkerLock {
    path: PathBuf,
}

impl LiveWorkerLock {
    fn acquire(profile_dir: &Path) -> Result<Self, TeacherError> {
        validate_live_profile_dir(profile_dir)?;
        let path = profile_dir.join("live_worker.lock");
        if path.exists() && is_lock_stale(&path) {
            let _ = fs::remove_file(&path);
        }
        let mut f = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .map_err(|e| {
                TeacherError::Config(format!(
                    "live teacher worker lock busy at {} ({e})",
                    path.display()
                ))
            })?;
        writeln!(f, "pid={}\nstarted_ms={}", std::process::id(), now_ms())?;
        Ok(Self { path })
    }
}

impl Drop for LiveWorkerLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn is_lock_stale(path: &Path) -> bool {
    let Ok(raw) = fs::read_to_string(path) else {
        return false;
    };
    let pid = raw
        .lines()
        .find_map(|l| l.strip_prefix("pid="))
        .and_then(|s| s.trim().parse::<u32>().ok());
    let Some(pid) = pid else {
        return fs::metadata(path)
            .and_then(|m| m.modified())
            .is_ok_and(|t| t.elapsed().unwrap_or_default() > Duration::from_secs(5));
    };
    #[cfg(target_os = "linux")]
    {
        !Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        !std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        false
    }
}

fn validate_live_profile_dir(profile_dir: &Path) -> Result<(), TeacherError> {
    if !profile_dir.is_dir() {
        return Err(TeacherError::Config(format!(
            "profile directory '{}' does not exist",
            profile_dir.display()
        )));
    }
    if profile_dir.join("portable_manifest.json").exists() {
        return Err(TeacherError::Config(
            "refusing to run live teacher queue against an immutable portable dataset".into(),
        ));
    }
    if !profile_dir.join("profile.json").is_file() {
        return Err(TeacherError::Config(format!(
            "'{}' is not a native personal profile (missing profile.json)",
            profile_dir.display()
        )));
    }
    Ok(())
}

fn pcm16_sha256(pcm: &[i16]) -> String {
    let bytes: Vec<u8> = pcm.iter().flat_map(|s| s.to_le_bytes()).collect();
    sha256_hex(&bytes)
}

/// Score one single live clip strictly reference-blind and `fsync`-append 1 score row.
pub fn score_live_clip(
    profile_dir: &Path,
    cap: &LiveClipCapture,
    engine: &mut dyn TeacherEngine,
) -> Result<LiveTeacherScore, TeacherError> {
    let wav_path = profile_dir.join(&cap.audio_relpath);
    let pcm = read_audio_16k_mono(&wav_path).map_err(|e| {
        TeacherError::Format(format!("read live WAV '{}': {e}", wav_path.display()))
    })?;
    let actual_sha = pcm16_sha256(&pcm);
    if actual_sha != cap.audio_sha256 {
        return Err(TeacherError::Format(format!(
            "live clip '{}' WAV SHA mismatch (expected {}, found {})",
            cap.clip_id, cap.audio_sha256, actual_sha
        )));
    }
    let out = engine.transcribe_pcm16k(&pcm)?;
    let score = LiveTeacherScore::from_inference(
        cap,
        engine.model_id().to_owned(),
        engine.model_rev().to_owned(),
        engine.precision().as_str().to_owned(),
        out.text,
        out.mean_token_prob,
        out.min_token_prob,
        out.no_speech_prob,
        out.compression_ratio,
        out.infer_ms,
        now_ms(),
    );
    LiveInboxStore::append_teacher_score(profile_dir, &score)?;
    Ok(score)
}

/// Drain the live-speech teacher queue using pre-loaded engines (testable with mock engines).
pub fn run_live_queue_with_engines(
    profile_dir: &Path,
    engines: &mut [Box<dyn TeacherEngine>],
    watch: bool,
    poll_ms: u64,
    idle_exit_sec: u64,
    max_idle_polls: Option<usize>,
) -> Result<LiveQueueSummary, TeacherError> {
    let _lock = LiveWorkerLock::acquire(profile_dir)?;
    let stop_file = profile_dir.join(STOP_SIGNAL_FILE);
    let _ = fs::remove_file(&stop_file);
    let model_names: Vec<String> = engines.iter().map(|e| e.model_id().to_owned()).collect();
    let mut summary = LiveQueueSummary::default();
    let mut idle_since: Option<Instant> = None;
    let mut idle_polls = 0usize;
    let mut deferred_since: Option<Instant> = None;
    let mut fail_counts: BTreeMap<String, u32> = BTreeMap::new();
    let mut poisoned: BTreeSet<String> = BTreeSet::new();

    loop {
        if stop_file.is_file() {
            let _ = fs::remove_file(&stop_file);
            return Ok(summary);
        }
        let inbox = LiveInboxStore::open(profile_dir)?;
        summary.captured_clips = inbox.captures().len();

        let total_unscored: usize = engines
            .iter()
            .map(|e| inbox.unscored_count(e.model_id(), e.model_rev(), e.precision().as_str()))
            .sum::<usize>()
            .saturating_sub(poisoned.len());

        let next_job = engines.iter().enumerate().find_map(|(ei, eng)| {
            inbox
                .next_unscored_clip_excluding(
                    eng.model_id(),
                    eng.model_rev(),
                    eng.precision().as_str(),
                    &poisoned,
                )
                .cloned()
                .map(|cap| (ei, cap))
        });

        let Some((engine_idx, cap)) = next_job else {
            summary.remaining = 0;
            let _ = LiveWorkerStatus {
                state: "idle".to_owned(),
                active_clip_id: None,
                queued_count: 0,
                scored_count: summary.newly_scored,
                models: model_names.clone(),
                download_status: None,
                last_error: None,
                updated_at_ms: now_ms(),
            }
            .save(profile_dir);
            if !watch {
                return Ok(summary);
            }
            idle_polls += 1;
            if max_idle_polls.is_some_and(|m| idle_polls >= m) {
                return Ok(summary);
            }
            let started = *idle_since.get_or_insert_with(Instant::now);
            if idle_exit_sec > 0 && started.elapsed() >= Duration::from_secs(idle_exit_sec) {
                return Ok(summary);
            }
            thread::sleep(Duration::from_millis(poll_ms.clamp(100, 5_000)));
            continue;
        };

        idle_since = None;
        idle_polls = 0;

        // Yield CPU while real-time live ASR is actively decoding, up to MAX_ASR_DEFER_MS.
        if LiveInboxStore::is_asr_awake(profile_dir) {
            let defer_start = *deferred_since.get_or_insert_with(Instant::now);
            if (defer_start.elapsed().as_millis() as u64) < MAX_ASR_DEFER_MS {
                let _ = LiveWorkerStatus {
                    state: "paused_for_asr".to_owned(),
                    active_clip_id: Some(cap.clip_id.clone()),
                    queued_count: total_unscored,
                    scored_count: summary.newly_scored,
                    models: model_names.clone(),
                    download_status: None,
                    last_error: None,
                    updated_at_ms: now_ms(),
                }
                .save(profile_dir);
                thread::sleep(Duration::from_millis(250));
                continue;
            }
        }
        deferred_since = None;

        let _ = LiveWorkerStatus {
            state: "scoring".to_owned(),
            active_clip_id: Some(cap.clip_id.clone()),
            queued_count: total_unscored,
            scored_count: summary.newly_scored,
            models: model_names.clone(),
            download_status: None,
            last_error: None,
            updated_at_ms: now_ms(),
        }
        .save(profile_dir);

        match score_live_clip(profile_dir, &cap, &mut *engines[engine_idx]) {
            Ok(_) => {
                summary.newly_scored += 1;
                fail_counts.remove(&cap.clip_id);
            }
            Err(err) => {
                summary.errors += 1;
                let fails = fail_counts.entry(cap.clip_id.clone()).or_insert(0);
                *fails += 1;
                if *fails >= MAX_CLIP_RETRIES {
                    poisoned.insert(cap.clip_id.clone());
                }
                let _ = LiveWorkerStatus {
                    state: "error".to_owned(),
                    active_clip_id: Some(cap.clip_id.clone()),
                    queued_count: total_unscored,
                    scored_count: summary.newly_scored,
                    models: model_names.clone(),
                    download_status: None,
                    last_error: Some(err.to_string()),
                    updated_at_ms: now_ms(),
                }
                .save(profile_dir);
                if !watch {
                    return Err(err);
                }
                thread::sleep(Duration::from_millis(poll_ms.clamp(100, 5_000)));
            }
        }
    }
}

/// CLI entrypoint: ensure/auto-pull configured teacher models, load engines, and run live queue.
pub fn run_live_queue_cli(
    profile_dir: &Path,
    cfg: &LiveQueueConfig,
) -> Result<LiveQueueSummary, TeacherError> {
    validate_live_profile_dir(profile_dir)?;
    let search_dirs = search_models_dirs(cfg.models_dir.as_ref());
    let token = resolve_hf_token(cfg.token_file.as_deref());
    let aliases: Vec<String> = cfg
        .models_csv
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    if aliases.is_empty() {
        return Err(TeacherError::Config("no teacher model specified".into()));
    }

    let mut engines = Vec::with_capacity(aliases.len());
    for alias in &aliases {
        let spec = lookup_model(alias)?;
        let res = ensure_model_ready_in_dirs(
            spec,
            &search_dirs,
            cfg.auto_pull,
            cfg.allow_noncommercial,
            token.as_deref(),
            |msg| {
                let state = if msg.starts_with("Pulling") {
                    "downloading"
                } else {
                    "checking_model"
                };
                let _ = LiveWorkerStatus {
                    state: state.to_owned(),
                    active_clip_id: None,
                    queued_count: 0,
                    scored_count: 0,
                    models: aliases.clone(),
                    download_status: Some(msg.to_owned()),
                    last_error: None,
                    updated_at_ms: now_ms(),
                }
                .save(profile_dir);
            },
        );
        let (dir, meta) = match res {
            Ok(v) => v,
            Err(err) => {
                let _ = LiveWorkerStatus {
                    state: "error".to_owned(),
                    active_clip_id: None,
                    queued_count: 0,
                    scored_count: 0,
                    models: aliases.clone(),
                    download_status: None,
                    last_error: Some(err.to_string()),
                    updated_at_ms: now_ms(),
                }
                .save(profile_dir);
                return Err(err);
            }
        };
        engines.push(load_teacher_engine(
            spec,
            &dir,
            &meta.revision,
            cfg.precision,
            cfg.threads,
        )?);
    }

    run_live_queue_with_engines(
        profile_dir,
        &mut engines,
        cfg.watch,
        cfg.poll_ms,
        cfg.idle_exit_sec,
        None,
    )
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
#[path = "live_queue_tests.rs"]
mod tests;
