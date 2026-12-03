//! Background bounded disk writer (`cap=16`), low-priority `ultra-teacher` process lifecycle,
//! graceful stop signaling, and read-only teacher model inventory queries for `F1 Cockpit` Live Learn.
#![forbid(unsafe_code)]

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::Deserialize;
use ultra_personal::live_inbox::{persist_clip_to_disk, LiveClipCapture};
use ultra_personal::{DeviceIdentity, LiveInboxStore, ProfileStore};

use super::super::app::TrainUiConfig;

/// Startup configuration for `F1 Cockpit` Live Learn (`--learn`, `--teacher-model`, etc.).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveLearnConfig {
    pub enabled: bool,
    pub teacher_model: String,
    pub teacher_models_dir: Option<PathBuf>,
    pub auto_pull: bool,
    pub allow_noncommercial: bool,
}

impl Default for LiveLearnConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            teacher_model: "thewhisper-large-v3-turbo".to_owned(),
            teacher_models_dir: None,
            auto_pull: true,
            allow_noncommercial: false,
        }
    }
}

/// UI/control feedback emitted by Live Learn actions back to the TUI event loop.
#[derive(Debug, Default)]
pub struct LiveLearnOutcome {
    pub dirty: bool,
    pub toast: Option<String>,
    pub pause_mic: Option<bool>,
}

pub(super) struct OpenedProfile {
    pub device: DeviceIdentity,
    pub profile_id: String,
    pub chain_revision_id: String,
    pub profile_dir: PathBuf,
    pub inbox: LiveInboxStore,
}

pub(super) fn open_profile_for_live_learn(
    train_cfg: &TrainUiConfig,
    device: Option<&DeviceIdentity>,
    fallback_source: &str,
    now_ms: u64,
) -> Result<OpenedProfile, String> {
    let store = match &train_cfg.personal_dir {
        Some(dir) => ProfileStore::new(dir),
        None => ProfileStore::new(ProfileStore::default_root()),
    };
    let dev = match device {
        Some(d) => d.clone(),
        None => DeviceIdentity {
            os: std::env::consts::OS.to_owned(),
            backend: "default".to_owned(),
            device_id: None,
            device_name: fallback_source.to_owned(),
            sample_rate_hz: 16_000,
            channels: 1,
            sample_format: "i16".to_owned(),
            channel_policy: "mono".to_owned(),
        },
    };
    let speaker = match std::env::var("USER") {
        Ok(v) if !v.is_empty() => v,
        _ => match std::env::var("USERNAME") {
            Ok(v) if !v.is_empty() => v,
            _ => "speaker".to_owned(),
        },
    };
    let profile = match train_cfg.profile.as_deref() {
        Some(id) if !id.eq_ignore_ascii_case("auto") => {
            store.load_profile(id).map_err(|e| e.to_string())?
        }
        _ => store
            .open_or_create_for_device(&speaker, dev.clone(), now_ms)
            .map_err(|e| e.to_string())?,
    };
    if dev
        .device_id
        .as_deref()
        .is_none_or(|id| id.trim().is_empty())
        || profile.device != dev
        || profile.chain_revision_id != dev.chain_revision_id()
    {
        return Err(
            "Live Learn profile does not match the complete stable microphone capture chain".into(),
        );
    }
    let profile_dir = store
        .profile_dir(&profile.profile_id)
        .map_err(|e| e.to_string())?;
    let inbox = LiveInboxStore::open(&profile_dir).map_err(|e| e.to_string())?;
    Ok(OpenedProfile {
        device: profile.device,
        profile_id: profile.profile_id,
        chain_revision_id: profile.chain_revision_id,
        profile_dir,
        inbox,
    })
}

const WRITER_QUEUE_CAP: usize = 16;
const STOP_SIGNAL_FILE: &str = "live_worker.stop";

pub(super) struct LiveClipWriteJob {
    pub session_id: String,
    pub segment_id: u64,
    pub start_sample: u64,
    pub end_sample: u64,
    pub fast_text: String,
    pub mean_conf: f32,
    pub min_conf: f32,
    pub low_conf_words: Vec<String>,
    pub pcm_16k: Vec<i16>,
    pub now_ms: u64,
}

pub(super) enum LiveClipWriteReceipt {
    Saved {
        segment_id: u64,
        capture: LiveClipCapture,
    },
    Skipped {
        segment_id: u64,
    },
    Error {
        segment_id: u64,
        message: String,
    },
}

/// Bounded asynchronous disk writer so WAV + JSONL `fsync` never stalls the TUI event loop.
pub(super) struct LiveClipWriter {
    tx: Option<SyncSender<LiveClipWriteJob>>,
    rx: Receiver<LiveClipWriteReceipt>,
    handle: Option<JoinHandle<()>>,
}

impl LiveClipWriter {
    pub(super) fn spawn(profile_dir: PathBuf) -> Self {
        let (job_tx, job_rx) = mpsc::sync_channel::<LiveClipWriteJob>(WRITER_QUEUE_CAP);
        let (res_tx, res_rx) = mpsc::sync_channel::<LiveClipWriteReceipt>(WRITER_QUEUE_CAP);
        let handle = thread::Builder::new()
            .name("isosyll-live-writer".into())
            .spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    let receipt = match persist_clip_to_disk(
                        &profile_dir,
                        &job.session_id,
                        job.segment_id,
                        job.start_sample,
                        job.end_sample,
                        &job.fast_text,
                        job.mean_conf,
                        job.min_conf,
                        job.low_conf_words,
                        &job.pcm_16k,
                        job.now_ms,
                    ) {
                        Ok(Some(capture)) => LiveClipWriteReceipt::Saved {
                            segment_id: job.segment_id,
                            capture,
                        },
                        Ok(None) => LiveClipWriteReceipt::Skipped {
                            segment_id: job.segment_id,
                        },
                        Err(err) => LiveClipWriteReceipt::Error {
                            segment_id: job.segment_id,
                            message: err.to_string(),
                        },
                    };
                    if res_tx.send(receipt).is_err() {
                        break;
                    }
                }
            })
            .ok();
        Self {
            tx: Some(job_tx),
            rx: res_rx,
            handle,
        }
    }

    pub(super) fn try_enqueue(&self, job: LiveClipWriteJob) -> Result<(), String> {
        let Some(tx) = self.tx.as_ref() else {
            return Err("live clip writer shut down".into());
        };
        match tx.try_send(job) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_)) => {
                Err("live clip disk queue full (16 clips) — dropped 1 clip".into())
            }
            Err(TrySendError::Disconnected(_)) => Err("live clip writer disconnected".into()),
        }
    }

    pub(super) fn drain_receipts(&self) -> Vec<LiveClipWriteReceipt> {
        let mut out = Vec::new();
        while let Ok(r) = self.rx.try_recv() {
            out.push(r);
        }
        out
    }

    pub(super) fn shutdown(&mut self) -> Vec<LiveClipWriteReceipt> {
        self.tx.take();
        let mut receipts = Vec::new();
        if let Some(handle) = self.handle.take() {
            // Keep draining bounded acknowledgments while the accepted job prefix flushes.
            while let Ok(receipt) = self.rx.recv() {
                receipts.push(receipt);
            }
            let _ = handle.join();
        }
        receipts.extend(self.drain_receipts());
        receipts
    }
}

/// Non-secret HF token & resolved local models directory returned by `ultra-teacher auth --status --json`.
#[derive(Debug, Clone, Deserialize)]
pub struct HfTokenUiStatus {
    pub configured: bool,
    pub source: String,
    pub token_path: String,
    pub models_dir: String,
}

/// Summary row deserialized from `ultra-teacher ensure-model --inventory`.
#[derive(Debug, Clone, Deserialize)]
pub struct TeacherModelRow {
    pub rank: u8,
    pub alias: String,
    pub wer_pct: f32,
    pub approx_gib: f32,
    pub license: String,
    pub arch: String,
    pub native_rust_supported: bool,
    pub status: String,
    #[serde(default)]
    pub error: Option<String>,
}

pub(super) fn locate_teacher_binary() -> Option<PathBuf> {
    // Synthetic UI tests must never launch a real teacher or access a user's HF environment.
    #[cfg(test)]
    {
        None
    }
    #[cfg(not(test))]
    {
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                let sibling = parent.join("ultra-teacher");
                if sibling.is_file() {
                    return Some(sibling);
                }
            }
        }
        let path_env = std::env::var_os("PATH")?;
        for dir in std::env::split_paths(&path_env) {
            let candidate = Path::new(&dir).join("ultra-teacher");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        None
    }
}

/// Spawn `ultra-teacher live-queue --watch` at low CPU priority (`nice -n 10` on Unix).
pub(super) fn spawn_teacher_worker(
    bin: &Path,
    profile_dir: &Path,
    cfg: &LiveLearnConfig,
) -> Result<Child, String> {
    let _ = fs::remove_file(profile_dir.join(STOP_SIGNAL_FILE));
    let mut cmd = build_low_priority_command(bin);
    cmd.arg("live-queue")
        .arg("--profile")
        .arg(profile_dir)
        .arg("--model")
        .arg(&cfg.teacher_model)
        .arg("--precision")
        .arg("int8")
        .arg("--watch")
        .arg("--idle-exit-sec")
        .arg("120")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Ok(threads) = std::env::var("ISOSYLL_TEACHER_THREADS") {
        let trimmed = threads.trim();
        if !trimmed.is_empty() {
            cmd.arg("--threads").arg(trimmed);
        }
    }
    if !cfg.auto_pull {
        cmd.arg("--no-auto-pull");
    }
    if cfg.allow_noncommercial {
        cmd.arg("--allow-noncommercial");
    }
    if let Some(mdir) = &cfg.teacher_models_dir {
        cmd.arg("--models-dir").arg(mdir);
    }
    cmd.spawn()
        .map_err(|e| format!("failed to launch ultra-teacher: {e}"))
}

fn build_low_priority_command(bin: &Path) -> Command {
    #[cfg(unix)]
    {
        for nice_path in ["/usr/bin/nice", "/bin/nice"] {
            if Path::new(nice_path).is_file() {
                let mut cmd = Command::new(nice_path);
                cmd.arg("-n").arg("10").arg(bin);
                return cmd;
            }
        }
    }
    Command::new(bin)
}

/// Request a graceful exit via `live_worker.stop` so `LiveWorkerLock::drop()` cleans up
/// `live_worker.lock` cleanly on both macOS and Linux, falling back to terminate/kill if needed.
pub(super) fn stop_teacher_worker(profile_dir: Option<&Path>, mut child: Child) {
    if let Some(dir) = profile_dir {
        let _ = fs::write(dir.join(STOP_SIGNAL_FILE), b"stop\n");
    }
    let deadline = Instant::now() + Duration::from_millis(450);
    while Instant::now() < deadline {
        if matches!(child.try_wait(), Ok(Some(_))) {
            if let Some(dir) = profile_dir {
                let _ = fs::remove_file(dir.join(STOP_SIGNAL_FILE));
            }
            return;
        }
        thread::sleep(Duration::from_millis(25));
    }
    let _ = child.kill();
    let _ = child.wait();
    if let Some(dir) = profile_dir {
        let _ = fs::remove_file(dir.join(STOP_SIGNAL_FILE));
    }
}

/// Query local teacher model inventory read-only via `ultra-teacher ensure-model --inventory`.
pub(super) fn query_teacher_inventory(
    models_dir: Option<&Path>,
) -> Result<Vec<TeacherModelRow>, String> {
    let bin = locate_teacher_binary()
        .ok_or_else(|| "ultra-teacher binary not found next to isosyll or in PATH".to_owned())?;
    let mut cmd = Command::new(bin);
    cmd.arg("ensure-model").arg("--inventory");
    if let Some(mdir) = models_dir {
        cmd.arg("--models-dir").arg(mdir);
    }
    let out = cmd
        .output()
        .map_err(|e| format!("failed to run ultra-teacher ensure-model --inventory: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("inventory query failed: {}", stderr.trim()));
    }
    serde_json::from_slice(&out.stdout).map_err(|e| format!("invalid inventory JSON: {e}"))
}

/// Query non-secret HF auth status & exact resolved local models directory.
pub(super) fn query_hf_auth_status(models_dir: Option<&Path>) -> Option<HfTokenUiStatus> {
    let bin = locate_teacher_binary()?;
    let mut cmd = Command::new(bin);
    cmd.arg("auth").arg("--status").arg("--json");
    if let Some(mdir) = models_dir {
        cmd.arg("--models-dir").arg(mdir);
    }
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    serde_json::from_slice(&out.stdout).ok()
}

/// Save an HF token privately (`0600`) by piping strictly via stdin to `ultra-teacher auth --stdin --json`.
pub(super) fn save_hf_token_via_cli(
    token: &str,
    models_dir: Option<&Path>,
) -> Result<HfTokenUiStatus, String> {
    let bin = locate_teacher_binary()
        .ok_or_else(|| "ultra-teacher binary not found next to isosyll or in PATH".to_owned())?;
    let mut cmd = Command::new(bin);
    cmd.arg("auth")
        .arg("--stdin")
        .arg("--json")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(mdir) = models_dir {
        cmd.arg("--models-dir").arg(mdir);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to launch ultra-teacher auth: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(token.as_bytes())
            .map_err(|e| format!("failed to send token to ultra-teacher auth: {e}"))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("ultra-teacher auth wait failed: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("HF token rejected: {}", stderr.trim()));
    }
    serde_json::from_slice(&out.stdout).map_err(|e| format!("invalid auth JSON: {e}"))
}
