//! Library backing the `ultra` CLI (spec v1.0-B §35, P08, P09).
//!
//! Deterministic exit codes:
//! - `0`: success
//! - `1`: internal / runtime failure
//! - `2`: invalid configuration or CLI usage
//! - `3`: unavailable backend or missing model/hardware artifact
//! - `4`: failed quality or noninferiority gate
//! - `5`: resource limit / backpressure failure

pub mod bench_cmd;
pub mod bench_paced_cmd;
pub mod bundle_cmd;
pub mod display_text;
pub mod inventory;
pub mod runner;
pub mod stream_commit;
pub mod stream_run;
pub mod suite_abab;
pub mod suite_cmd;
pub mod suite_engine;
pub mod suite_ladder;
mod suite_ladder_point;
pub mod suite_latency;
pub mod suite_looks;
pub mod suite_manifest;
mod suite_mfa;
pub mod suite_panel;
pub mod suite_pins;
mod suite_r1_z;
mod suite_runners;
pub mod suite_slices;
pub mod suite_stats;

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::process::Command;

use ultra_core::repair::RepairHint;
use ultra_eval::score::ScoreRecord;
use ultra_model::ModelError;
use ultra_stream::StreamError;

pub use bench_cmd::{compare_score_files, CompareVerdictReport};
pub use inventory::collect_hardware_inventory;
pub use runner::{instantiate_backend, resolve_offline_config};
pub use stream_run::{transcribe_audio_file, transcribe_audio_file_with_wake, WakeCadence};

pub const EXIT_OK: i32 = 0;
pub const EXIT_INTERNAL: i32 = 1;
pub const EXIT_CONFIG: i32 = 2;
pub const EXIT_UNAVAILABLE: i32 = 3;
pub const EXIT_GATE_FAILED: i32 = 4;
pub const EXIT_RESOURCE: i32 = 5;

#[derive(Debug, thiserror::Error)]
pub enum CliError {
    #[error("invalid usage or config: {0}")]
    Config(String),
    #[error("unavailable backend or artifact: {0}")]
    Unavailable(String),
    #[error("quality gate failed: {0}")]
    GateFailed(String),
    #[error("resource limit exceeded: {0}")]
    Resource(String),
    #[error("internal failure: {0}")]
    Internal(String),
}

impl CliError {
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::Config(_) => EXIT_CONFIG,
            Self::Unavailable(_) => EXIT_UNAVAILABLE,
            Self::GateFailed(_) => EXIT_GATE_FAILED,
            Self::Resource(_) => EXIT_RESOURCE,
            Self::Internal(_) => EXIT_INTERNAL,
        }
    }

    pub fn repair(&self) -> RepairHint {
        match self {
            Self::Config(_) => RepairHint {
                purpose: "validate CLI flags, candidate YAML manifests, and bundle schemas",
                reason: "invalid CLI argument, unpinned candidate placeholder, or hash mismatch",
                common_fixes: &[
                    "run ultra --help or ultra candidate validate --config PATH --verify-files",
                ],
                docs_url: "docs/errors.md#cli-config",
                repair_hint: "cargo test -p ultra-cli",
            },
            Self::Unavailable(_) => RepairHint {
                purpose: "fail closed with exit code 3 when model, cache, or ISA is missing",
                reason: "requested bundle/split artifact is absent or requires unsupported ISA",
                common_fixes: &[
                    "run ultra doctor --candidate zipformer-int8 --hardware docs/ultra/HARDWARE.json",
                ],
                docs_url: "docs/errors.md#cli-unavailable",
                repair_hint: "cargo test -p ultra-model",
            },
            Self::GateFailed(_) => RepairHint {
                purpose: "enforce noninferiority margin and CPU-only process verification",
                reason: "paired bootstrap upper bound exceeded margin or GPU library was mapped",
                common_fixes: &[
                    "inspect compare verdict JSON and /proc/self/maps CPU-only check",
                ],
                docs_url: "docs/errors.md#cli-gate",
                repair_hint: "cargo test -p ultra-cli",
            },
            Self::Resource(_) => RepairHint {
                purpose: "serialize timing benchmarks via advisory flock leases",
                reason: "flock acquisition or worker resource cap failed",
                common_fixes: &[
                    "coordinate quiet host window in AGENT_CHAT.md before acquiring BENCH_LEASE.host",
                ],
                docs_url: "docs/testing.md",
                repair_hint: "cargo test -p ultra-cli",
            },
            Self::Internal(_) => RepairHint {
                purpose: "report unexpected I/O, serialisation, or receipt validation errors",
                reason: "filesystem write or receipt evidence check failed",
                common_fixes: &[
                    "check free disk space on /mnt/xbabe3-external and receipt fields",
                ],
                docs_url: "docs/errors.md#receipt",
                repair_hint: "just fast",
            },
        }
    }
}

impl From<std::io::Error> for CliError {
    fn from(e: std::io::Error) -> Self {
        Self::Internal(e.to_string())
    }
}

impl From<ModelError> for CliError {
    fn from(e: ModelError) -> Self {
        match e {
            ModelError::MissingArtifact(_) | ModelError::UnsupportedIsa { .. } => {
                Self::Unavailable(e.to_string())
            }
            _ => Self::Config(e.to_string()),
        }
    }
}

impl From<StreamError> for CliError {
    fn from(e: StreamError) -> Self {
        match e {
            StreamError::BackendUnavailable(_) => Self::Unavailable(e.to_string()),
            StreamError::ResourceLimit(_) => Self::Resource(e.to_string()),
            StreamError::Protocol(_) => Self::Config(e.to_string()),
            StreamError::Engine(
                ultra_engine::EngineError::Unsupported(_) | ultra_engine::EngineError::Io(_),
            ) => Self::Unavailable(e.to_string()),
            StreamError::Engine(
                ultra_engine::EngineError::Format(_)
                | ultra_engine::EngineError::Integrity(_)
                | ultra_engine::EngineError::Shape(_),
            ) => Self::Config(e.to_string()),
            _ => Self::Internal(e.to_string()),
        }
    }
}

/// Exclusive `flock` lease guard for serialized H0 benchmark timing.
pub struct BenchLease {
    _file: File,
}

impl BenchLease {
    pub fn acquire(path: &Path) -> Result<Self, CliError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(path)?;
        // SAFETY: Valid file descriptor owned by `file`; LOCK_EX acquires exclusive advisory lock.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        if rc != 0 {
            return Err(CliError::Resource(format!(
                "flock({}) failed",
                path.display()
            )));
        }
        Ok(Self { _file: file })
    }
}

fn resolve_short_commit(git_stdout: Option<&str>, build_commit: Option<&str>) -> String {
    if let Some(s) = git_stdout.map(str::trim).filter(|s| !s.is_empty()) {
        return s.to_owned();
    }
    if let Some(b) = build_commit
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "unknown")
    {
        return b.chars().take(12).collect();
    }
    String::from("unknown")
}

pub fn git_short_commit() -> String {
    let git_out = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned());
    resolve_short_commit(git_out.as_deref(), option_env!("ULTRA_BUILD_GIT_COMMIT"))
}

pub fn jsr_data_root() -> String {
    match std::env::var("JSR_DATA") {
        Ok(v) if !v.trim().is_empty() => v,
        _ => String::from("/mnt/xbabe3-external/jsr"),
    }
}

pub fn write_score_records_jsonl(path: &Path, rows: &[ScoreRecord]) -> Result<(), CliError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = File::create(path)?;
    for r in rows {
        let line = serde_json::to_string(r).map_err(|e| CliError::Internal(e.to_string()))?;
        writeln!(f, "{line}")?;
    }
    Ok(())
}

pub fn usage_text() -> &'static str {
    "usage: ultra <command> [options]\n\
     commands:\n\
       inventory [--id H0] [--out PATH]\n\
       candidate validate --config PATH [--verify-files]\n\
       bundle verify --bundle DIR [--hardware PATH]\n\
       bundle pack [--source-dir DIR] --out DIR [--precision int8|fp32]\n\
       doctor --candidate ID [--hardware PATH]\n\
       transcribe --candidate ID --audio PATH [--threads N] [--events JSONL] [--receipt JSON]\n\
       stream --candidate ID --input PATH [--profile live|efficient|accurate] [--policy dictate|commit]\n\
              [--packet-ms N] [--pace F] [--wake-per-chunk|--wake-per-packet] [--threads N]\n\
              [--commit-pass] [--commit-hangover-ms 200|300|500|800] [--commit-preroll-ms 300] [--commit-deadline-ms 800] [--commit-chunk 16] [--commit-tail-pad-ms 320]\n\
              [--commit-lm PATH] [--commit-beam 16] [--commit-lm-scale 0.80] [--commit-lodr-scale 0.60]\n\
              [--commit-max-audio-s 40.0] [--commit-rms-norm] [--session-lexical-bias] [--events JSONL] [--receipt JSON]\n\
       bench --candidate ID [--split SPLIT | --npz PATH] [--limit N] [--offset N] [--duration-s S]\n\
             [--streams N] [--decode single|batch] [--grid-ms G] [--precision int8|fp32] [--paced]\n\
             [--threads N] [--lease PATH] [--out JSONL] [--scores-out JSONL] [--receipt-out JSON]\n\
       bench-paced --candidate PATH --out-dir DIR [--split SPLIT | --npz PATH] [--panel PATH]\n\
                   [--limit N] [--offset N] [--streams N] [--packet-ms 20] [--grid-ms 20]\n\
                   [--coalesce-ms MS] [--max-chunks K] [--chunk C] [--beam B] [--lm PATH]\n\
                   [--precision int8|fp32] [--threads N]\n\
       bench-suite --out-dir DIR [--candidates CSV] [--split SPLIT] [--limit N] [--batch-streams N]\n\
                   [--density-workers W] [--density-streams N] [--density-seconds S] [--latency-limit N]\n\
                   [--sustained-seconds S] [--silence-probe] [--observer-cpus LIST] [--precision int8|fp32]\n\
                   [--threads N] [--lease PATH]\n\
       score --predictions JSONL [--md-out PATH] [--out PATH]\n\
       compare --baseline JSONL --candidate JSONL [--alpha A] [--margin-wer-pp M] [--out PATH]"
}

pub fn run_cli_args(args: &[String]) -> Result<(), CliError> {
    let Some((sub, rest)) = args.split_first() else {
        return Err(CliError::Config(usage_text().into()));
    };
    match sub.as_str() {
        "-h" | "--help" | "help" => {
            eprintln!("{}", usage_text());
            Ok(())
        }
        "inventory" => inventory::cmd_inventory(rest),
        "candidate" => inventory::cmd_candidate(rest),
        "bundle" => bundle_cmd::cmd_bundle(rest),
        "doctor" => inventory::cmd_doctor(rest),
        "transcribe" => runner::cmd_transcribe(rest, false),
        "stream" => runner::cmd_transcribe(rest, true),
        "sp-a" | "bench" => bench_cmd::cmd_bench(rest),
        "bench-paced" => bench_paced_cmd::cmd_bench_paced(rest),
        "bench-suite" => suite_cmd::cmd_bench_suite(rest),
        "score" => bench_cmd::cmd_score(rest),
        "compare" => bench_cmd::cmd_compare(rest),
        other => Err(CliError::Config(format!(
            "unknown subcommand `{other}`\n{}",
            usage_text()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ultra_frontend::write_wav_pcm16;
    use ultra_stream::{OperatingProfile, OutputPolicy};

    #[test]
    fn cli_inventory_transcribe_and_compare_work_end_to_end() {
        let inv = collect_hardware_inventory("H0").expect("inventory");
        inv.validate().expect("valid hardware schema");
        assert!(!inv.machines[0].isa.is_empty());

        let tmp = tempfile::tempdir().expect("tempdir");
        let wav = tmp.path().join("silent.wav");
        write_wav_pcm16(&wav, 16_000, &[0i16; 16_000]).expect("wav");

        let (txt, evs, rec) = transcribe_audio_file(
            "fake",
            &wav,
            OperatingProfile::Live,
            OutputPolicy::EditableDictation,
            20,
            0.0,
            1,
        )
        .expect("transcribe fake");
        assert!(txt.is_empty());
        assert!(!evs.is_empty());
        rec.validate_as_evidence().expect("valid receipt");

        let base_j = tmp.path().join("a.jsonl");
        let cand_j = tmp.path().join("b.jsonl");
        let rows: Vec<ScoreRecord> = (0..12)
            .map(|k| ScoreRecord {
                id: format!("u{k}"),
                speaker: format!("spk{}", k % 4),
                dataset: "dev-clean".into(),
                reference: "the quick brown fox jumps".into(),
                hyp: "the quick brown fox jumps".into(),
                duration_s: Some(2.0),
                cluster_id: None,
                session_id: None,
                rate_bucket: None,
            })
            .collect();
        write_score_records_jsonl(&base_j, &rows).expect("write a");
        write_score_records_jsonl(&cand_j, &rows).expect("write b");
        let v = compare_score_files(&base_j, &cand_j, 0.05, Some(5_000), 0.10).expect("compare");
        assert_eq!(v.verdict, "PASS");
    }

    #[test]
    fn resolve_short_commit_falls_back_to_build_commit_outside_git_repo() {
        assert_eq!(
            resolve_short_commit(Some("abc1234\n"), Some("deadbeefcafebabe0000")),
            "abc1234"
        );
        assert_eq!(
            resolve_short_commit(None, Some("deadbeefcafebabe0000")),
            "deadbeefcafe"
        );
        assert_eq!(
            resolve_short_commit(Some("   "), Some("unknown")),
            "unknown"
        );
        assert_eq!(resolve_short_commit(None, None), "unknown");
    }

    #[test]
    fn cli_stream_wake_per_chunk_reduces_wakeups_with_identical_commit_hash() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let wav = tmp.path().join("short.wav");
        write_wav_pcm16(&wav, 16_000, &[0i16; 16_000 + 137]).expect("wav");

        let (t_pkt, _, r_pkt, w_pkt) = transcribe_audio_file_with_wake(
            "fake",
            &wav,
            OperatingProfile::Live,
            OutputPolicy::EditableDictation,
            20,
            0.0,
            1,
            WakeCadence::PerPacket,
        )
        .expect("per-packet");
        let (t_chk, _, r_chk, w_chk) = transcribe_audio_file_with_wake(
            "fake",
            &wav,
            OperatingProfile::Live,
            OutputPolicy::EditableDictation,
            20,
            0.0,
            1,
            WakeCadence::PerChunk,
        )
        .expect("per-chunk");

        assert_eq!(t_chk, t_pkt);
        assert_eq!(r_chk.hashes.commit, r_pkt.hashes.commit);
        assert_eq!(r_chk.hashes.final_, r_pkt.hashes.final_);
        assert_eq!(w_pkt, 51); // 16_137 / 320 ceil
        assert_eq!(w_chk, 11); // 16_137 / 1_600 ceil (FakeBackend chunk_samples = 1_600)
        assert!(w_chk < w_pkt);
    }
}
