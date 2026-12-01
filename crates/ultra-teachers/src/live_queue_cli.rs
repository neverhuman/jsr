//! CLI command handlers for `ultra-teacher ensure-model` and `ultra-teacher live-queue`.
#![forbid(unsafe_code)]

use std::path::PathBuf;

use crate::download::resolve_hf_token;
use crate::ensure_model::{ensure_model_ready, inspect_model_inventory};
use crate::live_queue::{run_live_queue_cli, LiveQueueConfig};
use crate::math::PrecisionMode;
use crate::registry::{lookup_model, resolve_models_dir};
use crate::TeacherError;

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn flag_str(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn flag_path(args: &[String], flag: &str) -> Option<PathBuf> {
    flag_str(args, flag).map(PathBuf::from)
}

/// Handle `ultra-teacher ensure-model <alias> [--models-dir DIR] [--no-auto-pull] [--allow-noncommercial] [--json]`.
pub fn cmd_ensure_model(args: &[String]) -> Result<(), TeacherError> {
    if has_flag(args, "--inventory") {
        let root = resolve_models_dir(flag_path(args, "--models-dir").as_ref());
        let rows = inspect_model_inventory(&root);
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }
    let alias = args
        .first()
        .filter(|s| !s.starts_with('-'))
        .map(String::as_str)
        .unwrap_or("thewhisper-large-v3-turbo");
    let spec = lookup_model(alias)?;
    let models_dir = resolve_models_dir(flag_path(args, "--models-dir").as_ref());
    let auto_pull = !has_flag(args, "--no-auto-pull");
    let allow_nc = has_flag(args, "--allow-noncommercial");
    let token_file = flag_path(args, "--hf-token-file");
    let token = resolve_hf_token(token_file.as_deref());
    let (dir, meta) = ensure_model_ready(
        spec,
        &models_dir,
        auto_pull,
        allow_nc,
        token.as_deref(),
        |msg| eprintln!("[ultra-teacher] {msg}"),
    )?;
    if has_flag(args, "--json") {
        println!(
            "{}",
            serde_json::json!({
                "ready": true,
                "alias": meta.alias,
                "revision": meta.revision,
                "directory": dir,
            })
        );
    } else {
        println!(
            "Ready: {} ({}) -> {}",
            meta.alias,
            &meta.revision[..meta.revision.len().min(12)],
            dir.display()
        );
    }
    Ok(())
}

/// Handle `ultra-teacher live-queue --profile <DIR> [--model <ALIAS>] [--precision int8|exact] [--threads N] [--auto-pull] [--watch] [--poll-ms 1000] [--idle-exit-sec 120]`.
pub fn cmd_live_queue(args: &[String]) -> Result<(), TeacherError> {
    let profile = flag_path(args, "--profile")
        .ok_or_else(|| TeacherError::Config("missing required --profile <profile_dir>".into()))?;
    let models_csv = match flag_str(args, "--model") {
        Some(v) => v,
        None => match flag_str(args, "--models") {
            Some(v) => v,
            None => "thewhisper-large-v3-turbo".to_owned(),
        },
    };
    let precision = match flag_str(args, "--precision")
        .as_deref()
        .unwrap_or("int8")
        .to_ascii_lowercase()
        .as_str()
    {
        "exact" | "f32" => PrecisionMode::Exact,
        "int8" | "i8" => PrecisionMode::Int8,
        other => {
            return Err(TeacherError::Config(format!(
                "unknown precision '{other}' (expected int8 or exact)"
            )))
        }
    };
    let threads = match flag_str(args, "--threads") {
        Some(v) => v
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=64).contains(n))
            .ok_or_else(|| TeacherError::Config("--threads must be 1..64".into()))?,
        None => std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(1, 4))
            .unwrap_or(2),
    };
    let poll_ms = match flag_str(args, "--poll-ms") {
        Some(v) => v
            .parse::<u64>()
            .ok()
            .filter(|n| (100..=60_000).contains(n))
            .ok_or_else(|| TeacherError::Config("--poll-ms must be 100..60000".into()))?,
        None => 1000,
    };
    let idle_exit_sec = match flag_str(args, "--idle-exit-sec") {
        Some(v) => v
            .parse::<u64>()
            .map_err(|_| TeacherError::Config("--idle-exit-sec must be integer seconds".into()))?,
        None => 120,
    };
    let cfg = LiveQueueConfig {
        models_csv,
        models_dir: flag_path(args, "--models-dir"),
        precision,
        threads,
        auto_pull: !has_flag(args, "--no-auto-pull"),
        allow_noncommercial: has_flag(args, "--allow-noncommercial"),
        token_file: flag_path(args, "--hf-token-file"),
        watch: has_flag(args, "--watch"),
        poll_ms,
        idle_exit_sec,
    };
    let summary = run_live_queue_cli(&profile, &cfg)?;
    println!(
        "Live queue complete: captured={} newly_scored={} remaining={} errors={}",
        summary.captured_clips, summary.newly_scored, summary.remaining, summary.errors
    );
    Ok(())
}
