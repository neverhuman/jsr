//! CLI command handlers for `ultra-teacher ensure-model` and `ultra-teacher live-queue`.
#![forbid(unsafe_code)]

use std::path::PathBuf;

use crate::download::locate_downloaded_model_in_dirs;
use crate::ensure_model::{ensure_model_ready_in_dirs, inspect_model_inventory_in_dirs};
use crate::hf_auth::{
    clear_hf_token_at, default_hf_token_path, ensure_or_prompt_hf_token, hf_auth_status,
    prompt_and_save_hf_token, read_token_from_stdin, save_hf_token,
};
use crate::live_queue::{run_live_queue_cli, LiveQueueConfig};
use crate::math::PrecisionMode;
use crate::registry::{lookup_model, resolve_models_dir, search_models_dirs, LEADERBOARD_MODELS};
use crate::TeacherError;

/// Handle `ultra-teacher list [--models-dir DIR] [--json]`.
pub fn cmd_list(args: &[String]) -> Result<(), TeacherError> {
    let override_dir = flag_path(args, "--models-dir");
    let models_dir = resolve_models_dir(override_dir.as_ref());
    let search_dirs = search_models_dirs(override_dir.as_ref());
    if has_flag(args, "--json") {
        let rows: Vec<serde_json::Value> = LEADERBOARD_MODELS
            .iter()
            .map(|m| {
                serde_json::json!({
                    "rank": m.leaderboard_rank,
                    "alias": m.alias,
                    "repo_id": m.repo_id,
                    "wer_pct": m.leaderboard_avg_wer_pct,
                    "license": m.license,
                    "commercial_ok": m.commercial_ok,
                    "arch": m.arch.as_str(),
                    "approx_gib": m.approx_gib,
                    "native_rust_now": m.arch.rust_native_supported(),
                    "downloaded_dir": locate_downloaded_model_in_dirs(m, &search_dirs).map(|p| p.display().to_string()),
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }
    println!(
        "{:<4} {:<28} {:>6} {:>7} {:<13} {:<10} {:<8} Status",
        "Rank", "Alias", "WER%", "GiB", "License", "Arch", "Rust"
    );
    for m in LEADERBOARD_MODELS {
        let rank = if m.leaderboard_rank == 0 {
            "NC*".to_owned()
        } else {
            format!("#{}", m.leaderboard_rank)
        };
        let status = match locate_downloaded_model_in_dirs(m, &search_dirs) {
            Some(p) => format!("downloaded ({})", p.display()),
            None => "not downloaded".to_owned(),
        };
        println!(
            "{:<4} {:<28} {:>5.2}% {:>6.2} {:<13} {:<10} {:<8} {}",
            rank,
            m.alias,
            m.leaderboard_avg_wer_pct,
            m.approx_gib,
            m.license,
            m.arch.as_str(),
            if m.arch.rust_native_supported() {
                "ready"
            } else {
                "phase3"
            },
            status
        );
    }
    let auth = hf_auth_status(None, &models_dir);
    println!("\nModels root: {}", models_dir.display());
    println!(
        "HF token   : {}",
        if auth.configured {
            auth.source
        } else {
            "not set (run `ultra-teacher auth` or press [D] -> [h] in isosyll)".to_owned()
        }
    );
    Ok(())
}

/// Handle `ultra-teacher auth [--status] [--json] [--clear] [--stdin] [--token-file PATH] [--models-dir DIR]`.
pub fn cmd_auth(args: &[String]) -> Result<(), TeacherError> {
    let models_dir = resolve_models_dir(flag_path(args, "--models-dir").as_ref());
    let token_file = flag_path(args, "--hf-token-file").or_else(|| flag_path(args, "--token-file"));
    let as_json = has_flag(args, "--json");

    if has_flag(args, "--clear") {
        let removed = clear_hf_token_at(&default_hf_token_path())?;
        if as_json {
            println!("{}", serde_json::json!({ "cleared": removed }));
        } else if removed {
            println!("Removed saved Hugging Face token.");
        } else {
            println!("No saved Hugging Face token found.");
        }
        return Ok(());
    }
    if has_flag(args, "--stdin") {
        let tok = read_token_from_stdin()?;
        let dst = save_hf_token(&tok)?;
        if as_json {
            let st = hf_auth_status(None, &models_dir);
            println!("{}", serde_json::to_string_pretty(&st)?);
        } else {
            println!(
                "Saved Hugging Face token securely (0600) to {}",
                dst.display()
            );
        }
        return Ok(());
    }
    if let Some(src) = token_file.as_ref().filter(|_| !has_flag(args, "--status")) {
        let raw = std::fs::read_to_string(src)?;
        let dst = save_hf_token(&raw)?;
        println!(
            "Saved Hugging Face token securely (0600) to {}",
            dst.display()
        );
        return Ok(());
    }
    if has_flag(args, "--status") {
        let st = hf_auth_status(token_file.as_deref(), &models_dir);
        if as_json {
            println!("{}", serde_json::to_string_pretty(&st)?);
        } else {
            println!(
                "HF token    : {}",
                if st.configured { &st.source } else { "not set" }
            );
            println!("Token path  : {}", st.token_path);
            println!("Models root : {}", st.models_dir);
        }
        return Ok(());
    }
    let _ = prompt_and_save_hf_token()?;
    Ok(())
}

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
        let dirs = search_models_dirs(flag_path(args, "--models-dir").as_ref());
        let rows = inspect_model_inventory_in_dirs(&dirs);
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }
    let alias = args
        .first()
        .filter(|s| !s.starts_with('-'))
        .map(String::as_str)
        .unwrap_or("thewhisper-large-v3-turbo");
    let spec = lookup_model(alias)?;
    let search_dirs = search_models_dirs(flag_path(args, "--models-dir").as_ref());
    let auto_pull = !has_flag(args, "--no-auto-pull");
    let allow_nc = has_flag(args, "--allow-noncommercial");
    let token_file = flag_path(args, "--hf-token-file");
    let allow_prompt = auto_pull && !has_flag(args, "--no-prompt") && !has_flag(args, "--json");
    let token = ensure_or_prompt_hf_token(token_file.as_deref(), allow_prompt)?;
    let (dir, meta) = ensure_model_ready_in_dirs(
        spec,
        &search_dirs,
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
