//! `ultra-teacher` CLI: download open-weight Hugging Face ASR leaderboard models to the
//! data drive (never inside git), repack SafeTensors, run pure-Rust SafeTensors inference,
//! drain the simple single-input/single-output sanity-check queue (`--watch` or one-shot),
//! spot-check flagged audio clips, and benchmark single-speaker personal WER vs teachers.
#![forbid(unsafe_code)]

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use ultra_frontend::read_audio_16k_mono;
use ultra_teachers::benchmark::{format_markdown_report, run_personal_benchmark, BenchmarkSplit};
use ultra_teachers::download::{download_model, locate_downloaded_model_in_dirs};
use ultra_teachers::hf_auth::ensure_or_prompt_hf_token;
use ultra_teachers::infer::{load_teacher_engine, TeacherEngine};
use ultra_teachers::math::PrecisionMode;
use ultra_teachers::model_identity::verify_downloaded_model;
use ultra_teachers::profile_input::validate_native_profile;
use ultra_teachers::registry::{
    lookup_model, resolve_models_dir, search_models_dirs, TeacherModelSpec,
};
use ultra_teachers::safetensors_io::{repack_safetensors, StDtype};
use ultra_teachers::sanity::{run_queue_once, run_queue_watch, spot_check_cli};
use ultra_teachers::TeacherError;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            let r = err.repair();
            eprintln!("hint: {} ({})", r.repair_hint, r.reason);
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), TeacherError> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return Ok(());
    }
    match args[0].as_str() {
        "auth" => ultra_teachers::live_queue_cli::cmd_auth(&args[1..]),
        "list" => ultra_teachers::live_queue_cli::cmd_list(&args[1..]),
        "download" => cmd_download(&args[1..]),
        "ensure-model" => ultra_teachers::live_queue_cli::cmd_ensure_model(&args[1..]),
        "verify-model" => cmd_verify_model(&args[1..]),
        "convert" => cmd_convert(&args[1..]),
        "transcribe" => cmd_transcribe(&args[1..]),
        "transcribe-batch" => cmd_transcribe_batch(&args[1..]),
        "queue" => cmd_queue(&args[1..], false),
        "live-queue" => ultra_teachers::live_queue_cli::cmd_live_queue(&args[1..]),
        "check" => cmd_queue(&args[1..], true),
        "spot-check" => cmd_spot_check(&args[1..]),
        "benchmark" => cmd_benchmark(&args[1..]),
        other => Err(TeacherError::Config(format!(
            "unknown subcommand '{other}' (run `ultra-teacher --help`)"
        ))),
    }
}

fn cmd_download(args: &[String]) -> Result<(), TeacherError> {
    let alias = args
        .first()
        .filter(|s| !s.starts_with('-'))
        .ok_or_else(|| TeacherError::Config("usage: ultra-teacher download <alias>".into()))?;
    let spec = resolve_spec(alias)?;
    let models_dir = resolve_models_dir(flag_path(args, "--models-dir").as_ref());
    let allow_nc = has_flag(args, "--allow-noncommercial");
    let token_file = flag_path(args, "--hf-token-file");
    let token = ensure_or_prompt_hf_token(token_file.as_deref(), !has_flag(args, "--no-prompt"))?;
    let dest = download_model(spec, &models_dir, allow_nc, token.as_deref())?;
    println!(
        "Downloaded & verified {} -> {}",
        spec.repo_id,
        dest.display()
    );
    Ok(())
}

fn cmd_verify_model(args: &[String]) -> Result<(), TeacherError> {
    let alias = args
        .first()
        .filter(|s| !s.starts_with('-'))
        .ok_or_else(|| {
            TeacherError::Config(
                "usage: ultra-teacher verify-model <alias> [--models-dir DIR]".into(),
            )
        })?;
    validate_flags(&args[1..], &["--models-dir"], &[])?;
    let spec = resolve_spec(alias)?;
    let search_dirs = search_models_dirs(flag_path(args, "--models-dir").as_ref());
    let dir = locate_downloaded_model_in_dirs(spec, &search_dirs)
        .ok_or_else(|| TeacherError::Config("model not downloaded".into()))?;
    let meta = verify_downloaded_model(spec, &dir)?;
    println!(
        "{}",
        serde_json::json!({"verified":true,"alias":meta.alias,"revision":meta.revision,"files":meta.files.len(),"directory":dir})
    );
    Ok(())
}

fn cmd_convert(args: &[String]) -> Result<(), TeacherError> {
    let src = args
        .first()
        .filter(|s| !s.starts_with('-'))
        .map(PathBuf::from)
        .ok_or_else(|| {
            TeacherError::Config(
                "usage: ultra-teacher convert <src_dir> --out <dst_file.safetensors> [--dtype bf16|f32]"
                    .into(),
            )
        })?;
    let out = flag_path(args, "--out").ok_or_else(|| {
        TeacherError::Config("missing required --out <dst_file.safetensors>".into())
    })?;
    let dtype = match flag_str(args, "--dtype").as_deref().unwrap_or("bf16") {
        "f32" | "F32" => StDtype::F32,
        "bf16" | "BF16" => StDtype::BF16,
        other => {
            return Err(TeacherError::Config(format!(
                "unsupported target dtype '{other}' (expected f32 or bf16)"
            )))
        }
    };
    let count = repack_safetensors(&src, &out, dtype)?;
    println!("Repacked {count} tensors ({dtype:?}) -> {}", out.display());
    Ok(())
}

fn cmd_transcribe(args: &[String]) -> Result<(), TeacherError> {
    let wav = args
        .first()
        .filter(|s| !s.starts_with('-'))
        .map(PathBuf::from)
        .ok_or_else(|| {
            TeacherError::Config(
                "usage: ultra-teacher transcribe <wav_path> --model <alias>".into(),
            )
        })?;
    let alias = flag_str(args, "--model").unwrap_or_else(|| "thewhisper-large-v3-turbo".into());
    let search_dirs = search_models_dirs(flag_path(args, "--models-dir").as_ref());
    let precision = parse_precision(flag_str(args, "--precision").as_deref())?;
    let threads = parse_threads(args)?;

    let mut engine = load_engine_by_alias(&alias, &search_dirs, precision, threads)?;
    let pcm = read_audio_16k_mono(&wav)
        .map_err(|e| TeacherError::Format(format!("read WAV {}: {e}", wav.display())))?;
    let out = engine.transcribe_pcm16k(&pcm)?;
    println!(
        "model           : {} ({})",
        engine.model_id(),
        engine.precision().as_str()
    );
    println!("text            : {}", out.text);
    println!("mean_token_prob : {:.4}", out.mean_token_prob);
    println!("min_token_prob  : {:.4}", out.min_token_prob);
    println!("avg_logprob     : {:.4}", out.avg_logprob);
    if let Some(nsp) = out.no_speech_prob {
        println!("no_speech_prob  : {:.4}", nsp);
    }
    println!("compression     : {:.2}", out.compression_ratio);
    println!("infer_ms        : {} ms", out.infer_ms);
    if !out.word_scores.is_empty() {
        let words: Vec<String> = out
            .word_scores
            .iter()
            .map(|w| format!("{}({:.0}%)", w.word, w.prob * 100.0))
            .collect();
        println!("words           : {}", words.join(" "));
    }
    Ok(())
}

/// Persistent-engine batch transcription: loads the model once and reads `uid<TAB>wav_path`
/// lines from stdin, emitting one JSONL line per utterance to stdout (`zero` per-clip reloads).
fn cmd_transcribe_batch(args: &[String]) -> Result<(), TeacherError> {
    use std::io::{BufRead, Write};

    validate_flags(
        args,
        &["--model", "--models-dir", "--precision", "--threads"],
        &[],
    )?;
    let alias = flag_str(args, "--model").unwrap_or_else(|| "thewhisper-large-v3-turbo".into());
    let search_dirs = search_models_dirs(flag_path(args, "--models-dir").as_ref());
    let precision = parse_precision(flag_str(args, "--precision").as_deref())?;
    let threads = parse_threads(args)?;

    let mut engine = load_engine_by_alias(&alias, &search_dirs, precision, threads)?;
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (uid, wav_str) = trimmed.split_once('\t').ok_or_else(|| {
            TeacherError::Format(
                "transcribe-batch expects `uid<TAB>wav_path` lines on stdin".into(),
            )
        })?;
        let wav = PathBuf::from(wav_str);
        let pcm = read_audio_16k_mono(&wav)
            .map_err(|e| TeacherError::Format(format!("read WAV {}: {e}", wav.display())))?;
        let out = engine.transcribe_pcm16k(&pcm)?;
        let rec = serde_json::json!({
            "id": uid,
            "model": engine.model_id(),
            "hyp": out.text,
            "mean_token_prob": out.mean_token_prob,
            "infer_ms": out.infer_ms,
        });
        writeln!(stdout, "{rec}")?;
        stdout.flush()?;
    }
    Ok(())
}

fn cmd_queue(args: &[String], force_once: bool) -> Result<(), TeacherError> {
    validate_flags(
        args,
        &[
            "--profile",
            "--model",
            "--models",
            "--models-dir",
            "--precision",
            "--threads",
            "--poll-ms",
        ],
        &["--watch"],
    )?;
    let profile = flag_path(args, "--profile")
        .ok_or_else(|| TeacherError::Config("missing required --profile <profile_dir>".into()))?;
    let models_csv = flag_str(args, "--model")
        .or_else(|| flag_str(args, "--models"))
        .unwrap_or_else(|| "thewhisper-large-v3-turbo".into());
    let search_dirs = search_models_dirs(flag_path(args, "--models-dir").as_ref());
    let precision = parse_precision(flag_str(args, "--precision").as_deref())?;
    let threads = parse_threads(args)?;
    let watch = !force_once && has_flag(args, "--watch");
    let poll_ms = match flag_str(args, "--poll-ms") {
        Some(value) => value
            .parse::<u64>()
            .ok()
            .filter(|n| (200..=60_000).contains(n))
            .ok_or_else(|| TeacherError::Config("--poll-ms must be 200..60000".into()))?,
        None => 1500,
    };
    validate_native_profile(&profile)?;

    let mut engines = load_engines_csv(&models_csv, &search_dirs, precision, threads)?;
    let summary = if watch {
        eprintln!(
            "[ultra-teacher] watching {} with {} teacher(s) (poll {} ms, Ctrl-C to stop)",
            profile.display(),
            engines.len(),
            poll_ms
        );
        run_queue_watch(&profile, &mut engines, poll_ms, None)?
    } else {
        run_queue_once(&profile, &mut engines)?
    };
    println!(
        "Queue pass complete: active={} newly_scored={} skipped_cached={} remaining={}",
        summary.active_clips, summary.newly_scored, summary.skipped_cached, summary.remaining
    );
    Ok(())
}

fn cmd_spot_check(args: &[String]) -> Result<(), TeacherError> {
    let profile = flag_path(args, "--profile")
        .ok_or_else(|| TeacherError::Config("missing required --profile <profile_dir>".into()))?;
    let verdict = flag_str(args, "--verdict").unwrap_or_else(|| "listen".into());
    spot_check_cli(&profile, &verdict)
}

fn cmd_benchmark(args: &[String]) -> Result<(), TeacherError> {
    validate_flags(
        args,
        &[
            "--profile",
            "--model",
            "--models",
            "--models-dir",
            "--precision",
            "--threads",
            "--split",
            "--isosyll-model",
        ],
        &["--allow-sealed-evaluation"],
    )?;
    let profile = flag_path(args, "--profile")
        .ok_or_else(|| TeacherError::Config("missing required --profile <profile_dir>".into()))?;
    let models_csv = flag_str(args, "--models")
        .or_else(|| flag_str(args, "--model"))
        .unwrap_or_else(|| "thewhisper-large-v3-turbo".into());
    let split = BenchmarkSplit::parse(flag_str(args, "--split").as_deref().unwrap_or("dev"))?;
    if matches!(
        split,
        BenchmarkSplit::Seal | BenchmarkSplit::HeldOut | BenchmarkSplit::All
    ) && !has_flag(args, "--allow-sealed-evaluation")
    {
        return Err(TeacherError::Config("seal/held-out/all requires explicit --allow-sealed-evaluation; use --split dev during development".into()));
    }
    validate_native_profile(&profile)?;
    let isosyll_dir = flag_path(args, "--isosyll-model");
    let search_dirs = search_models_dirs(flag_path(args, "--models-dir").as_ref());
    let precision = parse_precision(flag_str(args, "--precision").as_deref())?;
    let threads = parse_threads(args)?;

    let mut engines = load_engines_csv(&models_csv, &search_dirs, precision, threads)?;
    let (report, md_path, json_path) =
        run_personal_benchmark(&profile, split, isosyll_dir.as_deref(), &mut engines)?;
    println!("{}", format_markdown_report(&report));
    println!("Saved Markdown: {}", md_path.display());
    println!("Saved JSON    : {}", json_path.display());
    Ok(())
}

fn load_engines_csv(
    csv: &str,
    search_dirs: &[PathBuf],
    precision: PrecisionMode,
    threads: usize,
) -> Result<Vec<Box<dyn TeacherEngine>>, TeacherError> {
    let mut out = Vec::new();
    for part in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        out.push(load_engine_by_alias(part, search_dirs, precision, threads)?);
    }
    if out.is_empty() {
        return Err(TeacherError::Config("no teacher model specified".into()));
    }
    Ok(out)
}

fn load_engine_by_alias(
    alias: &str,
    search_dirs: &[PathBuf],
    precision: PrecisionMode,
    threads: usize,
) -> Result<Box<dyn TeacherEngine>, TeacherError> {
    let spec = resolve_spec(alias)?;
    let model_dir = locate_downloaded_model_in_dirs(spec, search_dirs).ok_or_else(|| {
        let primary = search_dirs
            .first()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        TeacherError::Config(format!(
            "model '{}' not downloaded under {} — run `ultra-teacher download {}` first",
            spec.alias, primary, spec.alias
        ))
    })?;
    let meta = verify_downloaded_model(spec, &model_dir)?;
    load_teacher_engine(spec, &model_dir, &meta.revision, precision, threads)
}

fn resolve_spec(alias: &str) -> Result<&'static TeacherModelSpec, TeacherError> {
    lookup_model(alias)
}

fn parse_precision(s: Option<&str>) -> Result<PrecisionMode, TeacherError> {
    match s.unwrap_or("exact").to_ascii_lowercase().as_str() {
        "exact" | "f32" => Ok(PrecisionMode::Exact),
        "int8" | "i8" => Ok(PrecisionMode::Int8),
        other => Err(TeacherError::Config(format!(
            "unknown precision '{other}' (expected exact or int8)"
        ))),
    }
}

fn parse_threads(args: &[String]) -> Result<usize, TeacherError> {
    match flag_str(args, "--threads") {
        Some(value) => value
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=128).contains(n))
            .ok_or_else(|| TeacherError::Config("--threads must be 1..128".into())),
        None => Ok(std::thread::available_parallelism()
            .map(|n| n.get().min(16))
            .unwrap_or(4)),
    }
}

fn validate_flags(args: &[String], valued: &[&str], toggles: &[&str]) -> Result<(), TeacherError> {
    let mut seen = std::collections::BTreeSet::new();
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if !seen.insert(flag) {
            return Err(TeacherError::Config(format!("duplicate flag {flag}")));
        }
        if valued.contains(&flag) {
            if args.get(i + 1).is_none_or(|s| s.starts_with('-')) {
                return Err(TeacherError::Config(format!("missing value for {flag}")));
            }
            i += 2;
        } else if toggles.contains(&flag) {
            i += 1;
        } else {
            return Err(TeacherError::Config(format!("unknown flag {flag}")));
        }
    }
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

fn print_usage() {
    println!(
        "ultra-teacher — Pure-Rust SafeTensors open-weight ASR teacher downloader, sanity queue & personal WER bench\n\
         \n\
         Commands:\n\
           auth [--status] [--json] [--clear] [--stdin] [--token-file PATH] [--models-dir DIR]\n\
           list [--models-dir DIR] [--json]\n\
           download <alias> [--models-dir DIR] [--allow-noncommercial] [--hf-token-file PATH] [--no-prompt]\n\
           ensure-model [alias] [--models-dir DIR] [--no-auto-pull] [--allow-noncommercial] [--inventory] [--json]\n\
           verify-model <alias> [--models-dir DIR]\n\
           convert <src_dir> --out <dst.safetensors> [--dtype bf16|f32]\n\
           transcribe <wav> --model <alias> [--precision exact|int8] [--threads N]\n\
           transcribe-batch --model <alias> [--models-dir DIR] [--precision exact|int8] [--threads N]  (stdin: uid<TAB>wav)\n\
           queue --profile <dir> --model <alias[,...]> [--precision exact|int8] [--watch] [--poll-ms 1500]\n\
           live-queue --profile <dir> [--model <alias[,...]>] [--precision int8|exact] [--watch] [--no-auto-pull] [--idle-exit-sec 120]\n\
           check --profile <dir> --model <alias[,...]> [--precision exact|int8]\n\
           spot-check --profile <dir> [--verdict misread|listen|all]\n\
           benchmark --profile <dir> --models <alias[,...]> [--isosyll-model DIR] [--split dev|seal|held-out|all] [--allow-sealed-evaluation]\n\
         \n\
         Queue/check score Train only. --profile is an existing mutable native profile, never a portable dataset.\n\
         Benchmark defaults to dev; intended-prompt references are not verified transcripts.\n\
         Isosyll comparison uses recorded live hypotheses unless --isosyll-model selects raw acoustic-engine decoding; neither certifies product-policy gains."
    );
}

#[cfg(test)]
mod flag_tests {
    use super::*;
    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|v| (*v).into()).collect()
    }
    #[test]
    fn rejects_unknown_duplicate_missing_and_invalid_numeric_flags() {
        for values in [
            vec!["--split", "seal"],
            vec!["--profile"],
            vec!["--watch", "--watch"],
            vec!["--profile", "--model"],
        ] {
            assert!(validate_flags(&args(&values), &["--profile"], &["--watch"]).is_err());
        }
        assert!(parse_threads(&args(&["--threads", "0"])).is_err());
        assert!(parse_threads(&args(&["--threads", "junk"])).is_err());
        assert_eq!(parse_threads(&args(&["--threads", "4"])).unwrap(), 4);
    }
    #[test]
    fn sealed_evaluation_requires_explicit_admission_before_model_loading() {
        let err = cmd_benchmark(&args(&[
            "--profile",
            "/abs/not-present",
            "--split",
            "held-out",
        ]))
        .unwrap_err();
        assert!(err.to_string().contains("--allow-sealed-evaluation"));
        let err = cmd_benchmark(&args(&["--profile", "/abs/not-present"])).unwrap_err();
        assert!(!err.to_string().contains("--allow-sealed-evaluation"));
    }
}
