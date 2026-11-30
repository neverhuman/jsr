//! CLI argument parsing for `ultra-cold-wav`.

use std::path::PathBuf;
use ultra_bridge::{require, Result};

#[derive(Debug, PartialEq)]
pub(super) struct CliArgs {
    pub(super) kind: String,
    pub(super) bundle: PathBuf,
    pub(super) wav_dir: PathBuf,
    pub(super) output: PathBuf,
    pub(super) trace_path: Option<PathBuf>,
    pub(super) workers: usize,
    pub(super) chunk: Option<usize>,
    pub(super) beam: usize,
    pub(super) beam_max_symbols: usize,
    pub(super) beam_margin: f32,
    pub(super) lm_path: Option<PathBuf>,
    pub(super) lm_weight: f32,
    pub(super) lodr_weight: f32,
    pub(super) blank_penalty: f32,
}

pub(super) fn usage() -> &'static str {
    "usage: ultra-cold-wav [--workers N] [--chunk C] [--beam B] [--beam-max-symbols S] [--beam-margin M] [--lm PATH --lm-weight W --lodr-weight R --blank-penalty P] BACKEND MODEL_DIR WAV_DIR PREDICTIONS.jsonl [TRACE.jsonl]"
}

pub(super) fn parse_args(args: &[String]) -> Result<CliArgs> {
    let mut workers: usize = 1;
    let mut chunk: Option<usize> = None;
    let mut beam: usize = 1;
    let mut beam_max_symbols: usize = 1;
    let mut beam_margin: f32 = 0.0;
    let mut lm_path: Option<PathBuf> = None;
    let mut lm_weight: f32 = 0.0;
    let mut lodr_weight: f32 = 0.0;
    let mut blank_penalty: f32 = 0.0;
    let mut positional: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        let next_val = |idx: usize, name: &str| -> Result<&str> {
            args.get(idx + 1)
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {name}; {}", usage()).into())
        };
        if arg == "--workers" {
            let val = next_val(i, "--workers")?;
            workers = val
                .parse::<usize>()
                .map_err(|_| format!("invalid --workers value: {val}"))?;
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--workers=") {
            workers = val
                .parse::<usize>()
                .map_err(|_| format!("invalid --workers value: {val}"))?;
            i += 1;
        } else if arg == "--chunk" {
            let val = next_val(i, "--chunk")?;
            chunk = Some(
                val.parse::<usize>()
                    .map_err(|_| format!("invalid --chunk value: {val}"))?,
            );
            i += 2;
        } else if arg == "--beam" {
            let val = next_val(i, "--beam")?;
            beam = val
                .parse::<usize>()
                .map_err(|_| format!("invalid --beam value: {val}"))?;
            i += 2;
        } else if arg == "--beam-max-symbols" {
            let val = next_val(i, "--beam-max-symbols")?;
            beam_max_symbols = val
                .parse::<usize>()
                .map_err(|_| format!("invalid --beam-max-symbols value: {val}"))?;
            i += 2;
        } else if arg == "--beam-margin" {
            let val = next_val(i, "--beam-margin")?;
            beam_margin = val
                .parse::<f32>()
                .map_err(|_| format!("invalid --beam-margin value: {val}"))?;
            i += 2;
        } else if arg == "--lm" {
            lm_path = Some(PathBuf::from(next_val(i, "--lm")?));
            i += 2;
        } else if arg == "--lm-weight" {
            let val = next_val(i, "--lm-weight")?;
            lm_weight = val
                .parse::<f32>()
                .map_err(|_| format!("invalid --lm-weight value: {val}"))?;
            i += 2;
        } else if arg == "--lodr-weight" {
            let val = next_val(i, "--lodr-weight")?;
            lodr_weight = val
                .parse::<f32>()
                .map_err(|_| format!("invalid --lodr-weight value: {val}"))?;
            i += 2;
        } else if arg == "--blank-penalty" {
            let val = next_val(i, "--blank-penalty")?;
            blank_penalty = val
                .parse::<f32>()
                .map_err(|_| format!("invalid --blank-penalty value: {val}"))?;
            i += 2;
        } else if arg.starts_with("--") {
            return Err(format!("unknown option: {arg}; {}", usage()).into());
        } else {
            positional.push(arg.clone());
            i += 1;
        }
    }
    require(workers >= 1, "--workers must be >= 1")?;
    require(beam >= 1, "--beam must be >= 1")?;
    require(beam_max_symbols >= 1, "--beam-max-symbols must be >= 1")?;
    require(
        beam_margin.is_finite() && beam_margin >= 0.0,
        "--beam-margin must be finite and >= 0",
    )?;
    require(
        lm_weight.is_finite() && lm_weight >= 0.0,
        "--lm-weight must be finite and >= 0",
    )?;
    require(
        lodr_weight.is_finite() && lodr_weight >= 0.0,
        "--lodr-weight must be finite and >= 0",
    )?;
    require(blank_penalty.is_finite(), "--blank-penalty must be finite")?;
    let (kind, bundle, wav_dir, output, trace_path) = match positional.as_slice() {
        [kind, bundle, wav_dir, output] => (kind, bundle, wav_dir, output, None),
        [kind, bundle, wav_dir, output, trace] => (kind, bundle, wav_dir, output, Some(trace)),
        _ => return Err(usage().into()),
    };
    require(
        !(workers > 1 && trace_path.is_some()),
        "TRACE.jsonl is only supported with --workers 1",
    )?;
    let has_native_decode_opts = chunk.is_some()
        || beam > 1
        || beam_max_symbols > 1
        || beam_margin != 0.0
        || lm_path.is_some()
        || lm_weight != 0.0
        || lodr_weight != 0.0
        || blank_penalty != 0.0;
    let is_native = matches!(kind.as_str(), "r1-engine-int8" | "r1-engine-fp32");
    require(
        is_native || !has_native_decode_opts,
        "--chunk/--beam/--lm options are only supported with r1-engine-int8 and r1-engine-fp32",
    )?;
    if lm_path.is_some() {
        require(lm_weight > 0.0, "--lm requires --lm-weight > 0")?;
    } else {
        require(
            lm_weight == 0.0 && lodr_weight == 0.0 && blank_penalty == 0.0,
            "--lm-weight/--lodr-weight/--blank-penalty require --lm",
        )?;
    }
    Ok(CliArgs {
        kind: kind.clone(),
        bundle: PathBuf::from(bundle),
        wav_dir: PathBuf::from(wav_dir),
        output: PathBuf::from(output),
        trace_path: trace_path.map(PathBuf::from),
        workers,
        chunk,
        beam,
        beam_max_symbols,
        beam_margin,
        lm_path,
        lm_weight,
        lodr_weight,
        blank_penalty,
    })
}
