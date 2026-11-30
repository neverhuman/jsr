//! Candidate execution and `frontier.json` emission for `ultra bench-suite`.

use std::path::Path;

use crate::runner::{resolve_bundle_or_zipformer, resolve_r1_bundle};
use crate::suite_abab::run_abab_timing_blocks;
use crate::suite_engine::{resolve_r1_weights_dir, run_engine_candidate};
use crate::suite_ladder::{run_density_ladder, validate_qualified_ladder_preset, LadderSpec};
use crate::suite_latency::FrontierReport;
use crate::suite_manifest::{
    parse_cpuset, read_cpu_affinity_list, validate_qualified_preflight, write_bytes_create_new,
};
use crate::suite_pins::is_nemotron_candidate;
use crate::suite_r1_z::{run_r1_candidate, run_zipformer_candidate};
use crate::suite_runners::{run_nemotron_candidate, run_offline_candidate, SuiteCtx};
use crate::CliError;

/// Enforce scheduler-policy guards for `--coalesce-ms`.
pub fn validate_coalesce_policy(
    coalesce_ms: u32,
    abab_blocks: usize,
    qualified: bool,
) -> Result<(), CliError> {
    if coalesce_ms == 0 {
        return Ok(());
    }
    if abab_blocks > 0 {
        return Err(CliError::Config(format!(
            "--abab-blocks ({abab_blocks}) cannot be combined with --coalesce-ms {coalesce_ms}: \
             ABAB timing runs single-stream unpaced blocks (streams=1, paced=false, coalesce_ms=0) \
             for kernel-only comparisons; measure coalescing with a separately counterbalanced paced run"
        )));
    }
    if qualified {
        return Err(CliError::Config(format!(
            "--qualified locks --coalesce-ms 0 per FREEZE.md §3 (got --coalesce-ms {coalesce_ms}); \
             unregistered scheduler coalescing is exploratory-only"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_qualified_suite_run(
    grid_ms: u32,
    max_chunks: usize,
    threads: i32,
    coalesce_ms: u32,
    full_machine_requested: bool,
    density_workers: usize,
    sustained_workers: Option<usize>,
    density_ladder: Option<&LadderSpec>,
    density_seconds: &mut f64,
    density_seconds_explicit: bool,
    density_repeats: usize,
    confirm_s: f64,
    sustained_seconds: Option<f64>,
    observer_cpus: Option<&str>,
    obs_vec: Option<&[usize]>,
    lease_path: Option<&Path>,
    build_commit: &str,
    build_dirty: bool,
) -> Result<(), CliError> {
    if grid_ms != 320 || max_chunks != 2 || threads != 1 || coalesce_ms != 0 {
        return Err(CliError::Config(format!(
            "--qualified locks --grid-ms 320, --max-chunks 2, --threads 1, and --coalesce-ms 0 per FREEZE.md §3 (got grid_ms={grid_ms}, max_chunks={max_chunks}, threads={threads}, coalesce_ms={coalesce_ms})"
        )));
    }
    let expected_workers = if full_machine_requested { 60 } else { 4 };
    if density_workers != expected_workers {
        return Err(CliError::Config(format!(
            "--qualified requires exactly {expected_workers} workers ({}; got --density-workers {density_workers}; FREEZE.md §3 / N9)",
            if full_machine_requested { "15 CCX x 4" } else { "per-CCX = 4" }
        )));
    }
    if let Some(sw) = sustained_workers {
        if sw != expected_workers {
            return Err(CliError::Config(format!(
                "--qualified requires --sustained-workers {expected_workers} (got {sw}; FREEZE.md §3 / N9)"
            )));
        }
    }
    let min_step_s = if density_ladder.is_some() {
        120.0
    } else {
        300.0
    };
    if !density_seconds_explicit {
        *density_seconds = min_step_s;
    }
    if let Some(spec) = density_ladder {
        validate_qualified_ladder_preset(spec, density_repeats, *density_seconds, confirm_s)?;
    } else if *density_seconds > 0.0 && *density_seconds < min_step_s {
        return Err(CliError::Config(format!(
            "--qualified density step requires >= {min_step_s} s per FREEZE.md §3/§4.4 (got {})",
            *density_seconds
        )));
    }
    let svc_spec = read_cpu_affinity_list();
    let _freeze_commit = validate_qualified_preflight(
        &svc_spec,
        observer_cpus,
        lease_path,
        build_commit,
        build_dirty,
        "bench-freeze-v1",
    )?;
    if *density_seconds > 0.0 || density_ladder.is_some() || sustained_seconds.is_some() {
        let svc_cpus: Vec<usize> = parse_cpuset(&svc_spec)?
            .into_iter()
            .map(|c| c as usize)
            .collect();
        let assigned =
            ultra_stream::assign_worker_cpus(expected_workers, &svc_cpus, obs_vec, true)?;
        ultra_stream::verify_worker_ccx_packing(&assigned, full_machine_requested)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_suite_candidates(
    ctx: &SuiteCtx<'_>,
    cand_list: &[&str],
    density_ladder: Option<LadderSpec>,
    density_repeats: usize,
    confirm_s: f64,
    abab_baseline_idx: Option<usize>,
    abab_blocks: usize,
) -> Result<(), CliError> {
    let ladder_file = if let Some(spec) = density_ladder {
        let _lad = run_density_ladder(ctx, cand_list, spec, density_repeats, confirm_s)?;
        Some(
            ctx.out_dir
                .join("density_ladder.json")
                .to_string_lossy()
                .into_owned(),
        )
    } else {
        None
    };
    let abab_file = if let Some(base_idx) = abab_baseline_idx {
        let _abab = run_abab_timing_blocks(ctx, cand_list, abab_blocks, base_idx)?;
        Some(
            ctx.out_dir
                .join("abab_timing.json")
                .to_string_lossy()
                .into_owned(),
        )
    } else {
        None
    };

    let mut rows = Vec::new();
    for &raw_cand in cand_list {
        if is_nemotron_candidate(raw_cand) {
            rows.push(run_nemotron_candidate(ctx, raw_cand)?);
            continue;
        }
        if let Some(eng_res) = resolve_r1_weights_dir(raw_cand, ctx.precision) {
            let (weights_dir, prec) = eng_res?;
            rows.push(run_engine_candidate(ctx, raw_cand, weights_dir, prec)?);
            continue;
        }
        if let Some(r1_res) = resolve_r1_bundle(raw_cand, ctx.precision) {
            let (bundle_dir, prec) = r1_res?;
            rows.push(run_r1_candidate(ctx, raw_cand, bundle_dir, prec)?);
            continue;
        }
        if let Some(z_res) = resolve_bundle_or_zipformer(raw_cand, ctx.precision, ctx.threads, 0.8)
        {
            let (bundle_id, zcfg) = z_res?;
            rows.push(run_zipformer_candidate(ctx, raw_cand, bundle_id, zcfg)?);
            continue;
        }
        rows.push(run_offline_candidate(ctx, raw_cand)?);
    }

    let report = FrontierReport {
        schema: "ultra.frontier-suite/v1".into(),
        split: ctx.split.to_owned(),
        panel_manifest_sha256: ctx.panel_manifest_sha256.map(str::to_owned),
        grid_ms: ctx.grid_ms,
        max_chunks: ctx.max_chunks,
        source_commit: ctx.commit.to_owned(),
        hardware_id: ctx.hardware_id.to_owned(),
        completion_status: ctx.status_tag.into(),
        density_ladder_file: ladder_file,
        abab_timing_file: abab_file,
        rows,
    };
    let frontier_path = ctx.out_dir.join("frontier.json");
    let json_bytes =
        serde_json::to_vec_pretty(&report).map_err(|e| CliError::Internal(e.to_string()))?;
    write_bytes_create_new(&frontier_path, &json_bytes)?;
    println!("{}", String::from_utf8_lossy(&json_bytes));
    Ok(())
}
