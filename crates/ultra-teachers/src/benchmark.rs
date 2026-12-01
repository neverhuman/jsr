//! Single-speaker, single-microphone personal WER leaderboard comparing Isosyll against
//! downloaded open-weight teacher models on held-out `dev` / `seal` splits under pinned
//! `ultra-en-wer-norm/v1` with paired cluster bootstrap 95% confidence intervals.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use ultra_engine::kernels::Isa;
use ultra_engine::{Engine, Model, Precision, Workspace};
use ultra_eval::bootstrap::{
    paired_cluster_bootstrap, BootstrapConfig, PairedUnit, MIN_REPLICATES,
};
use ultra_eval::wer::{align_text, EditCounts};
use ultra_frontend::read_audio_16k_mono;
use ultra_personal::{CaptureRecord, DataSplit, ProfileLedger, RateBucket, TeacherCheckCache};

use crate::infer::TeacherEngine;
use crate::sanity::{now_ms, score_single_clip};
use crate::TeacherError;

/// Which held-out split(s) to evaluate in the personal benchmark.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkSplit {
    Dev,
    Seal,
    HeldOut,
    All,
}

impl BenchmarkSplit {
    pub fn parse(s: &str) -> Result<Self, TeacherError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "dev" => Ok(Self::Dev),
            "seal" => Ok(Self::Seal),
            "heldout" | "held_out" | "held-out" => Ok(Self::HeldOut),
            "all" => Ok(Self::All),
            other => Err(TeacherError::Config(format!(
                "unknown split '{other}' (expected dev, seal, held-out, or all)"
            ))),
        }
    }

    pub fn matches(self, split: DataSplit) -> bool {
        match self {
            Self::Dev => split == DataSplit::Dev,
            Self::Seal => split == DataSplit::Seal,
            Self::HeldOut => matches!(split, DataSplit::Dev | DataSplit::Seal),
            Self::All => true,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dev => "dev",
            Self::Seal => "seal",
            Self::HeldOut => "held_out",
            Self::All => "all",
        }
    }
}

/// Per-model benchmark result row on the single-speaker personal dataset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelBenchRow {
    pub model_name: String,
    pub model_rev: String,
    pub precision: String,
    pub utterances: usize,
    pub ref_words: u64,
    pub errors: u64,
    pub wer: f64,
    pub wer_by_rate: BTreeMap<String, f64>,
    pub total_audio_sec: f64,
    pub total_infer_ms: u64,
    pub rtf: f64,
    /// Paired bootstrap delta `isosyll_wer - teacher_wer` (negative means Isosyll beats teacher!).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_vs_isosyll: Option<PairedDeltaSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedDeltaSummary {
    pub isosyll_minus_teacher: f64,
    pub ci95_lower: f64,
    pub ci95_upper: f64,
    pub limited: bool,
}

/// Full personal WER leaderboard report persisted to `<profile_dir>/teacher_reports/`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonalBenchReport {
    pub schema: String,
    pub profile_dir: String,
    pub split: String,
    pub utterances: usize,
    pub total_audio_sec: f64,
    pub created_at_ms: u64,
    pub rows: Vec<ModelBenchRow>,
}

/// Run the single-speaker, single-mic WER benchmark comparing Isosyll vs `teachers`.
pub fn run_personal_benchmark(
    profile_dir: &Path,
    split: BenchmarkSplit,
    isosyll_model_dir: Option<&Path>,
    teachers: &mut [Box<dyn TeacherEngine>],
) -> Result<(PersonalBenchReport, PathBuf, PathBuf), TeacherError> {
    let ledger = ProfileLedger::open(profile_dir)
        .map_err(|e| TeacherError::Config(format!("open ledger: {e}")))?;
    let mat = ledger
        .materialize()
        .map_err(|e| TeacherError::Config(format!("materialize ledger: {e}")))?;
    let clips: Vec<CaptureRecord> = mat
        .captures
        .into_iter()
        .filter(|c| split.matches(c.split))
        .collect();
    if clips.is_empty() {
        return Err(TeacherError::Config(format!(
            "no active captures found in split '{}' of {}",
            split.as_str(),
            profile_dir.display()
        )));
    }

    let mut cache = TeacherCheckCache::open(profile_dir)?;
    let (isosyll_row, isosyll_edits) = evaluate_isosyll(profile_dir, &clips, isosyll_model_dir)?;

    let mut rows = vec![isosyll_row];
    for eng in teachers.iter_mut() {
        let (mut row, teacher_edits) =
            evaluate_teacher(profile_dir, &clips, eng.as_mut(), &mut cache)?;
        row.delta_vs_isosyll = compute_paired_delta(&clips, &teacher_edits, &isosyll_edits);
        rows.push(row);
    }
    rows.sort_by(|a, b| a.wer.total_cmp(&b.wer));

    let total_audio_sec: f64 = clips.iter().map(|c| f64::from(c.rate.total_sec)).sum();
    let created_at_ms = now_ms();
    let report = PersonalBenchReport {
        schema: "ultra.personal-wer-bench/v1".to_owned(),
        profile_dir: profile_dir.display().to_string(),
        split: split.as_str().to_owned(),
        utterances: clips.len(),
        total_audio_sec,
        created_at_ms,
        rows,
    };

    let report_dir = profile_dir.join("teacher_reports");
    fs::create_dir_all(&report_dir)?;
    let stem = format!("personal_wer_{}_{}", split.as_str(), created_at_ms);
    let json_path = report_dir.join(format!("{stem}.json"));
    let md_path = report_dir.join(format!("{stem}.md"));
    fs::write(&json_path, serde_json::to_vec_pretty(&report)?)?;
    fs::write(&md_path, format_markdown_report(&report))?;

    Ok((report, md_path, json_path))
}

fn evaluate_isosyll(
    profile_dir: &Path,
    clips: &[CaptureRecord],
    model_dir: Option<&Path>,
) -> Result<(ModelBenchRow, Vec<EditCounts>), TeacherError> {
    let mut engine_opt = match model_dir {
        Some(dir) => {
            let model = Model::load(dir, true)
                .map_err(|e| TeacherError::Config(format!("load Isosyll model: {e}")))?;
            let prec = if model.blocks.iter().any(|b| b.qkv.q.is_some()) {
                Precision::Int8
            } else {
                Precision::F32
            };
            let eng = Engine::new(Arc::new(model), Isa::detect(), prec)
                .map_err(|e| TeacherError::Config(format!("init Isosyll engine: {e}")))?;
            Some((eng, dir.display().to_string()))
        }
        None => None,
    };

    let mut per_clip = Vec::with_capacity(clips.len());
    let mut total_ms = 0u64;
    let mut ws = Workspace::default();
    for cap in clips {
        let hyp = if let Some((eng, _)) = engine_opt.as_mut() {
            let pcm = read_audio_16k_mono(&profile_dir.join(&cap.audio_relpath))
                .map_err(|e| TeacherError::Format(format!("read WAV: {e}")))?;
            let t0 = Instant::now();
            let mut stream = eng.create_stream();
            stream
                .accept_i16(&pcm)
                .map_err(|e| TeacherError::Inference(format!("Isosyll accept_i16: {e}")))?;
            stream.input_finished();
            while eng
                .decode(&mut [&mut stream], &mut ws)
                .map_err(|e| TeacherError::Inference(format!("Isosyll decode: {e}")))?
                > 0
            {}
            total_ms += t0.elapsed().as_millis() as u64;
            eng.text(&stream)
        } else {
            cap.live_hyp.clone()
        };
        per_clip.push(align_text(&cap.spoken_text, &hyp).counts);
    }

    let (name, rev, prec) = match &engine_opt {
        Some((eng, dir)) => (
            "Isosyll (local)".to_owned(),
            dir.clone(),
            format!("{:?}", eng.precision).to_ascii_lowercase(),
        ),
        None => (
            "Isosyll (recorded live_hyp)".to_owned(),
            "ledger".to_owned(),
            "recorded".to_owned(),
        ),
    };
    Ok((
        build_bench_row(name, rev, prec, clips, &per_clip, total_ms),
        per_clip,
    ))
}

fn evaluate_teacher(
    profile_dir: &Path,
    clips: &[CaptureRecord],
    engine: &mut dyn TeacherEngine,
    cache: &mut TeacherCheckCache,
) -> Result<(ModelBenchRow, Vec<EditCounts>), TeacherError> {
    let mut per_clip = Vec::with_capacity(clips.len());
    let mut total_ms = 0u64;
    for cap in clips {
        let existing = cache
            .records()
            .iter()
            .find(|r| {
                r.utt_id == cap.utt_id
                    && r.audio_sha256 == cap.audio_sha256
                    && r.model_id == engine.model_id()
                    && r.model_rev == engine.model_rev()
            })
            .cloned();
        let rec = match existing {
            Some(r) => r,
            None => score_single_clip(profile_dir, cap, engine, cache)?,
        };
        total_ms += rec.infer_ms;
        per_clip.push(align_text(&cap.spoken_text, &rec.teacher_hyp).counts);
    }
    let row = build_bench_row(
        engine.model_id().to_owned(),
        engine.model_rev().to_owned(),
        engine.precision().as_str().to_owned(),
        clips,
        &per_clip,
        total_ms,
    );
    Ok((row, per_clip))
}

fn build_bench_row(
    model_name: String,
    model_rev: String,
    precision: String,
    clips: &[CaptureRecord],
    edits: &[EditCounts],
    total_infer_ms: u64,
) -> ModelBenchRow {
    let mut total = EditCounts::default();
    let mut by_rate: BTreeMap<RateBucket, EditCounts> = BTreeMap::new();
    let mut total_audio_sec = 0.0_f64;

    for (cap, ed) in clips.iter().zip(edits.iter()) {
        total.add(ed);
        by_rate.entry(cap.rate.measured_bucket).or_default().add(ed);
        total_audio_sec += f64::from(cap.rate.total_sec);
    }

    let mut wer_by_rate = BTreeMap::new();
    for (bucket, ed) in by_rate {
        if let Some(w) = ed.wer() {
            wer_by_rate.insert(bucket.as_str().to_owned(), w);
        }
    }
    let rtf = if total_audio_sec > 0.0 {
        (total_infer_ms as f64 / 1000.0) / total_audio_sec
    } else {
        0.0
    };
    ModelBenchRow {
        model_name,
        model_rev,
        precision,
        utterances: clips.len(),
        ref_words: total.ref_words,
        errors: total.errors(),
        wer: total.wer().unwrap_or(0.0),
        wer_by_rate,
        total_audio_sec,
        total_infer_ms,
        rtf,
        delta_vs_isosyll: None,
    }
}

fn compute_paired_delta(
    clips: &[CaptureRecord],
    teacher_edits: &[EditCounts],
    isosyll_edits: &[EditCounts],
) -> Option<PairedDeltaSummary> {
    let units: Vec<PairedUnit> = clips
        .iter()
        .zip(teacher_edits.iter())
        .zip(isosyll_edits.iter())
        .filter(|((_, _), iso)| iso.ref_words > 0)
        .map(|((cap, tea), iso)| PairedUnit {
            dataset: "personal".to_owned(),
            cluster: cap.family_id.clone(),
            num_a: tea.errors(),
            num_b: iso.errors(),
            den: iso.ref_words,
        })
        .collect();
    if units.is_empty() {
        return None;
    }
    let cfg = BootstrapConfig {
        replicates: MIN_REPLICATES,
        seed: 0x1505_7111,
        alpha: 0.025,
    };
    let res = paired_cluster_bootstrap(&units, None, &cfg).ok()?;
    Some(PairedDeltaSummary {
        isosyll_minus_teacher: res.delta,
        ci95_lower: res.lower,
        ci95_upper: res.upper,
        limited: res.limited,
    })
}

/// Format a readable Markdown leaderboard comparing Isosyll and open-weight teacher models.
pub fn format_markdown_report(report: &PersonalBenchReport) -> String {
    let mut md = format!(
        "# Single-Speaker Personal WER Leaderboard (`{}`)\n\n- Profile: `{}`\n- Utterances: `{}` ({:.1}s audio)\n- Normalizer: `ultra-en-wer-norm/v1`\n\n| Rank | System | Precision | WER ↓ | Normal | Fast | Turbo | RTF | Δ vs Isosyll (95% CI) |\n|---:|---|---|---:|---:|---:|---:|---:|---|\n",
        report.split, report.profile_dir, report.utterances, report.total_audio_sec
    );
    for (idx, r) in report.rows.iter().enumerate() {
        let fmt_rate = |k: &str| {
            r.wer_by_rate
                .get(k)
                .map_or_else(|| "—".to_owned(), |w| format!("{:.2}%", w * 100.0))
        };
        let delta = match &r.delta_vs_isosyll {
            Some(d) => format!(
                "{:+.2} pp [{:+.2}, {:+.2}]{}",
                d.isosyll_minus_teacher * 100.0,
                d.ci95_lower * 100.0,
                d.ci95_upper * 100.0,
                if d.limited { " (sparse)" } else { "" }
            ),
            None => "baseline".to_owned(),
        };
        md.push_str(&format!(
            "| {} | `{}` | {} | **{:.2}%** | {} | {} | {} | {:.3}x | {} |\n",
            idx + 1,
            r.model_name,
            r.precision,
            r.wer * 100.0,
            fmt_rate("normal"),
            fmt_rate("fast"),
            fmt_rate("turbo"),
            r.rtf,
            delta
        ));
    }
    md
}
