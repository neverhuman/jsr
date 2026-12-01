//! Simple single-input, single-output teacher sanity-check queue worker and CLI spot-check
//! triage (`#![forbid(unsafe_code)]`).
//!
//! Queue contract:
//! - Exclusive lockfile `<profile_dir>/teacher_worker.lock` (single worker at a time).
//! - Pulls **1** unscored active capture from `ledger.jsonl` (newest / re-recorded first).
//! - Runs strictly reference-blind teacher inference (16 kHz mono PCM only).
//! - `fsync`-appends **1** content-addressed record to `<profile_dir>/teacher_checks.jsonl`.
//! - Updates `<profile_dir>/teacher_worker.status.json` so `F7 Train` shows live progress.
#![forbid(unsafe_code)]

use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use ultra_personal::{
    CaptureRecord, DataSplit, ProfileLedger, SanityVerdict, TeacherCheckCache, TeacherCheckRecord,
    TeacherWorkerStatus,
};

use crate::infer::TeacherEngine;
use crate::profile_input::{active_captures, checked_path, validate_native_profile, verified_pcm};
use crate::TeacherError;

/// Summary returned after one pass of the single-input teacher queue.
#[derive(Debug, Clone, Default)]
pub struct QueuePassSummary {
    pub active_clips: usize,
    pub newly_scored: usize,
    pub skipped_cached: usize,
    pub errors: usize,
    pub remaining: usize,
}

/// Exclusive worker lockfile guard (`<profile_dir>/teacher_worker.lock`).
pub struct WorkerLock {
    path: PathBuf,
}

impl WorkerLock {
    pub fn acquire(profile_dir: &Path) -> Result<Self, TeacherError> {
        validate_native_profile(profile_dir)?;
        let path = checked_path(profile_dir, Path::new("teacher_worker.lock"))?;
        if path.exists() && is_lock_stale(&path) {
            let _ = fs::remove_file(&path);
        }
        let mut f = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .map_err(|e| {
                TeacherError::Config(format!(
                    "teacher worker lock busy at {} ({e}) — another worker is running",
                    path.display()
                ))
            })?;
        let pid = std::process::id();
        writeln!(f, "pid={pid}\nstarted_ms={}", now_ms())?;
        Ok(Self { path })
    }
}

impl Drop for WorkerLock {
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
        return false;
    };
    #[cfg(target_os = "linux")]
    {
        !Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        false
    }
}

/// Score one single capture strictly reference-blind and `fsync`-append 1 row to the cache.
pub fn score_single_clip(
    profile_dir: &Path,
    cap: &CaptureRecord,
    engine: &mut dyn TeacherEngine,
    cache: &mut TeacherCheckCache,
) -> Result<TeacherCheckRecord, TeacherError> {
    let pcm = verified_pcm(profile_dir, cap)?;
    let out = engine.transcribe_pcm16k(&pcm)?;
    let record = TeacherCheckRecord::from_inference(
        cap.utt_id.clone(),
        cap.audio_sha256.clone(),
        engine.model_id().to_owned(),
        engine.model_rev().to_owned(),
        engine.precision().as_str().to_owned(),
        cap.spoken_text.clone(),
        out.text,
        cap.high_value_error,
        out.mean_token_prob,
        out.min_token_prob,
        out.avg_logprob,
        out.no_speech_prob,
        out.compression_ratio,
        out.word_scores,
        out.infer_ms,
        now_ms(),
    );
    cache.append(record.clone())?;
    Ok(record)
}

/// Drain the single-input queue once across `engines`, processing strictly 1 clip at a time
/// and updating `teacher_worker.status.json` after every clip.
pub fn run_queue_once(
    profile_dir: &Path,
    engines: &mut [Box<dyn TeacherEngine>],
) -> Result<QueuePassSummary, TeacherError> {
    let _lock = WorkerLock::acquire(profile_dir)?;
    drain_queue_unlocked(profile_dir, engines)
}

/// Continuous single-input queue daemon (`--watch`): drains unscored clips one-by-one, then
/// sleeps `poll_ms` and re-checks `ledger.jsonl` for newly recorded or re-recorded clips.
pub fn run_queue_watch(
    profile_dir: &Path,
    engines: &mut [Box<dyn TeacherEngine>],
    poll_ms: u64,
    max_idle_polls: Option<usize>,
) -> Result<QueuePassSummary, TeacherError> {
    let _lock = WorkerLock::acquire(profile_dir)?;
    let mut total = QueuePassSummary::default();
    let mut idle_polls = 0usize;
    loop {
        let pass = drain_queue_unlocked(profile_dir, engines)?;
        total.active_clips = pass.active_clips;
        total.newly_scored += pass.newly_scored;
        total.skipped_cached = pass.skipped_cached;
        total.errors += pass.errors;
        total.remaining = pass.remaining;
        if pass.newly_scored == 0 {
            idle_polls += 1;
            if max_idle_polls.is_some_and(|m| idle_polls >= m) {
                return Ok(total);
            }
            thread::sleep(Duration::from_millis(poll_ms.max(200)));
        } else {
            idle_polls = 0;
        }
    }
}

fn cached(cache: &TeacherCheckCache, cap: &CaptureRecord, engine: &dyn TeacherEngine) -> bool {
    cache.records().iter().any(|record| {
        record.utt_id == cap.utt_id
            && record.audio_sha256 == cap.audio_sha256
            && record.model_id == engine.model_id()
            && record.model_rev == engine.model_rev()
            && record.precision == engine.precision().as_str()
            && record.prompt_text == cap.spoken_text
    })
}

fn drain_queue_unlocked(
    profile_dir: &Path,
    engines: &mut [Box<dyn TeacherEngine>],
) -> Result<QueuePassSummary, TeacherError> {
    let model_names: Vec<String> = engines.iter().map(|e| e.model_id().to_owned()).collect();
    let mut summary = QueuePassSummary::default();

    loop {
        let captures: Vec<_> = active_captures(profile_dir)?
            .into_iter()
            .filter(|cap| cap.split == DataSplit::Train)
            .collect();
        let mut cache = TeacherCheckCache::open(profile_dir)?;
        summary.active_clips = captures.len();

        let total_jobs: usize = engines
            .iter()
            .map(|e| {
                captures
                    .iter()
                    .filter(|cap| !cached(&cache, cap, e.as_ref()))
                    .count()
            })
            .sum();
        let total_possible = captures.len().saturating_mul(engines.len());
        let completed_now = total_possible.saturating_sub(total_jobs);

        // Pick strictly ONE next (engine_idx, capture) job.
        let next_job = engines.iter().enumerate().find_map(|(ei, eng)| {
            captures
                .iter()
                .rev()
                .find(|cap| !cached(&cache, cap, eng.as_ref()))
                .cloned()
                .map(|cap| (ei, cap))
        });

        let Some((engine_idx, cap)) = next_job else {
            summary.skipped_cached = completed_now.saturating_sub(summary.newly_scored);
            summary.remaining = 0;
            TeacherWorkerStatus {
                state: "idle".to_owned(),
                active_utt_id: None,
                queued_count: 0,
                completed_count: completed_now,
                models: model_names.clone(),
                updated_at_ms: now_ms(),
            }
            .save(profile_dir)?;
            return Ok(summary);
        };

        TeacherWorkerStatus {
            state: "scoring".to_owned(),
            active_utt_id: Some(cap.utt_id.clone()),
            queued_count: total_jobs,
            completed_count: completed_now,
            models: model_names.clone(),
            updated_at_ms: now_ms(),
        }
        .save(profile_dir)?;

        let eng = &mut *engines[engine_idx];
        match score_single_clip(profile_dir, &cap, eng, &mut cache) {
            Ok(rec) => {
                summary.newly_scored += 1;
                eprintln!(
                    "[ultra-teacher] scored {} ({}) -> {} | WER={:.1}% conf={:.0}% min={:.0}% ({} ms)",
                    rec.utt_id,
                    rec.model_id,
                    rec.verdict.short_badge(),
                    rec.wer_vs_prompt * 100.0,
                    rec.mean_token_prob * 100.0,
                    rec.min_token_prob * 100.0,
                    rec.infer_ms
                );
            }
            Err(err) => {
                eprintln!(
                    "[ultra-teacher] error scoring {} ({}): {err}",
                    cap.utt_id,
                    eng.model_id()
                );
                return Err(err);
            }
        }
    }
}

/// Interactive CLI audio spot-check playback for flagged clips (`[p]lay [k]eep [w]ithdraw [q]uit`).
pub fn spot_check_cli(profile_dir: &Path, verdict_filter: &str) -> Result<(), TeacherError> {
    let _lock = WorkerLock::acquire(profile_dir)?;
    let captures: Vec<_> = active_captures(profile_dir)?
        .into_iter()
        .filter(|cap| cap.split == DataSplit::Train)
        .collect();
    let ledger = ProfileLedger::open(profile_dir)
        .map_err(|e| TeacherError::Config(format!("open ledger: {e}")))?;
    let cache = TeacherCheckCache::open(profile_dir)?;
    let rows = cache.ranked_recordings(&captures);

    let filtered: Vec<_> = rows
        .into_iter()
        .filter(|r| match verdict_filter {
            "misread" => matches!(
                r.verdict,
                SanityVerdict::ConsensusMisread | SanityVerdict::LikelyMisreadOrCorrupt
            ),
            "listen" => r.verdict.needs_spot_check(),
            _ => true,
        })
        .collect();

    if filtered.is_empty() {
        println!("No recordings matched spot-check filter '{verdict_filter}'.");
        return Ok(());
    }

    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let mut mut_ledger = ledger;

    for (idx, row) in filtered.iter().enumerate() {
        println!(
            "\n[{}/{}] {}  {}  ({:.0} WPM, {:.1}s)",
            idx + 1,
            filtered.len(),
            row.verdict.short_badge(),
            row.utt_id,
            row.wpm,
            row.total_sec
        );
        println!("  Prompt : {}", row.display_text);
        println!("  Isosyll: {}", row.isosyll_hyp);
        for c in &row.checks {
            println!(
                "  {:<26}: {}  [WER={:.1}% conf={:.0}% min={:.0}%]",
                c.model_id,
                c.teacher_hyp,
                c.wer_vs_prompt * 100.0,
                c.mean_token_prob * 100.0,
                c.min_token_prob * 100.0
            );
        }
        let cap = captures
            .iter()
            .find(|cap| cap.utt_id == row.utt_id)
            .ok_or_else(|| TeacherError::Config("spot-check capture disappeared".into()))?;
        verified_pcm(profile_dir, cap)?;
        let wav = checked_path(profile_dir, Path::new(&row.audio_relpath))?;
        play_wav_blocking(&wav);
        loop {
            print!("  Action: [p]lay again  [k]eep  [w]ithdraw  [q]uit > ");
            let _ = io::stdout().flush();
            let Some(Ok(line)) = lines.next() else {
                return Ok(());
            };
            match line.trim().to_ascii_lowercase().as_str() {
                "p" | "" => {
                    verified_pcm(profile_dir, cap)?;
                    play_wav_blocking(&wav);
                }
                "k" => break,
                "w" => {
                    mut_ledger
                        .append_undo(
                            &row.utt_id,
                            &row.prompt_id,
                            "teacher_spot_check_withdraw",
                            now_ms(),
                        )
                        .map_err(|error| {
                            TeacherError::Config(format!("withdrawal was not saved: {error}"))
                        })?;
                    println!("  -> Withdrawn {}", row.utt_id);
                    break;
                }
                "q" => return Ok(()),
                _ => println!("  Enter p, k, w, or q."),
            }
        }
    }
    Ok(())
}

/// Play a WAV clip synchronously using native OS audio tools (zero new crate deps).
pub fn play_wav_blocking(wav: &Path) {
    #[cfg(target_os = "macos")]
    let candidates: &[(&str, &[&str])] = &[("afplay", &[])];
    #[cfg(not(target_os = "macos"))]
    let candidates: &[(&str, &[&str])] = &[("pw-play", &[]), ("paplay", &[]), ("aplay", &["-q"])];

    for &(bin, args) in candidates {
        if let Ok(status) = Command::new(bin).args(args).arg(wav).status() {
            if status.success() {
                return;
            }
        }
    }
    eprintln!(
        "  (audio player unavailable on this host; clip path: {})",
        wav.display()
    );
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
