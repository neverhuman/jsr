//! `isosyll personal` CLI commands: mic-locked profile inspection, Tier-3 personal text
//! import, and sealed multi-rate training snapshot export.
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

#[cfg(test)]
use ultra_personal::PromptItem;
use ultra_personal::{
    import_text_file, load_personal_bank_jsonl_verified, ProfileLedger, ProfileStore,
    PromptCategory, RateBucket,
};

#[path = "personal_bank.rs"]
mod bank;
#[path = "personal_datasets.rs"]
mod datasets;
#[path = "personal_live.rs"]
mod live;
#[path = "personal_models.rs"]
pub(crate) mod models;
#[path = "personal_profiles.rs"]
mod profiles;

#[derive(Debug, Clone, PartialEq)]
pub enum PersonalCmd {
    Model(models::ModelCommand),
    Profiles {
        personal_dir: Option<PathBuf>,
        json: bool,
    },
    BankImport {
        personal_dir: Option<PathBuf>,
        profile: String,
        paths: Vec<PathBuf>,
        max_sentences: usize,
        jsonl: bool,
    },
    BankGenerate {
        personal_dir: Option<PathBuf>,
        profile: Option<String>,
        category: PromptCategory,
        rate: RateBucket,
        count: usize,
        save: bool,
        json: bool,
    },
    Snapshot {
        personal_dir: Option<PathBuf>,
        profile: String,
        snapshot_id: Option<String>,
        portable_out: Option<PathBuf>,
        json: bool,
    },
    SnapshotVerify {
        dir: PathBuf,
    },
    SnapshotImport {
        dir: PathBuf,
        out: PathBuf,
    },
    Evaluate {
        snapshot: PathBuf,
        baseline: PathBuf,
        candidate: Option<PathBuf>,
        out: PathBuf,
    },
    LiveStatus {
        personal_dir: Option<PathBuf>,
        profile: String,
        json: bool,
    },
    LiveReconcile {
        personal_dir: Option<PathBuf>,
        profile: String,
        teacher_min_mean: Option<f32>,
        teacher_min_token: Option<f32>,
        required_teachers: Option<usize>,
        dry_run: bool,
        json: bool,
    },
}

fn next_flag_val(
    flag: &str,
    inline: Option<String>,
    iter: &mut std::slice::Iter<'_, String>,
) -> Result<String, String> {
    match inline {
        Some(v) => Ok(v),
        None => iter
            .next()
            .cloned()
            .ok_or_else(|| format!("{flag} needs a value")),
    }
}

fn split_flag(arg: &str) -> (&str, Option<String>) {
    if arg.starts_with("--") {
        if let Some((k, v)) = arg.split_once('=') {
            return (k, Some(v.to_owned()));
        }
    }
    (arg, None)
}

/// Parse `isosyll personal ...` arguments. Returns `Ok(None)` when help is requested.
pub fn parse_args(args: &[String]) -> Result<Option<PersonalCmd>, String> {
    let mut iter = args.iter();
    let Some(sub) = iter.next() else {
        return Ok(None);
    };
    if sub == "--help" || sub == "-h" {
        return Ok(None);
    }
    match sub.as_str() {
        "model-activate" | "model-deactivate" => models::parse(sub, iter).map(|cmd| cmd.map(PersonalCmd::Model)),
        "profiles" => {
            let mut personal_dir = None;
            let mut json = false;
            while let Some(raw) = iter.next() {
                if raw == "--help" || raw == "-h" {
                    return Ok(None);
                }
                let (flag, inline) = split_flag(raw);
                match flag {
                    "--personal-dir" => {
                        personal_dir = Some(PathBuf::from(next_flag_val(flag, inline, &mut iter)?))
                    }
                    "--json" => json = true,
                    other => return Err(format!("unknown argument '{other}'")),
                }
            }
            Ok(Some(PersonalCmd::Profiles { personal_dir, json }))
        }
        "bank-import" => {
            let mut personal_dir = None;
            let mut profile = None;
            let mut paths = Vec::new();
            let mut max_sentences = 1_000usize;
            let mut jsonl = false;
            while let Some(raw) = iter.next() {
                if raw == "--help" || raw == "-h" {
                    return Ok(None);
                }
                let (flag, inline) = split_flag(raw);
                match flag {
                    "--personal-dir" => {
                        personal_dir = Some(PathBuf::from(next_flag_val(flag, inline, &mut iter)?))
                    }
                    "--profile" => profile = Some(next_flag_val(flag, inline, &mut iter)?),
                    "--max-sentences" => {
                        let v = next_flag_val(flag, inline, &mut iter)?;
                        max_sentences = v
                            .parse()
                            .map_err(|_| format!("--max-sentences: invalid value '{v}'"))?;
                    }
                    "--jsonl" => jsonl = true,
                    f if f.starts_with('-') => return Err(format!("unknown argument '{f}'")),
                    _ => paths.push(PathBuf::from(raw)),
                }
            }
            let profile = profile.ok_or("personal bank-import needs --profile <id>")?;
            if paths.is_empty() {
                return Err("personal bank-import needs at least one text/markdown/jsonl file".into());
            }
            Ok(Some(PersonalCmd::BankImport {
                personal_dir,
                profile,
                paths,
                max_sentences,
                jsonl,
            }))
        }
        "bank-generate" => {
            let mut personal_dir = None;
            let mut profile = None;
            let mut category = PromptCategory::AutoMix;
            let mut rate = RateBucket::Normal;
            let mut count = 50usize;
            let mut save = false;
            let mut json = false;
            while let Some(raw) = iter.next() {
                if raw == "--help" || raw == "-h" {
                    return Ok(None);
                }
                let (flag, inline) = split_flag(raw);
                match flag {
                    "--personal-dir" => {
                        personal_dir = Some(PathBuf::from(next_flag_val(flag, inline, &mut iter)?))
                    }
                    "--profile" => profile = Some(next_flag_val(flag, inline, &mut iter)?),
                    "--category" => {
                        let v = next_flag_val(flag, inline, &mut iter)?;
                        category = v.parse()?;
                    }
                    "--rate" => {
                        let v = next_flag_val(flag, inline, &mut iter)?;
                        rate = v.parse()?;
                    }
                    "--count" => {
                        let v = next_flag_val(flag, inline, &mut iter)?;
                        count = v
                            .parse()
                            .map_err(|_| format!("--count: invalid value '{v}'"))?;
                    }
                    "--save" => save = true,
                    "--json" => json = true,
                    other => return Err(format!("unknown argument '{other}'")),
                }
            }
            if save && profile.is_none() {
                return Err("personal bank-generate --save needs --profile <id>".into());
            }
            Ok(Some(PersonalCmd::BankGenerate {
                personal_dir,
                profile,
                category,
                rate,
                count: count.clamp(1, 5_000),
                save,
                json,
            }))
        }
        "snapshot" => {
            let mut personal_dir = None;
            let mut profile = None;
            let mut snapshot_id = None;
            let mut portable_out = None;
            let mut json = false;
            while let Some(raw) = iter.next() {
                if raw == "--help" || raw == "-h" {
                    return Ok(None);
                }
                let (flag, inline) = split_flag(raw);
                match flag {
                    "--personal-dir" => {
                        personal_dir = Some(PathBuf::from(next_flag_val(flag, inline, &mut iter)?))
                    }
                    "--profile" => profile = Some(next_flag_val(flag, inline, &mut iter)?),
                    "--id" => snapshot_id = Some(next_flag_val(flag, inline, &mut iter)?),
                    "--portable-out" => portable_out = Some(PathBuf::from(next_flag_val(flag, inline, &mut iter)?)),
                    "--json" => json = true,
                    other => return Err(format!("unknown argument '{other}'")),
                }
            }
            let profile = profile.ok_or("personal snapshot needs --profile <id>")?;
            Ok(Some(PersonalCmd::Snapshot {
                personal_dir,
                profile,
                snapshot_id,
                portable_out,
                json,
            }))
        }
        "evaluate" => {
            let (mut snapshot, mut baseline, mut candidate, mut out) = (None, None, None, None);
            while let Some(raw) = iter.next() {
                if raw == "--help" || raw == "-h" { return Ok(None); }
                let (flag, inline) = split_flag(raw);
                let target = match flag {
                    "--snapshot" => &mut snapshot,
                    "--baseline" => &mut baseline,
                    "--candidate" => &mut candidate,
                    "--out" => &mut out,
                    _ => return Err(format!("unknown evaluation argument '{flag}'")),
                };
                if target.is_some() { return Err(format!("duplicate evaluation argument '{flag}'")); }
                *target = Some(PathBuf::from(next_flag_val(flag, inline, &mut iter)?));
            }
            Ok(Some(PersonalCmd::Evaluate {
                snapshot: snapshot.ok_or("evaluate requires --snapshot")?,
                baseline: baseline.ok_or("evaluate requires --baseline")?,
                candidate,
                out: out.ok_or("evaluate requires --out (fresh private directory)")?,
            }))
        }
        "snapshot-verify" | "snapshot-import" => {
            let mut dir = None;
            let mut out = None;
            while let Some(raw) = iter.next() {
                if raw == "--help" || raw == "-h" { return Ok(None); }
                let (flag, inline) = split_flag(raw);
                match flag {
                    "--out" if sub == "snapshot-import" => out = Some(PathBuf::from(next_flag_val(flag, inline, &mut iter)?)),
                    f if f.starts_with('-') => return Err(format!("unknown argument '{f}'")),
                    _ if dir.is_none() => dir = Some(PathBuf::from(raw)),
                    _ => return Err("expected exactly one snapshot directory".into()),
                }
            }
            let dir = dir.ok_or("snapshot directory is required")?;
            if sub == "snapshot-import" {
                Ok(Some(PersonalCmd::SnapshotImport { dir, out: out.ok_or("snapshot-import needs --out FRESH_DIR")? }))
            } else {
                Ok(Some(PersonalCmd::SnapshotVerify { dir }))
            }
        }
        "live-status" => {
            let mut personal_dir = None;
            let mut profile = None;
            let mut json = false;
            while let Some(raw) = iter.next() {
                if raw == "--help" || raw == "-h" {
                    return Ok(None);
                }
                let (flag, inline) = split_flag(raw);
                match flag {
                    "--personal-dir" => {
                        personal_dir = Some(PathBuf::from(next_flag_val(flag, inline, &mut iter)?))
                    }
                    "--profile" => profile = Some(next_flag_val(flag, inline, &mut iter)?),
                    "--json" => json = true,
                    other => return Err(format!("unknown argument '{other}'")),
                }
            }
            let profile = profile.ok_or("personal live-status needs --profile <id>")?;
            Ok(Some(PersonalCmd::LiveStatus {
                personal_dir,
                profile,
                json,
            }))
        }
        "live-reconcile" => {
            let mut personal_dir = None;
            let mut profile = None;
            let mut teacher_min_mean = None;
            let mut teacher_min_token = None;
            let mut required_teachers = None;
            let mut dry_run = false;
            let mut json = false;
            while let Some(raw) = iter.next() {
                if raw == "--help" || raw == "-h" {
                    return Ok(None);
                }
                let (flag, inline) = split_flag(raw);
                match flag {
                    "--personal-dir" => {
                        personal_dir = Some(PathBuf::from(next_flag_val(flag, inline, &mut iter)?))
                    }
                    "--profile" => profile = Some(next_flag_val(flag, inline, &mut iter)?),
                    "--teacher-min-mean" => {
                        let v = next_flag_val(flag, inline, &mut iter)?;
                        teacher_min_mean = Some(
                            v.parse::<f32>()
                                .map_err(|_| format!("--teacher-min-mean: invalid value '{v}'"))?,
                        );
                    }
                    "--teacher-min-token" => {
                        let v = next_flag_val(flag, inline, &mut iter)?;
                        teacher_min_token = Some(
                            v.parse::<f32>()
                                .map_err(|_| format!("--teacher-min-token: invalid value '{v}'"))?,
                        );
                    }
                    "--required-teachers" => {
                        let v = next_flag_val(flag, inline, &mut iter)?;
                        required_teachers = Some(
                            v.parse::<usize>()
                                .map_err(|_| format!("--required-teachers: invalid value '{v}'"))?,
                        );
                    }
                    "--dry-run" => dry_run = true,
                    "--json" => json = true,
                    other => return Err(format!("unknown argument '{other}'")),
                }
            }
            let profile = profile.ok_or("personal live-reconcile needs --profile <id>")?;
            Ok(Some(PersonalCmd::LiveReconcile {
                personal_dir,
                profile,
                teacher_min_mean,
                teacher_min_token,
                required_teachers,
                dry_run,
                json,
            }))
        }
        other => Err(format!(
            "unknown personal subcommand '{other}'; expected profiles|live-status|live-reconcile|bank-import|bank-generate|snapshot|snapshot-verify|snapshot-import|evaluate|model-activate|model-deactivate"
        )),
    }
}

fn store_for(dir: Option<&PathBuf>) -> ProfileStore {
    match dir {
        Some(p) => ProfileStore::new(p),
        None => ProfileStore::new(ProfileStore::default_root()),
    }
}

pub fn run(cmd: &PersonalCmd) -> Result<(), String> {
    match cmd {
        PersonalCmd::Model(command) => models::run(command),
        PersonalCmd::Evaluate {
            snapshot,
            baseline,
            candidate,
            out,
        } => crate::personal_eval::run(&crate::personal_eval::EvalArgs {
            snapshot: snapshot.clone(),
            baseline: baseline.clone(),
            candidate: candidate.clone(),
            out: out.clone(),
        }),
        PersonalCmd::Profiles { personal_dir, json } => {
            profiles::show(&store_for(personal_dir.as_ref()), *json)
        }
        PersonalCmd::LiveStatus {
            personal_dir,
            profile,
            json,
        } => live::show_status(&store_for(personal_dir.as_ref()), profile, *json),
        PersonalCmd::LiveReconcile {
            personal_dir,
            profile,
            teacher_min_mean,
            teacher_min_token,
            required_teachers,
            dry_run,
            json,
        } => live::reconcile(
            &store_for(personal_dir.as_ref()),
            profile,
            *teacher_min_mean,
            *teacher_min_token,
            *required_teachers,
            *dry_run,
            *json,
        ),
        PersonalCmd::BankImport {
            personal_dir,
            profile,
            paths,
            max_sentences,
            jsonl,
        } => {
            let store = store_for(personal_dir.as_ref());
            let dir = store.profile_dir(profile).map_err(|e| e.to_string())?;
            if !dir.join("profile.json").is_file() {
                return Err(format!(
                    "profile '{profile}' not found in {}",
                    store.root().display()
                ));
            }
            let bank_path = dir.join("personal_bank.jsonl");
            // The same exclusive lease as capture/export prevents interleaved writers.
            let ledger = ProfileLedger::open(&dir).map_err(|e| e.to_string())?;
            let mut seen = BTreeSet::new();
            let mut ids = BTreeSet::new();
            let mut texts = BTreeSet::new();
            for capture in ledger.capture_history().map_err(|e| e.to_string())? {
                ids.insert(capture.prompt_id);
                texts.insert(ultra_personal::normalise_text(&capture.spoken_text));
                seen.extend(ultra_personal::text::word_six_grams(&capture.spoken_text));
            }
            for item in ultra_personal::builtin_starter_prompts() {
                ids.insert(item.id);
                texts.insert(ultra_personal::normalise_text(&item.spoken_text));
                seen.extend(ultra_personal::text::word_six_grams(&item.spoken_text));
            }
            let (mut content, existing) = bank::read_existing(&bank_path)?;
            for item in existing {
                ids.insert(item.id);
                texts.insert(ultra_personal::normalise_text(&item.spoken_text));
                seen.extend(ultra_personal::text::word_six_grams(&item.spoken_text));
            }
            if !content.is_empty() && !content.ends_with('\n') {
                content.push('\n');
            }
            let mut imported = 0usize;

            for path in paths {
                if imported >= *max_sentences {
                    break;
                }
                let rem = max_sentences.saturating_sub(imported);
                let items = if *jsonl
                    || path
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"))
                {
                    if !fs::symlink_metadata(path)
                        .map_err(|error| format!("{}: {error}", path.display()))?
                        .is_file()
                    {
                        return Err(format!(
                            "{}: import bank must be a regular file",
                            path.display()
                        ));
                    }
                    load_personal_bank_jsonl_verified(path)
                        .map_err(|error| format!("{}: {error}", path.display()))?
                        .into_iter()
                        .take(rem)
                        .collect()
                } else {
                    let tag = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("local_text");
                    import_text_file(path, tag, &mut seen, rem)
                        .map_err(|e| format!("{}: {e}", path.display()))?
                };
                for item in items {
                    if !ids.insert(item.id.clone())
                        || !texts.insert(ultra_personal::normalise_text(&item.spoken_text))
                    {
                        continue;
                    }
                    let line = serde_json::to_string(&item).map_err(|e| e.to_string())?;
                    content.push_str(&line);
                    content.push('\n');
                    imported += 1;
                }
            }
            ultra_personal::storage::atomic_replace(&bank_path, content.as_bytes())
                .map_err(|e| e.to_string())?;
            println!(
                "Imported {} Tier-3 personal prompts into {}",
                imported,
                bank_path.display()
            );
            Ok(())
        }
        PersonalCmd::BankGenerate {
            personal_dir,
            profile,
            category,
            rate,
            count,
            save,
            json,
        } => bank::generate(
            &store_for(personal_dir.as_ref()),
            profile.as_deref(),
            *category,
            *rate,
            *count,
            *save,
            *json,
        ),
        PersonalCmd::Snapshot {
            personal_dir,
            profile,
            snapshot_id,
            portable_out,
            json,
        } => {
            let store = store_for(personal_dir.as_ref());
            let dir = store.profile_dir(profile).map_err(|e| e.to_string())?;
            if !dir.join("profile.json").is_file() {
                return Err(format!(
                    "profile '{profile}' not found in {}",
                    store.root().display()
                ));
            }
            let ledger = ProfileLedger::open(&dir).map_err(|e| e.to_string())?;
            let snap_id = match snapshot_id {
                Some(id) => id.clone(),
                None => ultra_personal::storage::random_id("snap").map_err(|e| e.to_string())?,
            };
            let summary =
                datasets::export(&ledger, &store, profile, &snap_id, portable_out.as_deref())?;
            if *json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "Snapshot '{}' retained at {} ({} eligible captures, {:.2} voiced seconds)",
                    summary.snapshot_id,
                    summary.snapshot_dir.display(),
                    summary.total_captures,
                    summary.total_voiced_sec
                );
            }
            Ok(())
        }
        PersonalCmd::SnapshotVerify { dir } => {
            let summary =
                ultra_personal::verify_portable_snapshot(dir).map_err(|e| e.to_string())?;
            println!(
                "Verified snapshot '{}' ({} captures)",
                summary.snapshot_id, summary.total_captures
            );
            Ok(())
        }
        PersonalCmd::SnapshotImport { dir, out } => {
            let summary =
                ultra_personal::import_portable_snapshot(dir, out).map_err(|e| e.to_string())?;
            println!(
                "Imported verified snapshot '{}' to {} ({} captures)",
                summary.snapshot_id,
                out.display(),
                summary.total_captures
            );
            Ok(())
        }
    }
}

#[cfg(test)]
#[path = "personal_tests.rs"]
mod tests;
