//! `isosyll personal` CLI commands: mic-locked profile inspection, Tier-3 personal text
//! import, and sealed multi-rate training snapshot export.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use ultra_personal::{
    import_text_file, load_personal_bank_jsonl, ProfileLedger, ProfileStore, PromptCategory,
    PromptGenerator, RateBucket,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PersonalCmd {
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
                    "--json" => json = true,
                    other => return Err(format!("unknown argument '{other}'")),
                }
            }
            let profile = profile.ok_or("personal snapshot needs --profile <id>")?;
            Ok(Some(PersonalCmd::Snapshot {
                personal_dir,
                profile,
                snapshot_id,
                json,
            }))
        }
        other => Err(format!(
            "unknown personal subcommand '{other}'; expected profiles|bank-import|bank-generate|snapshot"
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
        PersonalCmd::Profiles { personal_dir, json } => {
            let store = store_for(personal_dir.as_ref());
            let profiles = store.list_profiles().map_err(|e| e.to_string())?;
            if *json {
                let mut rows = Vec::with_capacity(profiles.len());
                for prof in profiles {
                    let dir = store
                        .profile_dir(&prof.profile_id)
                        .map_err(|e| e.to_string())?;
                    let ledger = ProfileLedger::open(&dir).map_err(|e| e.to_string())?;
                    let mat = ledger.materialize().map_err(|e| e.to_string())?;
                    rows.push(serde_json::json!({
                        "profile_id": prof.profile_id,
                        "speaker_id": prof.speaker_id,
                        "device_name": prof.device.device_name,
                        "device_id": prof.device.device_id,
                        "chain_revision_id": prof.chain_revision_id,
                        "total_captures": mat.captures.len(),
                        "total_voiced_sec": mat.total_voiced_sec,
                        "counts_by_rate": mat.counts_by_rate,
                        "active_models": prof.active_models,
                    }));
                }
                println!(
                    "{}",
                    serde_json::to_string_pretty(&rows).map_err(|e| e.to_string())?
                );
                return Ok(());
            }

            if profiles.is_empty() {
                println!(
                    "No personal microphone profiles found in {}.",
                    store.root().display()
                );
                println!("Start rapid-read capture with: isosyll tui --train");
                return Ok(());
            }
            for prof in profiles {
                let dir = store
                    .profile_dir(&prof.profile_id)
                    .map_err(|e| e.to_string())?;
                let ledger = ProfileLedger::open(&dir).map_err(|e| e.to_string())?;
                let mat = ledger.materialize().map_err(|e| e.to_string())?;
                let n_norm = mat
                    .counts_by_rate
                    .get(&RateBucket::Normal)
                    .copied()
                    .unwrap_or(0);
                let n_fast = mat
                    .counts_by_rate
                    .get(&RateBucket::Fast)
                    .copied()
                    .unwrap_or(0);
                let n_turbo = mat
                    .counts_by_rate
                    .get(&RateBucket::Turbo)
                    .copied()
                    .unwrap_or(0);
                println!(
                    "{}\t{}\t({} Hz {}ch)\ttotal={} [norm:{} fast:{} turbo:{}]\t{:.1} min",
                    prof.profile_id,
                    prof.device.device_name,
                    prof.device.sample_rate_hz,
                    prof.device.channels,
                    mat.captures.len(),
                    n_norm,
                    n_fast,
                    n_turbo,
                    mat.total_voiced_sec / 60.0,
                );
            }
            Ok(())
        }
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
            let mut seen = BTreeSet::new();
            let mut imported = 0usize;
            let mut out = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&bank_path)
                .map_err(|e| format!("{}: {e}", bank_path.display()))?;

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
                    load_personal_bank_jsonl(path)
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
                    let line = serde_json::to_string(&item).map_err(|e| e.to_string())?;
                    writeln!(out, "{line}").map_err(|e| e.to_string())?;
                    imported += 1;
                }
            }
            let _ = out.sync_all();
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
        } => {
            let seed = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x51a7_7e01);
            let mut gen = PromptGenerator::new(seed);
            let mut excluded_ids = BTreeSet::new();
            let mut excluded_grams = BTreeSet::new();
            let heat = BTreeMap::new();
            let items = gen.generate_batch(
                *count,
                *category,
                *rate,
                &heat,
                &mut excluded_ids,
                &mut excluded_grams,
            );
            if *save {
                let Some(prof_id) = profile.as_deref() else {
                    return Err("personal bank-generate --save needs --profile <id>".into());
                };
                let store = store_for(personal_dir.as_ref());
                let dir = store.profile_dir(prof_id).map_err(|e| e.to_string())?;
                if !dir.join("profile.json").is_file() {
                    return Err(format!(
                        "profile '{prof_id}' not found in {}",
                        store.root().display()
                    ));
                }
                let bank_path = dir.join("personal_bank.jsonl");
                let mut out = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&bank_path)
                    .map_err(|e| format!("{}: {e}", bank_path.display()))?;
                for item in &items {
                    let line = serde_json::to_string(item).map_err(|e| e.to_string())?;
                    writeln!(out, "{line}").map_err(|e| e.to_string())?;
                }
                let _ = out.sync_all();
                println!(
                    "Saved {} generated [{}] prompts to {}",
                    items.len(),
                    category.display_badge(),
                    bank_path.display()
                );
            } else if *json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&items).map_err(|e| e.to_string())?
                );
            } else {
                for item in &items {
                    println!("{}", item.display_text);
                }
            }
            Ok(())
        }
        PersonalCmd::Snapshot {
            personal_dir,
            profile,
            snapshot_id,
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
                None => {
                    let secs = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    format!("snap_{secs}")
                }
            };
            let summary = ledger
                .export_snapshot(&snap_id)
                .map_err(|e| e.to_string())?;
            let _ = fs::metadata(&summary.snapshot_dir);
            if *json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "Snapshot '{}' exported to {} ({} captures, {:.1} min voiced)",
                    summary.snapshot_id,
                    summary.snapshot_dir.display(),
                    summary.total_captures,
                    summary.total_voiced_sec / 60.0
                );
            }
            Ok(())
        }
    }
}
