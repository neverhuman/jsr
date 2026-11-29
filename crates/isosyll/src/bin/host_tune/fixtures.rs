//! Frozen DEV-selection membership, disjointness, and fixture-integrity checks.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use super::config::Config;
use super::{err, hash_file, read_json, string, Result, ROSTER_HASH};

fn under(root: &Path, relative: &str) -> Result<PathBuf> {
    let path = root.join(relative).canonicalize().map_err(err)?;
    if !path.starts_with(root) {
        return Err(format!("fixture escapes {}: {relative}", root.display()));
    }
    Ok(path)
}

pub(super) struct Fixtures {
    pub(super) pgo: PathBuf,
    pub(super) comparison: PathBuf,
    pub(super) identities: Value,
}

pub(super) fn validate_fixtures(c: &Config) -> Result<Fixtures> {
    let roster_path = c
        .repo
        .join("research/H45_zero_training_wins/prereg/dev_split_v2.json");
    if hash_file(&roster_path)? != ROSTER_HASH {
        return Err("frozen permitted selection roster hash differs".into());
    }
    let roster = read_json(&roster_path)?;
    let mut all_ids = BTreeSet::new();
    let mut all_speakers = BTreeSet::new();
    let mut combined = Vec::new();
    let mut identities = Vec::new();
    for role in ["pgo", "comparison"] {
        let path = c.fixtures.join(format!("{role}.json"));
        let manifest = read_json(&path)?;
        if manifest["schema"] != "isosyll.native-tune-fixtures/v1"
            || manifest["role"] != role
            || manifest["format"] != "s16le"
            || manifest["sample_rate"] != 16000
            || manifest["selection_roster_sha256"] != ROSTER_HASH
        {
            return Err(format!(
                "invalid frozen fixture manifest {}",
                path.display()
            ));
        }
        let files = manifest["files"]
            .as_array()
            .ok_or("missing fixture files")?;
        if files.is_empty() {
            return Err("empty fixture selection".into());
        }
        let mut speakers = BTreeSet::new();
        let mut replay_hash = Sha256::new();
        let mut replay_samples = 0u64;
        for row in files {
            let subset = string(row, "subset")?;
            if !["dev-clean", "dev-other"].contains(&subset) {
                return Err(format!("refusing non-DEV source {subset}"));
            }
            let speaker = row["speaker"]
                .as_u64()
                .ok_or("missing speaker")?
                .to_string();
            let selection = roster["subsets"][subset]["selection"]
                .as_array()
                .ok_or("missing selection roster")?;
            if !selection.iter().any(|v| v.as_str() == Some(&speaker)) {
                return Err(format!(
                    "refusing speaker outside selection half: {speaker}"
                ));
            }
            let uid = string(row, "uid")?;
            if uid.split('-').next() != Some(&speaker) || !all_ids.insert(uid.to_owned()) {
                return Err(format!("duplicate or mismatched fixture ID {uid}"));
            }
            speakers.insert((subset.to_owned(), speaker));
            let file = under(&c.fixtures, string(row, "path")?)?;
            let samples = row["samples"].as_u64().ok_or("missing sample count")?;
            if fs::metadata(&file).map_err(err)?.len()
                != samples.checked_mul(2).ok_or("samples overflow")?
                || hash_file(&file)? != string(row, "sha256")?
            {
                return Err(format!("fixture integrity failed {}", file.display()));
            }
            let data = fs::read(&file).map_err(err)?;
            replay_hash.update(&data);
            replay_hash.update([0u8; 32000]);
            replay_samples = replay_samples
                .checked_add(samples)
                .and_then(|s| s.checked_add(16000))
                .ok_or("replay sample overflow")?;
        }
        if !all_speakers.is_disjoint(&speakers) {
            return Err("PGO and comparison speakers overlap".into());
        }
        all_speakers.extend(speakers);
        let replay = &manifest["combined_replay"];
        let audio = under(&c.fixtures, string(replay, "path")?)?;
        if hash_file(&audio)? != string(replay, "sha256")?
            || format!("{:x}", replay_hash.finalize()) != string(replay, "sha256")?
            || replay["samples"].as_u64() != Some(replay_samples)
            || fs::metadata(&audio).map_err(err)?.len()
                != replay["samples"]
                    .as_u64()
                    .ok_or("missing combined samples")?
                    .checked_mul(2)
                    .ok_or("sample count overflow")?
        {
            return Err(format!(
                "combined fixture integrity failed {}",
                audio.display()
            ));
        }
        combined.push(audio);
        identities.push(
            json!({"role":role,"manifest":path,"sha256":hash_file(&path)?,"selection":manifest}),
        );
    }
    Ok(Fixtures {
        pgo: combined[0].clone(),
        comparison: combined[1].clone(),
        identities: json!(identities),
    })
}
