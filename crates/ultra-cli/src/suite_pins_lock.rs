//! Candidate lockfile and manifest SHA-256 verification for `ultra bench-suite`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::{CandidateKind, ResolvedCandidate};
use crate::suite_manifest::sha256_file;
use crate::CliError;

#[derive(Debug, Default, Clone)]
struct LockEntry {
    candidate_id: String,
    status: String,
    manifest: Option<String>,
    manifest_sha256: Option<String>,
    inline_hashes: BTreeMap<String, String>,
}

fn strip_yaml_comment(s: &str) -> &str {
    s.split('#')
        .next()
        .unwrap_or("")
        .trim()
        .trim_matches('"')
        .trim_matches('\'')
}

fn insert_known_sha_key(map: &mut BTreeMap<String, String>, key: &str, val: &str) -> bool {
    if val.len() != 64 {
        return false;
    }
    let mapped = match key {
        "arch_sha256" => "arch.json",
        "weights_int8_sha256" => "weights.int8.safetensors",
        "weights_sha256" => "weights.safetensors",
        "binary_sha256" | "runtime_binary_sha256" => "nemo-speech",
        _ => return false,
    };
    map.insert(mapped.into(), val.to_owned());
    true
}

fn parse_candidates_lock(raw: &str) -> Vec<LockEntry> {
    let mut entries = Vec::new();
    let mut cur: Option<LockEntry> = None;
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some(rest) = t.strip_prefix("- candidate_id:") {
            if let Some(e) = cur.take() {
                entries.push(e);
            }
            cur = Some(LockEntry {
                candidate_id: strip_yaml_comment(rest).to_owned(),
                ..LockEntry::default()
            });
            continue;
        }
        if t.starts_with("- note:") {
            if let Some(e) = cur.take() {
                entries.push(e);
            }
            continue;
        }
        let Some(ref mut e) = cur else { continue };
        if let Some((k, v)) = t.split_once(':') {
            let (key, val) = (k.trim(), strip_yaml_comment(v));
            match key {
                "status" => e.status = val.to_owned(),
                "manifest" => e.manifest = Some(val.to_owned()),
                "manifest_sha256" => e.manifest_sha256 = Some(val.to_owned()),
                _ if insert_known_sha_key(&mut e.inline_hashes, key, val) => {}
                _ if key.ends_with("_sha256") && val.len() == 64 => {
                    e.inline_hashes.insert(key.to_owned(), val.to_owned());
                }
                _ => {}
            }
        }
    }
    if let Some(e) = cur {
        entries.push(e);
    }
    entries
}

/// Parse one or more `---`-separated candidate YAML manifests into per-doc artifact sha maps.
fn parse_manifest_yaml_hashes(raw: &str) -> Vec<BTreeMap<String, String>> {
    let mut docs = Vec::new();
    for doc in raw.split("\n---") {
        let mut map = BTreeMap::new();
        let (mut cur_artifact, mut cur_tokenizer, mut in_artifacts) = (None, None, false);
        for line in doc.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if in_artifacts && (line.len() - line.trim_start().len()) <= 2 {
                in_artifacts = false;
            }
            if trimmed == "artifacts:" {
                in_artifacts = true;
                continue;
            }
            let Some((k, v)) = trimmed.split_once(':') else {
                continue;
            };
            let (key, val) = (k.trim(), strip_yaml_comment(v));
            if in_artifacts && val.len() == 64 {
                map.insert(key.to_owned(), val.to_owned());
                continue;
            }
            match key {
                "artifact" => cur_artifact = Some(val.to_owned()),
                "artifact_sha256" => {
                    if let Some(n) = cur_artifact.as_ref() {
                        map.insert(n.clone(), val.to_owned());
                    }
                }
                "tokenizer" => cur_tokenizer = Some(val.to_owned()),
                "tokenizer_sha256" => {
                    if let Some(n) = cur_tokenizer.as_ref() {
                        map.insert(n.clone(), val.to_owned());
                    }
                }
                "manifest_sha256" if val.len() == 64 => {
                    map.insert("manifest.json".into(), val.to_owned());
                }
                _ => {
                    insert_known_sha_key(&mut map, key, val);
                }
            }
        }
        if !map.is_empty() {
            docs.push(map);
        }
    }
    docs
}

fn entry_status_allowed_for_qualified(status: &str) -> bool {
    let up = status.trim().to_ascii_uppercase();
    !up.is_empty()
        && !up.starts_with("TRAINING")
        && up != "RESEARCH_UNQUALIFIED"
        && up != "UNPINNED"
}

type PinnedHashSet = (String, BTreeMap<String, String>);

fn build_pinned_hash_sets(
    lock_path: &Path,
    repo_root: &Path,
) -> Result<Vec<PinnedHashSet>, CliError> {
    let raw = std::fs::read_to_string(lock_path).map_err(|e| {
        CliError::Config(format!(
            "--qualified requires `{}` to verify pinned candidate identities: {e}",
            lock_path.display()
        ))
    })?;
    let mut out = Vec::new();
    for entry in parse_candidates_lock(&raw) {
        if !entry_status_allowed_for_qualified(&entry.status) {
            continue;
        }
        if let Some(ref mf) = entry.manifest {
            let mf_path = if Path::new(mf).is_absolute() {
                PathBuf::from(mf)
            } else {
                repo_root.join(mf)
            };
            let want = entry.manifest_sha256.as_deref().ok_or_else(|| {
                CliError::Config(format!(
                    "CANDIDATES.lock entry `{}` has manifest `{mf}` without manifest_sha256",
                    entry.candidate_id
                ))
            })?;
            let got = sha256_file(&mf_path)?;
            if !got.eq_ignore_ascii_case(want) {
                return Err(CliError::Config(format!(
                    "CANDIDATES.lock manifest pin mismatch for `{mf}`: expected {want}, got {got}"
                )));
            }
            let yaml_raw = std::fs::read_to_string(&mf_path)?;
            for mut doc_map in parse_manifest_yaml_hashes(&yaml_raw) {
                for (k, v) in &entry.inline_hashes {
                    doc_map.entry(k.clone()).or_insert_with(|| v.clone());
                }
                out.push((entry.candidate_id.clone(), doc_map));
            }
        } else {
            let mut map = entry.inline_hashes.clone();
            if let Some(ref ms) = entry.manifest_sha256.filter(|s| s.len() == 64) {
                map.insert("manifest.json".into(), ms.clone());
            }
            if !map.is_empty() {
                out.push((entry.candidate_id.clone(), map));
            }
        }
    }
    Ok(out)
}

/// Verify (`B4`, `FREEZE.md §3`) that every requested candidate in `resolved`:
/// 1. If `ultra-engine` INT8, uses a prepared `weights.int8.safetensors` artifact (never runtime
///    weight quantization);
/// 2. Has a matching pinned (non-training, non-research-unqualified) entry in `CANDIDATES.lock`;
/// 3. Has EVERY actually loaded artifact SHA-256 equal to the pinned hash in `CANDIDATES.lock`
///    (and its referenced YAML manifest, if any).
pub fn verify_loaded_candidates_against_lock(
    lock_path: &Path,
    repo_root: &Path,
    resolved: &[ResolvedCandidate],
) -> Result<(), CliError> {
    let pinned_sets = build_pinned_hash_sets(lock_path, repo_root)?;
    if pinned_sets.is_empty() {
        return Err(CliError::Config(format!(
            "no pinned candidate artifact hashes found in `{}` (B4)",
            lock_path.display()
        )));
    }
    for cand in resolved {
        if let CandidateKind::Engine {
            precision,
            prepared_int8,
            ..
        } = &cand.kind
        {
            if precision == "int8" && !prepared_int8 {
                return Err(CliError::Config(format!(
                    "--qualified refuses runtime weight quantisation for engine candidate `{}` (missing weights.int8.safetensors; FREEZE.md §3)",
                    cand.raw_arg
                )));
            }
        }
        if cand.artifacts.is_empty() {
            return Err(CliError::Config(format!(
                "candidate `{}` resolved no verifiable artifacts (B4)",
                cand.raw_arg
            )));
        }
        let matched = pinned_sets.iter().any(|(_id, pin_map)| {
            cand.artifacts.iter().all(|(name, _path, actual_sha)| {
                pin_map
                    .get(name)
                    .is_some_and(|want| want.eq_ignore_ascii_case(actual_sha))
            })
        });
        if !matched {
            let summary: Vec<String> = cand
                .artifacts
                .iter()
                .map(|(n, _, s)| format!("{n}={}", &s[..12]))
                .collect();
            return Err(CliError::Config(format!(
                "--qualified candidate `{}` (canonical `{}`) is not pinned in `{}` or loaded artifact SHA-256 differs [{}] (B4)",
                cand.raw_arg,
                cand.canonical_id,
                lock_path.display(),
                summary.join(", ")
            )));
        }
    }
    Ok(())
}
