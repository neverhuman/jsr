//! Portable, versioned snapshots with strict byte inventory and original ledger provenance.
#![forbid(unsafe_code)]

use crate::bank::DataSplit;
use crate::ledger::{
    read_verified_entries, strict_wav_pcm, CaptureRecord, LedgerError, LedgerPayload,
    ProfileLedger, SnapshotSummary,
};
use crate::rate::RateBucket;
use crate::storage;
use crate::text::sha256_hex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotFile {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotManifest {
    pub version: u32,
    pub snapshot_id: String,
    pub profile_id: String,
    pub ledger_sha256: String,
    pub files: Vec<SnapshotFile>,
}

fn refuse(message: &str) -> LedgerError {
    LedgerError::Integrity(message.into())
}

fn create_fresh(path: &Path) -> Result<(), LedgerError> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if !parent.exists() {
        storage::private_dir(parent)?;
    }
    let name = path
        .file_name()
        .ok_or_else(|| refuse("snapshot destination requires a name"))?;
    let checked = storage::confined_path(parent, Path::new(name))?;
    fs::create_dir(&checked)?;
    storage::private_dir(&checked)?;
    storage::sync_dir(parent)?;
    Ok(())
}

fn put(root: &Path, name: &str, bytes: &[u8]) -> Result<(), LedgerError> {
    let path = storage::confined_path(root, Path::new(name))?;
    if let Some(parent) = path.parent() {
        storage::private_dir(parent)?;
    }
    storage::atomic_write_new(&path, bytes)?;
    Ok(())
}

fn metadata(rec: &CaptureRecord, wav_hash: &str) -> serde_json::Value {
    serde_json::json!({
        "utt_id":rec.utt_id,"session_id":rec.session_id,"profile_id":rec.profile_id,
        "chain_revision_id":rec.chain_revision_id,"attempt_id":rec.attempt_id,
        "prompt_id":rec.prompt_id,"family_id":rec.family_id,"split":rec.split,
        "audio_path":rec.audio_relpath,"audio_sha256":rec.audio_sha256,"wav_sha256":wav_hash,
        "text":rec.spoken_text,"display_text":rec.display_text,"live_hyp":rec.live_hyp,
        "final_hyp":rec.final_hyp,"high_value_error":rec.high_value_error,
        "label_weight":if rec.high_value_error {1.75} else {1.0},"target_rate":rec.target_rate,
        "measured_rate":rec.rate.measured_bucket,"wpm":rec.rate.wpm,
        "syllables_per_sec":rec.rate.syllables_per_sec,"bpe_tokens_per_sec":rec.rate.bpe_tokens_per_sec,
        "voiced_sec":rec.rate.voiced_sec,"total_sec":rec.rate.total_sec,
        "ctc_feasible_25hz":rec.rate.ctc_feasible_25hz,
    })
}

fn collect_files(root: &Path, dir: &Path, out: &mut BTreeSet<String>) -> Result<(), LedgerError> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        if ty.is_symlink() || (!ty.is_dir() && !ty.is_file()) {
            return Err(refuse("snapshot contains symlink or special file"));
        }
        if ty.is_dir() {
            collect_files(root, &entry.path(), out)?;
        } else {
            let path = entry.path();
            let relative = path
                .strip_prefix(root)
                .map_err(|_| refuse("snapshot path escape"))?;
            let name = relative
                .to_str()
                .ok_or_else(|| refuse("non-UTF8 snapshot path"))?
                .to_owned();
            storage::confined_path(root, relative)?;
            out.insert(name);
        }
    }
    Ok(())
}

impl ProfileLedger {
    /// Create a fresh portable directory. Manifest publication is the final completeness acknowledgment.
    pub fn export_portable_snapshot(
        &self,
        snapshot_id: &str,
        out: &Path,
    ) -> Result<SnapshotSummary, LedgerError> {
        if !storage::safe_name(snapshot_id) {
            return Err(refuse("invalid snapshot identifier"));
        }
        self.ensure_certain()?;
        let materialized = self.materialize()?;
        let entries = read_verified_entries(self.ledger_path(), Some(self.profile_dir()))?;
        let ledger = if self.ledger_path().exists() {
            fs::read(self.ledger_path())?
        } else {
            Vec::new()
        };
        let mut profile_id = String::new();
        if self.profile_dir().join("profile.json").exists() {
            let p: crate::profile::ProfileRecord =
                serde_json::from_slice(&fs::read(self.profile_dir().join("profile.json"))?)?;
            profile_id = p.profile_id;
        }
        if profile_id.is_empty() {
            profile_id = materialized
                .captures
                .first()
                .map(|r| r.profile_id.clone())
                .ok_or_else(|| refuse("cannot export an empty profile without profile metadata"))?;
        }
        create_fresh(out)?;
        put(out, "ledger.jsonl", &ledger)?;
        if self.profile_dir().join("profile.json").exists() {
            put(
                out,
                "profile.json",
                &fs::read(self.profile_dir().join("profile.json"))?,
            )?;
        }
        let mut wav_hashes = BTreeMap::new();
        for entry in entries {
            if let LedgerPayload::CaptureCommit(rec) = entry.payload {
                let audio = fs::read(storage::confined_path(
                    self.profile_dir(),
                    Path::new(&rec.audio_relpath),
                )?)?;
                wav_hashes.insert(rec.utt_id.clone(), sha256_hex(&audio));
                put(out, &rec.audio_relpath, &audio)?;
            }
        }
        let mut meta = String::new();
        let mut tables: BTreeMap<&str, String> = [
            "train.tsv",
            "dev_all.tsv",
            "dev_normal.tsv",
            "dev_fast.tsv",
            "dev_turbo.tsv",
            "seal.tsv",
        ]
        .into_iter()
        .map(|k| (k, String::new()))
        .collect();
        let mut counts_by_split = BTreeMap::new();
        let mut counts_by_rate = BTreeMap::new();
        let mut total_voiced_sec = 0.0;
        for rec in materialized.captures.iter().filter(|r| !r.acoustic_drift) {
            let hash = wav_hashes
                .get(&rec.utt_id)
                .ok_or_else(|| refuse("missing capture WAV"))?;
            meta.push_str(&serde_json::to_string(&metadata(rec, hash))?);
            meta.push('\n');
            let line = format!(
                "{}\t{}\t{}\t{}\n",
                rec.utt_id,
                rec.audio_relpath,
                rec.spoken_text.replace(['\t', '\n'], " "),
                rec.rate.measured_bucket.as_str()
            );
            let table = match rec.split {
                DataSplit::Train => "train.tsv",
                DataSplit::Dev => "dev_all.tsv",
                DataSplit::Seal => "seal.tsv",
            };
            tables.get_mut(table).expect("table").push_str(&line);
            if rec.split == DataSplit::Dev {
                let table = match rec.rate.measured_bucket {
                    RateBucket::Fast => "dev_fast.tsv",
                    RateBucket::Turbo => "dev_turbo.tsv",
                    _ => "dev_normal.tsv",
                };
                tables.get_mut(table).expect("rate table").push_str(&line);
            }
            *counts_by_split.entry(rec.split).or_insert(0) += 1;
            *counts_by_rate.entry(rec.rate.measured_bucket).or_insert(0) += 1;
            total_voiced_sec += f64::from(rec.rate.voiced_sec);
        }
        put(out, "meta.jsonl", meta.as_bytes())?;
        for (name, body) in tables {
            put(out, name, body.as_bytes())?;
        }
        let summary = SnapshotSummary {
            snapshot_id: snapshot_id.into(),
            snapshot_dir: out.into(),
            total_captures: counts_by_split.values().sum(),
            total_voiced_sec,
            counts_by_split,
            counts_by_rate,
        };
        put(out, "summary.json", &serde_json::to_vec_pretty(&summary)?)?;
        let mut inventory = BTreeSet::new();
        collect_files(out, out, &mut inventory)?;
        let mut files = Vec::new();
        for path in inventory {
            let bytes = fs::read(storage::confined_path(out, Path::new(&path))?)?;
            files.push(SnapshotFile {
                path,
                sha256: sha256_hex(&bytes),
                bytes: bytes.len() as u64,
            });
        }
        let manifest = SnapshotManifest {
            version: 1,
            snapshot_id: snapshot_id.into(),
            profile_id,
            ledger_sha256: sha256_hex(&ledger),
            files,
        };
        put(out, "MANIFEST.json", &serde_json::to_vec_pretty(&manifest)?)?;
        verify_portable_snapshot(out)
    }
}

/// Verify every file, WAV/PCM hash, metadata row and original ledger association before use.
pub fn verify_portable_snapshot(root: &Path) -> Result<SnapshotSummary, LedgerError> {
    let manifest_path = storage::confined_path(root, Path::new("MANIFEST.json"))?;
    let manifest: SnapshotManifest = serde_json::from_slice(&fs::read(manifest_path)?)?;
    if manifest.version != 1
        || !storage::safe_name(&manifest.snapshot_id)
        || !storage::safe_name(&manifest.profile_id)
    {
        return Err(refuse("unsupported snapshot manifest or identity"));
    }
    let mut declared = BTreeSet::new();
    for file in &manifest.files {
        if file.path == "MANIFEST.json" || !declared.insert(file.path.clone()) {
            return Err(refuse("duplicate manifest file"));
        }
        let bytes = fs::read(storage::confined_path(root, Path::new(&file.path))?)?;
        if bytes.len() as u64 != file.bytes || sha256_hex(&bytes) != file.sha256 {
            return Err(refuse("snapshot file hash/size mismatch"));
        }
    }
    let mut actual = BTreeSet::new();
    collect_files(root, root, &mut actual)?;
    actual.remove("MANIFEST.json");
    if actual != declared {
        return Err(refuse("snapshot has missing or undeclared files"));
    }
    for name in [
        "ledger.jsonl",
        "meta.jsonl",
        "summary.json",
        "train.tsv",
        "dev_all.tsv",
        "dev_normal.tsv",
        "dev_fast.tsv",
        "dev_turbo.tsv",
        "seal.tsv",
    ] {
        if !declared.contains(name) {
            return Err(refuse("snapshot is missing required metadata"));
        }
    }
    if sha256_hex(&fs::read(root.join("ledger.jsonl"))?) != manifest.ledger_sha256 {
        return Err(refuse("ledger manifest mismatch"));
    }
    let entries = read_verified_entries(&root.join("ledger.jsonl"), Some(root))?;
    let mut records = BTreeMap::new();
    let mut undone = BTreeSet::new();
    for entry in entries {
        match entry.payload {
            LedgerPayload::CaptureCommit(rec) => {
                if rec.profile_id != manifest.profile_id {
                    return Err(refuse("snapshot profile mismatch"));
                }
                records.insert(rec.utt_id.clone(), rec);
            }
            LedgerPayload::Undo { target_utt_id, .. } => {
                undone.insert(target_utt_id);
            }
            _ => {}
        }
    }
    let mut tables: BTreeMap<&str, String> = [
        "train.tsv",
        "dev_all.tsv",
        "dev_normal.tsv",
        "dev_fast.tsv",
        "dev_turbo.tsv",
        "seal.tsv",
    ]
    .into_iter()
    .map(|k| (k, String::new()))
    .collect();
    let mut seen = BTreeSet::new();
    let mut counts_by_split = BTreeMap::new();
    let mut counts_by_rate = BTreeMap::new();
    let mut voiced = 0.0;
    let meta = fs::read_to_string(root.join("meta.jsonl"))?;
    if !meta.is_empty() && !meta.ends_with('\n') {
        return Err(refuse("partial snapshot metadata"));
    }
    for line in meta.lines() {
        let row: serde_json::Value = serde_json::from_str(line)?;
        let id = row["utt_id"]
            .as_str()
            .ok_or_else(|| refuse("missing utterance identity"))?;
        if !seen.insert(id.to_owned()) || undone.contains(id) {
            return Err(refuse("duplicate or withdrawn metadata identity"));
        }
        let rec = records
            .get(id)
            .ok_or_else(|| refuse("metadata lacks ledger provenance"))?;
        if rec.acoustic_drift {
            return Err(refuse("drifted capture admitted"));
        }
        let audio = fs::read(storage::confined_path(root, Path::new(&rec.audio_relpath))?)?;
        if sha256_hex(&strict_wav_pcm(&audio)?) != rec.audio_sha256
            || row != metadata(rec, &sha256_hex(&audio))
        {
            return Err(refuse("metadata/PCM association mismatch"));
        }
        let tsv = format!(
            "{}\t{}\t{}\t{}\n",
            rec.utt_id,
            rec.audio_relpath,
            rec.spoken_text.replace(['\t', '\n'], " "),
            rec.rate.measured_bucket.as_str()
        );
        let table = match rec.split {
            DataSplit::Train => "train.tsv",
            DataSplit::Dev => "dev_all.tsv",
            DataSplit::Seal => "seal.tsv",
        };
        tables.get_mut(table).expect("table").push_str(&tsv);
        if rec.split == DataSplit::Dev {
            let table = match rec.rate.measured_bucket {
                RateBucket::Fast => "dev_fast.tsv",
                RateBucket::Turbo => "dev_turbo.tsv",
                _ => "dev_normal.tsv",
            };
            tables.get_mut(table).expect("rate table").push_str(&tsv);
        }
        *counts_by_split.entry(rec.split).or_insert(0) += 1;
        *counts_by_rate.entry(rec.rate.measured_bucket).or_insert(0) += 1;
        voiced += f64::from(rec.rate.voiced_sec);
    }
    let expected: BTreeSet<String> = records
        .values()
        .filter(|r| !r.acoustic_drift && !undone.contains(&r.utt_id))
        .map(|r| r.utt_id.clone())
        .collect();
    if expected != seen {
        return Err(refuse("missing active capture metadata"));
    }
    for (name, table) in tables {
        if fs::read_to_string(root.join(name))? != table {
            return Err(refuse("snapshot TSV differs from ledger metadata"));
        }
    }
    let allowed_audio: BTreeSet<String> =
        records.values().map(|r| r.audio_relpath.clone()).collect();
    for name in &declared {
        if !allowed_audio.contains(name)
            && ![
                "ledger.jsonl",
                "profile.json",
                "meta.jsonl",
                "summary.json",
                "train.tsv",
                "dev_all.tsv",
                "dev_normal.tsv",
                "dev_fast.tsv",
                "dev_turbo.tsv",
                "seal.tsv",
            ]
            .contains(&name.as_str())
        {
            return Err(refuse("snapshot file lacks declared provenance"));
        }
    }
    let mut summary: SnapshotSummary =
        serde_json::from_slice(&fs::read(root.join("summary.json"))?)?;
    if summary.snapshot_id != manifest.snapshot_id
        || summary.total_captures != seen.len()
        || summary.counts_by_split != counts_by_split
        || summary.counts_by_rate != counts_by_rate
        || (summary.total_voiced_sec - voiced).abs() > 1e-6
    {
        return Err(refuse("snapshot summary differs from ledger"));
    }
    summary.snapshot_dir = root.into();
    Ok(summary)
}

/// Copy a verified snapshot to a destination that does not already exist; preserve original bytes.
pub fn import_portable_snapshot(source: &Path, out: &Path) -> Result<SnapshotSummary, LedgerError> {
    verify_portable_snapshot(source)?;
    let source_absolute = source.canonicalize()?;
    let mut ancestor = if out.is_absolute() {
        out.to_path_buf()
    } else {
        std::env::current_dir()?.join(out)
    };
    while !ancestor.exists() {
        ancestor = ancestor
            .parent()
            .ok_or_else(|| refuse("missing import destination parent"))?
            .to_path_buf();
    }
    if ancestor.canonicalize()?.starts_with(&source_absolute) {
        return Err(refuse(
            "snapshot import destination must be outside source snapshot",
        ));
    }
    create_fresh(out)?;
    let manifest: SnapshotManifest =
        serde_json::from_slice(&fs::read(source.join("MANIFEST.json"))?)?;
    for file in &manifest.files {
        put(
            out,
            &file.path,
            &fs::read(storage::confined_path(source, Path::new(&file.path))?)?,
        )?;
    }
    put(
        out,
        "MANIFEST.json",
        &fs::read(source.join("MANIFEST.json"))?,
    )?;
    verify_portable_snapshot(out)
}
