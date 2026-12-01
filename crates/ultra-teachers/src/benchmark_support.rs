//! Private reports and conservative split/dependence checks for teacher diagnostics.
use crate::benchmark::BenchmarkSplit;
use crate::TeacherError;
use std::collections::BTreeMap;
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use ultra_personal::{CaptureRecord, DataSplit};

pub(super) fn write_reports(
    profile: &Path,
    split: &str,
    time: u64,
    json: &[u8],
    md: &str,
) -> Result<(PathBuf, PathBuf), TeacherError> {
    let dir = profile.join("teacher_reports");
    if let Ok(meta) = fs::symlink_metadata(&dir) {
        if !meta.is_dir() || meta.file_type().is_symlink() {
            return Err(TeacherError::Config(
                "teacher_reports must be a regular private directory".into(),
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if meta.permissions().mode() & 0o077 != 0 {
                return Err(TeacherError::Config(
                    "teacher_reports must be private (0700)".into(),
                ));
            }
        }
    } else {
        let mut builder = DirBuilder::new();
        #[cfg(unix)]
        builder.mode(0o700);
        builder.create(&dir)?;
    }
    let stem = format!("personal_wer_{split}_{time}");
    let json_path = dir.join(format!("{stem}.json"));
    let md_path = dir.join(format!("{stem}.md"));
    if json_path.try_exists()? || md_path.try_exists()? {
        return Err(TeacherError::Config(
            "benchmark report destination already exists; no overwrite".into(),
        ));
    }
    for (path, bytes) in [(&json_path, json), (&md_path, md.as_bytes())] {
        let mut options = OpenOptions::new();
        options.create_new(true).write(true);
        #[cfg(unix)]
        options.mode(0o600);
        let mut file = options.open(path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    fs::File::open(&dir)?.sync_all()?;
    Ok((md_path, json_path))
}

pub(super) fn validate_overlap(
    caps: &[CaptureRecord],
    split: BenchmarkSplit,
) -> Result<(), TeacherError> {
    if matches!(split, BenchmarkSplit::All) {
        return Ok(());
    }
    let train: Vec<_> = caps
        .iter()
        .filter(|c| c.split == DataSplit::Train)
        .collect();
    for cap in caps.iter().filter(|c| split.matches(c.split)) {
        let text = ultra_eval::normalise::normalise_words(&cap.spoken_text);
        if train.iter().any(|t| {
            t.audio_sha256 == cap.audio_sha256
                || t.family_id == cap.family_id
                || ultra_eval::normalise::normalise_words(&t.spoken_text) == text
        }) {
            return Err(TeacherError::Config(
                "training/heldout overlap in PCM, family or normalized prompt; benchmark refused"
                    .into(),
            ));
        }
    }
    Ok(())
}

pub(super) fn cluster_ids(caps: &[CaptureRecord]) -> Vec<String> {
    let mut parents: Vec<usize> = (0..caps.len()).collect();
    fn root(parents: &[usize], mut i: usize) -> usize {
        while parents[i] != i {
            i = parents[i];
        }
        i
    }
    let mut seen = BTreeMap::new();
    for (i, cap) in caps.iter().enumerate() {
        for key in [
            format!("s:{}", cap.session_id),
            format!("f:{}", cap.family_id),
        ] {
            if let Some(&j) = seen.get(&key) {
                let a = root(&parents, i);
                let b = root(&parents, j);
                parents[a] = b;
            } else {
                seen.insert(key, i);
            }
        }
    }
    (0..caps.len())
        .map(|i| format!("component:{}", root(&parents, i)))
        .collect()
}

#[cfg(test)]
#[path = "benchmark_support_tests.rs"]
mod tests;
