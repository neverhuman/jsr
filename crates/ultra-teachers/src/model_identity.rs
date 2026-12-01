//! Verify retained teacher download identities before loading any model weights.
//! This proves consistency with the retained pinned manifest, not upstream authenticity.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::download::DownloadedModelMeta;
use crate::registry::{ArchFamily, TeacherModelSpec};
use crate::TeacherError;

fn refuse(message: impl Into<String>) -> TeacherError {
    TeacherError::Format(format!("retained teacher identity: {}", message.into()))
}

fn digest_valid(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn relative_name(name: &str) -> Result<&Path, TeacherError> {
    if name.is_empty()
        || name
            .split('/')
            .any(|part| part.is_empty() || matches!(part, "." | ".."))
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._-/".contains(&byte))
        || Path::new(name)
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
    {
        return Err(refuse("manifest contains an unsafe relative filename"));
    }
    Ok(Path::new(name))
}

fn root_directory(dir: &Path) -> Result<PathBuf, TeacherError> {
    let root = if dir.is_absolute() {
        dir.to_owned()
    } else {
        std::env::current_dir()?.join(dir)
    };
    if root
        .components()
        .any(|part| matches!(part, Component::ParentDir))
    {
        return Err(refuse("model root contains parent traversal"));
    }
    for ancestor in root.ancestors() {
        let metadata = fs::symlink_metadata(ancestor)?;
        if !metadata.is_dir() || metadata.file_type().is_symlink() {
            return Err(refuse("model root contains a symlink or non-directory"));
        }
    }
    Ok(root)
}

fn regular_file(root: &Path, name: &str) -> Result<PathBuf, TeacherError> {
    let relative = relative_name(name)?;
    let mut path = root.to_owned();
    let count = relative.components().count();
    for (index, part) in relative.components().enumerate() {
        path.push(part.as_os_str());
        let metadata = fs::symlink_metadata(&path)?;
        if metadata.file_type().is_symlink()
            || if index + 1 == count {
                !metadata.is_file()
            } else {
                !metadata.is_dir()
            }
        {
            return Err(refuse(
                "manifest path contains a symlink or non-regular file",
            ));
        }
    }
    Ok(path)
}

fn sha256_file(path: &Path) -> Result<String, TeacherError> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    let mut file = options.open(path)?;
    let opened = file.metadata()?;
    if !opened.is_file() {
        return Err(refuse("hashed model asset is not a regular file"));
    }
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let bytes = file.read(&mut buffer)?;
        if bytes == 0 {
            break;
        }
        digest.update(&buffer[..bytes]);
    }
    let after = fs::symlink_metadata(path)?;
    if after.file_type().is_symlink()
        || !after.is_file()
        || opened.len() != after.len()
        || opened.modified().ok() != after.modified().ok()
    {
        return Err(refuse("model asset changed while hashing"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if opened.dev() != after.dev() || opened.ino() != after.ino() {
            return Err(refuse("model asset was replaced while hashing"));
        }
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn parse_manifest(raw: &[u8]) -> Result<BTreeMap<String, String>, TeacherError> {
    let text = std::str::from_utf8(raw).map_err(|_| refuse("manifest is not UTF-8"))?;
    let mut files = BTreeMap::new();
    for line in text.lines() {
        let (digest, name) = line
            .split_once("  ")
            .ok_or_else(|| refuse("invalid manifest row"))?;
        relative_name(name)?;
        if !digest_valid(digest, 64)
            || matches!(name, "MANIFEST.sha256" | "model_meta.json")
            || files.insert(name.to_owned(), digest.to_owned()).is_some()
        {
            return Err(refuse("invalid, recursive or duplicate manifest identity"));
        }
    }
    if files.is_empty() {
        return Err(refuse("empty model manifest"));
    }
    Ok(files)
}

fn inventory(root: &Path, dir: &Path, files: &mut BTreeSet<String>) -> Result<(), TeacherError> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_symlink() || (!kind.is_file() && !kind.is_dir()) {
            return Err(refuse("model inventory contains a symlink or special file"));
        }
        if kind.is_dir() {
            inventory(root, &entry.path(), files)?;
        } else {
            let path = entry.path();
            let name = path
                .strip_prefix(root)
                .map_err(|_| refuse("model inventory escaped root"))?
                .to_str()
                .ok_or_else(|| refuse("model filename is not UTF-8"))?
                .to_owned();
            relative_name(&name)?;
            files.insert(name);
        }
    }
    Ok(())
}

/// Verify every declared asset against the retained pinned download manifest.
/// No file is rewritten, re-downloaded, re-manifested or promoted on a mismatch.
/// The preferred Whisper tokenizer may be absent only when its supported classic
/// vocab/config alternative is itself present in the verified manifest.
pub fn verify_downloaded_model(
    spec: &TeacherModelSpec,
    dir: &Path,
) -> Result<DownloadedModelMeta, TeacherError> {
    let root = root_directory(dir)?;
    let meta_path = regular_file(&root, "model_meta.json")?;
    let manifest_path = regular_file(&root, "MANIFEST.sha256")?;
    let meta_raw = fs::read(&meta_path)?;
    let manifest_raw = fs::read(&manifest_path)?;
    let meta: DownloadedModelMeta = serde_json::from_slice(&meta_raw)?;
    if meta.alias != spec.alias
        || meta.repo_id != spec.repo_id
        || meta.arch != spec.arch.as_str()
        || meta.license != spec.license
        || meta.commercial_ok != spec.commercial_ok
        || !digest_valid(&meta.revision, 40)
    {
        return Err(refuse(
            "model metadata differs from its registry identity or pinned revision",
        ));
    }
    let folder = format!("{}@{}", spec.dir_prefix(), &meta.revision[..12]);
    if root.file_name().and_then(|name| name.to_str()) != Some(folder.as_str()) {
        return Err(refuse(
            "model directory differs from its retained pinned revision",
        ));
    }
    let files = parse_manifest(&manifest_raw)?;
    if files != meta.files {
        return Err(refuse("manifest and model metadata file maps differ"));
    }
    for required in spec.required_files {
        let classic_whisper_tokenizer = *required == "tokenizer.json"
            && matches!(spec.arch, ArchFamily::Whisper)
            && files.contains_key("vocab.json")
            && files.contains_key("tokenizer_config.json");
        if !files.contains_key(*required) && !classic_whisper_tokenizer {
            return Err(refuse(format!(
                "required model asset is missing: {required}"
            )));
        }
    }
    if !files.keys().any(|name| name.ends_with(".safetensors")) {
        return Err(refuse("manifest contains no SafeTensors weights"));
    }
    let mut expected: BTreeSet<String> = files.keys().cloned().collect();
    expected.extend(["model_meta.json".to_owned(), "MANIFEST.sha256".to_owned()]);
    let mut actual = BTreeSet::new();
    inventory(&root, &root, &mut actual)?;
    if actual != expected {
        return Err(refuse("model inventory differs from its retained manifest"));
    }
    for (name, expected_hash) in &files {
        let path = regular_file(&root, name)?;
        if sha256_file(&path)? != *expected_hash {
            return Err(refuse(format!("model asset hash mismatch: {name}")));
        }
    }
    actual.clear();
    inventory(&root, &root, &mut actual)?;
    if actual != expected
        || fs::read(meta_path)? != meta_raw
        || fs::read(manifest_path)? != manifest_raw
    {
        return Err(refuse("model identity changed during verification"));
    }
    Ok(meta)
}

#[cfg(test)]
#[path = "model_identity_tests.rs"]
mod tests;
