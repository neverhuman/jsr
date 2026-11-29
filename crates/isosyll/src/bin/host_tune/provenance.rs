//! Validate actual executable metadata and model contents before timing or publication of logs.

use serde_json::Value;
use std::path::{Component, Path};
use std::process::Command;

use super::toolchain::PinnedToolchain;
use super::{err, hash_file, Result};

pub(super) fn common_clean_source(
    binaries: impl IntoIterator<Item = impl AsRef<Path>>,
    pinned: &PinnedToolchain,
) -> Result<String> {
    let mut source: Option<String> = None;
    for binary in binaries {
        let info = embedded_info(binary.as_ref(), pinned)?;
        let commit = info["build"]["git_commit"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or("candidate lacks embedded source commit")?;
        check_source(source.as_deref(), commit, &info["build"]["git_dirty"])?;
        source = Some(commit.to_owned());
    }
    source.ok_or("candidate comparison is empty".into())
}

fn check_source(prior: Option<&str>, commit: &str, dirty: &Value) -> Result<()> {
    if dirty != "false" || prior.is_some_and(|prior| prior != commit) {
        return Err("STOP candidate comparison requires one common clean source commit".into());
    }
    Ok(())
}

pub(super) fn embedded_info(binary: &Path, pinned: &PinnedToolchain) -> Result<Value> {
    let output = Command::new(binary)
        .arg("build-info")
        // An instrumented binary's metadata query is not an authorized PGO training workload.
        .env("LLVM_PROFILE_FILE", "/dev/null")
        .output()
        .map_err(err)?;
    if !output.status.success() {
        return Err(format!(
            "STOP {} cannot report embedded build-info; rebuild with the pinned compiler",
            binary.display()
        ));
    }
    let info: Value = serde_json::from_slice(&output.stdout).map_err(err)?;
    pinned.validate_build(&info)?;
    if info["executable_sha256"] != hash_file(binary)? {
        return Err(format!(
            "STOP embedded executable hash differs: {}",
            binary.display()
        ));
    }
    Ok(info)
}

pub(super) fn verify_model(model: &Path) -> Result<String> {
    let manifest = model.join("MANIFEST");
    let text = std::fs::read_to_string(&manifest).map_err(err)?;
    let mut checked = 0usize;
    for line in text
        .lines()
        .filter(|line| !line.trim().is_empty() && !line.starts_with('#'))
    {
        let (expected, relative) = line.split_once("  ").ok_or("invalid model MANIFEST line")?;
        let relative = Path::new(relative);
        if expected.len() != 64
            || !expected.bytes().all(|b| b.is_ascii_hexdigit())
            || relative.as_os_str().is_empty()
            || relative.is_absolute()
            || relative
                .components()
                .any(|c| !matches!(c, Component::Normal(_)))
        {
            return Err("invalid hash/path in model MANIFEST".into());
        }
        if hash_file(&model.join(relative))? != expected.to_ascii_lowercase() {
            return Err(format!(
                "STOP model content hash differs: {}",
                relative.display()
            ));
        }
        checked += 1;
    }
    if checked == 0 {
        return Err("empty model MANIFEST".into());
    }
    hash_file(&manifest)
}

pub(super) fn validate_preset(
    info: &Value,
    flags: &str,
    lto: &str,
    pgo: &str,
    source: &str,
    dirty: &str,
) -> Result<()> {
    let build = &info["build"];
    for (key, expected) in [
        ("flags", flags),
        ("lto", lto),
        ("pgo", pgo),
        ("git_commit", source),
        ("git_dirty", dirty),
    ] {
        if build[key] != expected {
            return Err(format!(
                "STOP embedded {key} differs: expected {expected:?}, got {}",
                build[key]
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn resumed_comparison_rejects_dirty_or_mixed_source_commits() {
        assert!(check_source(None, "abc", &json!("false")).is_ok());
        assert!(check_source(Some("abc"), "abc", &json!("false")).is_ok());
        assert!(check_source(Some("abc"), "def", &json!("false")).is_err());
        assert!(check_source(Some("abc"), "abc", &json!("true")).is_err());
    }
    #[test]
    fn preserved_flags_source_and_dirty_state_are_checked() {
        let info = json!({"build":{"flags":"-Ctarget-cpu=native","lto":"thin","pgo":"none","git_commit":"abc","git_dirty":"false"}});
        assert!(
            validate_preset(&info, "-Ctarget-cpu=native", "thin", "none", "abc", "false").is_ok()
        );
        assert!(validate_preset(&info, "", "thin", "none", "abc", "false").is_err());
        assert!(validate_preset(
            &info,
            "-Ctarget-cpu=native",
            "thin",
            "none",
            "other",
            "false"
        )
        .is_err());
        assert!(
            validate_preset(&info, "-Ctarget-cpu=native", "thin", "none", "abc", "true").is_err()
        );
    }
}
