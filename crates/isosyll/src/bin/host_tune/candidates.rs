//! Reproducible candidate builds and validation of preserved executable identities.

use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use super::config::Config;
use super::process::execute;
use super::provenance::{embedded_info, validate_preset};
use super::toolchain::PinnedToolchain;
use super::{err, hash_file, read_json, string, write_json, Result, TARGET};

#[derive(Clone)]
pub(super) struct Candidate {
    pub(super) name: String,
    pub(super) lto: String,
    pub(super) flags: String,
    pub(super) binary: PathBuf,
    pub(super) opt_level: u8,
}

pub(super) fn query(program: &str, args: &[&str], dir: &Path) -> Result<String> {
    let output = Command::new(program)
        .args(args)
        .current_dir(dir)
        .output()
        .map_err(err)?;
    if !output.status.success() {
        return Err(format!(
            "{program} {args:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

pub(super) fn build(
    c: &Config,
    name: &str,
    lto: &str,
    flags: &str,
    pgo_id: &str,
    opt_level: u8,
) -> Result<Candidate> {
    let directory = c.artifacts.join("candidates").join(name);
    fs::create_dir_all(&directory).map_err(err)?;
    let binary = directory.join("isosyll");
    if binary.exists() {
        return Err(format!(
            "refusing to overwrite preserved binary {}",
            binary.display()
        ));
    }
    let pinned = PinnedToolchain::resolve(&c.repo)?;
    let mut command = Command::new(&pinned.cargo);
    command.current_dir(&c.repo).args([
        "build",
        "--locked",
        "--release",
        "--target",
        TARGET,
        "-p",
        "isosyll",
        "--bin",
        "isosyll",
    ]);
    for (key, _) in std::env::vars_os() {
        let text = key.to_string_lossy();
        if text.starts_with("CARGO_PROFILE_RELEASE_")
            || text.starts_with("CARGO_TARGET_") && text.ends_with("_RUSTFLAGS")
        {
            command.env_remove(key);
        }
    }
    command
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        .env_remove("CARGO_BUILD_RUSTFLAGS")
        .env_remove("LLVM_PROFILE_FILE")
        .env("CARGO_TARGET_DIR", c.target())
        .env("CARGO_INCREMENTAL", "0")
        .env("CARGO_PROFILE_RELEASE_CODEGEN_UNITS", "1")
        .env("CARGO_PROFILE_RELEASE_OPT_LEVEL", opt_level.to_string())
        .env("CARGO_PROFILE_RELEASE_LTO", lto)
        .env("RUSTFLAGS", flags)
        .env("ISOSYLL_PGO_ID", pgo_id);
    pinned.configure(&mut command)?;
    println!("building {name} (LTO {lto})");
    execute(c, &mut command, &directory.join("build"), false)?;
    fs::copy(c.target().join(TARGET).join("release/isosyll"), &binary).map_err(err)?;
    let embedded = embedded_info(&binary, &pinned)?;
    let source = query("git", &["rev-parse", "HEAD"], &c.repo)?;
    let tracked_status = query(
        "git",
        &["status", "--porcelain", "--untracked-files=no"],
        &c.repo,
    )?;
    validate_preset(
        &embedded,
        flags,
        lto,
        pgo_id,
        &source,
        if tracked_status.is_empty() {
            "false"
        } else {
            "true"
        },
    )?;
    let metadata = json!({"name":name,"binary":binary,"sha256":hash_file(&binary)?,
        "compiler":embedded["build"]["compiler"],"llvm":embedded["build"]["llvm"],
        "compiler_verbose":pinned.verbose,"pinned_toolchain":pinned.identity(),"embedded_build_info":embedded,
        "target":TARGET,"flags":flags,"opt_level":opt_level,"lto":lto,"codegen_units":1,"incremental":false,"pgo":pgo_id,
        "git_commit":query("git",&["rev-parse","HEAD"],&c.repo)?,
        "git_status":query("git",&["status","--short"],&c.repo)?,
        "model_manifest_sha256":hash_file(&c.model.join("MANIFEST"))?,"exploratory":true});
    write_json(&directory.join("identity.json"), &metadata)?;
    c.guard()?;
    Ok(Candidate {
        name: name.into(),
        lto: lto.into(),
        flags: flags.into(),
        binary,
        opt_level,
    })
}

pub(super) fn existing_candidates(c: &Config) -> Result<Vec<Candidate>> {
    let pinned = PinnedToolchain::resolve(&c.repo)?;
    let mut result = Vec::new();
    for name in [
        "portable-thin",
        "native-thin",
        "native-fat",
        "portable-o2-thin",
        "native-pgo",
    ] {
        let dir = c.artifacts.join("candidates").join(name);
        if !dir.exists() {
            continue;
        }
        let value = read_json(&dir.join("identity.json"))?;
        let binary = dir.join("isosyll");
        if hash_file(&binary)? != string(&value, "sha256")?
            || hash_file(&c.model.join("MANIFEST"))? != string(&value, "model_manifest_sha256")?
        {
            return Err(format!("candidate identity mismatch {name}"));
        }
        let embedded = embedded_info(&binary, &pinned)?;
        let opt_level = value["opt_level"]
            .as_u64()
            .and_then(|v| u8::try_from(v).ok())
            .ok_or("preserved candidate lacks optimization level")?;
        if ![2, 3].contains(&opt_level)
            || (opt_level == 2 && !string(&value, "flags")?.contains("-Copt-level=2"))
        {
            return Err("preserved candidate optimization level/flags differ".into());
        }
        let dirty = value["embedded_build_info"]["build"]["git_dirty"]
            .as_str()
            .ok_or("preserved candidate lacks embedded build identity; rebuild it")?;
        validate_preset(
            &embedded,
            string(&value, "flags")?,
            string(&value, "lto")?,
            string(&value, "pgo")?,
            string(&value, "git_commit")?,
            dirty,
        )?;
        if value["embedded_build_info"] != embedded {
            return Err(format!("preserved embedded identity changed for {name}"));
        }
        result.push(Candidate {
            name: name.into(),
            lto: string(&value, "lto")?.into(),
            flags: string(&value, "flags")?.into(),
            binary,
            opt_level,
        });
    }
    if result.is_empty() {
        return Err("no preserved candidates; run build-candidates or tune first".into());
    }
    Ok(result)
}
