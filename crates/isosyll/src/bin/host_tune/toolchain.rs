//! Resolve actual rustup executables; `rustup run cargo` alone does not pin Cargo's rustc.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

use super::candidates::query;
use super::{err, Result, TARGET, TOOLCHAIN};

pub(super) struct PinnedToolchain {
    pub(super) cargo: PathBuf,
    pub(super) rustc: PathBuf,
    pub(super) rustdoc: PathBuf,
    pub(super) verbose: String,
    compiler: String,
    llvm: String,
    version: String,
}

impl PinnedToolchain {
    pub(super) fn resolve(repo: &Path) -> Result<Self> {
        let resolve = |tool: &str| -> Result<PathBuf> {
            let path = PathBuf::from(query(
                "rustup",
                &["which", "--toolchain", TOOLCHAIN, tool],
                repo,
            )?);
            if !path.is_absolute() || !path.is_file() {
                return Err(format!(
                    "rustup returned an invalid absolute {tool} path: {}",
                    path.display()
                ));
            }
            path.canonicalize().map_err(err)
        };
        let cargo = resolve("cargo")?;
        let rustc = resolve("rustc")?;
        let rustdoc = resolve("rustdoc")?;
        if cargo.parent() != rustc.parent() || rustdoc.parent() != rustc.parent() {
            return Err(
                "pinned cargo/rustc/rustdoc are not from one toolchain bin directory".into(),
            );
        }
        let output = Command::new(&rustc).arg("-vV").output().map_err(err)?;
        if !output.status.success() {
            return Err("absolute pinned rustc -vV failed".into());
        }
        let verbose = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        let compiler = verbose.lines().next().unwrap_or_default().to_owned();
        let llvm = verbose
            .lines()
            .find_map(|s| s.strip_prefix("LLVM version: "))
            .ok_or("pinned rustc did not report LLVM version")?
            .to_owned();
        if !compiler.starts_with("rustc 1.95.0 ") || !verbose.contains(&format!("host: {TARGET}")) {
            return Err("absolute pinned compiler/host differs from required toolchain".into());
        }
        Ok(Self {
            cargo,
            rustc,
            rustdoc,
            verbose,
            compiler,
            llvm,
            version: TOOLCHAIN.into(),
        })
    }

    pub(super) fn configure(&self, command: &mut Command) -> Result<()> {
        let bin = self
            .rustc
            .parent()
            .ok_or("pinned rustc has no bin directory")?;
        let mut paths = vec![bin.to_path_buf()];
        if let Some(old) = std::env::var_os("PATH") {
            paths.extend(std::env::split_paths(&old));
        }
        command
            .env("PATH", std::env::join_paths(paths).map_err(err)?)
            .env("RUSTC", &self.rustc)
            .env("RUSTDOC", &self.rustdoc)
            .env("CARGO", &self.cargo)
            .env("RUSTUP_TOOLCHAIN", &self.version)
            // Empty values also disable wrappers inherited from Cargo configuration.
            .env("RUSTC_WRAPPER", "")
            .env("RUSTC_WORKSPACE_WRAPPER", "")
            .env("CARGO_BUILD_RUSTC_WRAPPER", "")
            .env("CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER", "");
        Ok(())
    }

    pub(super) fn identity(&self) -> Value {
        json!({"cargo":self.cargo,"rustc":self.rustc,"rustdoc":self.rustdoc,
            "compiler":self.compiler,"llvm":self.llvm,"verbose":self.verbose,
            "target":TARGET,"toolchain":self.version})
    }

    pub(super) fn validate_build(&self, info: &Value) -> Result<()> {
        validate_compiler(info, &self.compiler, &self.llvm, TARGET)
    }

    pub(super) fn profdata(&self) -> Result<PathBuf> {
        let output = Command::new(&self.rustc)
            .args(["--print", "sysroot"])
            .output()
            .map_err(err)?;
        if !output.status.success() {
            return Err("pinned compiler sysroot query failed".into());
        }
        let root = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        Ok(Path::new(&root).join(format!("lib/rustlib/{TARGET}/bin/llvm-profdata")))
    }
}

fn validate_compiler(info: &Value, compiler: &str, llvm: &str, target: &str) -> Result<()> {
    if info["schema"] != "isosyll.build-info/v1"
        || info["build"]["compiler"] != compiler
        || info["build"]["llvm"] != llvm
        || info["build"]["target"] != target
    {
        return Err(format!("STOP embedded compiler/LLVM/target mismatch: expected {compiler}, LLVM {llvm}, {target}; got {}", info["build"]));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn embedded_llvm_patch_and_vendor_must_match_actual_pinned_executable() {
        let mut info = json!({"schema":"isosyll.build-info/v1","build":{
            "compiler":"rustc 1.95.0 (test)","llvm":"22.1.2","target":"aarch64-apple-darwin"}});
        assert!(validate_compiler(
            &info,
            "rustc 1.95.0 (test)",
            "22.1.2",
            "aarch64-apple-darwin"
        )
        .is_ok());
        info["build"]["llvm"] = json!("22.1.3");
        assert!(validate_compiler(
            &info,
            "rustc 1.95.0 (test)",
            "22.1.2",
            "aarch64-apple-darwin"
        )
        .is_err());
        info["build"]["llvm"] = json!("22.1.2");
        info["build"]["compiler"] = json!("rustc 1.95.0 (test) (Homebrew)");
        assert!(validate_compiler(
            &info,
            "rustc 1.95.0 (test)",
            "22.1.2",
            "aarch64-apple-darwin"
        )
        .is_err());
    }
}
