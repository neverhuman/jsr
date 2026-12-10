//! Records the git commit, and whether any tracked file of the repository differs from it, in
//! the binaries, so every eval/density output names the source it was built from.
//!
//! The dirty flag is `git status --porcelain --untracked-files=no` over the whole repository
//! at build time. Cargo reruns this script when HEAD, the index or the reflog move, and when
//! anything changes in any workspace crate (not only this one: an uncommitted edit in
//! ultra-kernels must not produce a binary that claims to be clean) or the workspace
//! manifests. `tests/build_identity.rs` checks the recorded flag against the live tree.

use std::path::Path;
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let o = Command::new("git").args(args).output().ok()?;
    o.status
        .success()
        .then(|| String::from_utf8_lossy(&o.stdout).trim().to_owned())
}

/// `--remap-path-prefix=FROM=TO` keeps `TO` and replaces `FROM` with `<src>`.
///
/// The release scripts remap the checkout and cargo-home paths out of the binary; recording
/// those flags verbatim put the build machine's absolute checkout path back into `build-info`,
/// and made Linux release binaries reproducible only from the same directory. Both the `=` and
/// the separate-argument forms are handled.
fn redact_remap_sources(flags: &str) -> String {
    const OPT: &str = "--remap-path-prefix";
    let redact = |spec: &str| match spec.rsplit_once('=') {
        Some((_, to)) => format!("<src>={to}"),
        None => "<src>".to_owned(),
    };
    let mut out = Vec::new();
    let mut tokens = flags.split_whitespace();
    while let Some(t) = tokens.next() {
        if let Some(spec) = t.strip_prefix(OPT).and_then(|r| r.strip_prefix('=')) {
            out.push(format!("{OPT}={}", redact(spec)));
        } else if t == OPT {
            out.push(OPT.to_owned());
            if let Some(spec) = tokens.next() {
                out.push(redact(spec));
            }
        } else {
            out.push(t.to_owned());
        }
    }
    out.join(" ")
}

fn main() {
    let commit = git(&["rev-parse", "HEAD"]).unwrap_or_else(|| "unknown".into());
    let dirty = match git(&["status", "--porcelain", "--untracked-files=no"]) {
        Some(s) if s.is_empty() => "false",
        Some(_) => "true",
        None => "unknown",
    };
    println!("cargo:rustc-env=ULTRA_ENGINE_GIT_COMMIT={commit}");
    println!("cargo:rustc-env=ULTRA_ENGINE_GIT_DIRTY={dirty}");
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let compiler = Command::new(rustc)
        .arg("-vV")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    let line = |prefix: &str| {
        compiler
            .lines()
            .find_map(|s| s.strip_prefix(prefix))
            .unwrap_or("unknown")
            .to_owned()
    };
    let flags = redact_remap_sources(
        &std::env::var("CARGO_ENCODED_RUSTFLAGS")
            .map(|s| s.replace('\u{1f}', " "))
            .or_else(|_| std::env::var("RUSTFLAGS"))
            .unwrap_or_default(),
    );
    let profile = std::env::var("PROFILE").unwrap_or_else(|_| "unknown".into());
    for (key, value) in [
        (
            "COMPILER",
            compiler.lines().next().unwrap_or("unknown").to_owned(),
        ),
        ("LLVM", line("LLVM version: ")),
        (
            "TARGET",
            std::env::var("TARGET").unwrap_or_else(|_| "unknown".into()),
        ),
        ("FLAGS", flags),
        ("PROFILE", profile.clone()),
        (
            "LTO",
            std::env::var("CARGO_PROFILE_RELEASE_LTO")
                .unwrap_or_else(|_| if profile == "release" { "thin" } else { "off" }.into()),
        ),
        (
            "PGO",
            std::env::var("ISOSYLL_PGO_ID").unwrap_or_else(|_| "none".into()),
        ),
    ] {
        println!(
            "cargo:rustc-env=ULTRA_ENGINE_BUILD_{key}={}",
            value.replace(['\n', '\r'], " ")
        );
    }
    for key in [
        "RUSTC",
        "RUSTDOC",
        "RUSTFLAGS",
        "CARGO_ENCODED_RUSTFLAGS",
        "CARGO_PROFILE_RELEASE_LTO",
        "ISOSYLL_PGO_ID",
    ] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    if let Some(gd) = git(&["rev-parse", "--absolute-git-dir"]) {
        for f in ["HEAD", "logs/HEAD", "index"] {
            println!("cargo:rerun-if-changed={gd}/{f}");
        }
    }
    // Every workspace crate (a directory path makes cargo watch every file below it), and the
    // workspace manifests.
    let crates = Path::new("..");
    if let Ok(rd) = std::fs::read_dir(crates) {
        for e in rd.flatten() {
            let p = e.path();
            if p.join("Cargo.toml").is_file() {
                println!("cargo:rerun-if-changed={}", p.display());
            }
        }
    }
    for f in [
        "../../Cargo.toml",
        "../../Cargo.lock",
        "../../rust-toolchain.toml",
    ] {
        if Path::new(f).exists() {
            println!("cargo:rerun-if-changed={f}");
        }
    }
    println!("cargo:rerun-if-changed=build.rs");
}
