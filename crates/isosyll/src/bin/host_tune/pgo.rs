//! PGO training restricted to the frozen permitted DEV selection fixtures.

use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;

use super::candidates::{build, query, Candidate};
use super::config::Config;
use super::fixtures::Fixtures;
use super::process::execute;
use super::stats::geometric_mean;
use super::workload::workload;
use super::{err, hash_file, write_json, Result, MODES, TARGET, TOOLCHAIN};

pub(super) fn train_pgo(
    c: &Config,
    fixtures: &Fixtures,
    candidates: &[Candidate],
    expected: &BTreeMap<String, Vec<u8>>,
) -> Result<Candidate> {
    let mut scores = Vec::new();
    for candidate in candidates.iter().filter(|x| x.name.starts_with("native-")) {
        let mut times = Vec::new();
        for mode in MODES {
            let stem = c.artifacts.join("screen").join(&candidate.name).join(mode);
            let (m, _) = workload(
                c,
                &candidate.binary,
                mode,
                &fixtures.comparison,
                &stem,
                Some(&expected[mode]),
                None,
                false,
            )?;
            times.push(m.cpu_s);
        }
        scores.push((geometric_mean(&times), candidate));
    }
    scores.sort_by(|a, b| a.0.total_cmp(&b.0));
    let best = scores.first().ok_or("no native LTO candidates")?.1;
    let profiles = c.artifacts.join("profiles");
    fs::create_dir_all(&profiles).map_err(err)?;
    let flags = format!("{} -Cprofile-generate={}", best.flags, profiles.display());
    let instrumented = build(c, "instrumented", &best.lto, &flags, "instrumented")?;
    let original = c.baseline.join("isosyll");
    for mode in MODES {
        let stem = c.artifacts.join("training-reference").join(mode);
        let (_, text) = workload(c, &original, mode, &fixtures.pgo, &stem, None, None, false)?;
        let stem = c.artifacts.join("training").join(mode);
        workload(
            c,
            &instrumented.binary,
            mode,
            &fixtures.pgo,
            &stem,
            Some(&text),
            Some(&profiles),
            false,
        )?;
    }
    let sysroot = query(
        "rustup",
        &["run", TOOLCHAIN, "rustc", "--print", "sysroot"],
        &c.repo,
    )?;
    let profdata = Path::new(&sysroot).join(format!("lib/rustlib/{TARGET}/bin/llvm-profdata"));
    if !profdata.is_file() {
        return Err(format!(
            "missing {}; install rustup component add llvm-tools-preview --toolchain {TOOLCHAIN}",
            profdata.display()
        ));
    }
    let merged = profiles.join("merged.profdata");
    let mut command = Command::new(&profdata);
    command.arg("merge").arg("-o").arg(&merged);
    let mut raw = Vec::new();
    for item in fs::read_dir(&profiles).map_err(err)? {
        let path = item.map_err(err)?.path();
        if path.extension().is_some_and(|x| x == "profraw") {
            raw.push(path);
        }
    }
    raw.sort();
    if raw.is_empty() {
        return Err("PGO produced no raw profiles".into());
    }
    command.args(&raw);
    execute(c, &mut command, &profiles.join("merge"), false)?;
    let pgo_hash = hash_file(&merged)?;
    write_json(
        &profiles.join("identity.json"),
        &json!({"tool":profdata,"version":query(profdata.to_str().ok_or("nonUTF8 profdata path")?,&["--version"],&c.repo)?,"profile_sha256":pgo_hash,"raw_profiles":raw,"training_manifest_sha256":hash_file(&c.fixtures.join("pgo.json"))?,"selection_only":true}),
    )?;
    let flags = format!(
        "{} -Cprofile-use={} -Cllvm-args=-pgo-warn-missing-function",
        best.flags,
        merged.display()
    );
    build(c, "native-pgo", &best.lto, &flags, &pgo_hash)
}
