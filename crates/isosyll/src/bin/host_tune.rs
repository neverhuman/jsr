//! Reproducible, exploratory Mac build tuning. Never reads sealed data or emits a qualifying receipt.
//! Run `cargo run -p isosyll --bin host_tune -- --help` for the command interface.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use ultra_engine::run_info;

#[path = "host_tune/candidates.rs"]
mod candidates;
#[path = "host_tune/comparison.rs"]
mod comparison;
#[path = "host_tune/config.rs"]
mod config;
#[path = "host_tune/fixtures.rs"]
mod fixtures;
#[path = "host_tune/pgo.rs"]
mod pgo;
#[path = "host_tune/process.rs"]
mod process;
#[path = "host_tune/provenance.rs"]
mod provenance;
#[path = "host_tune/stats.rs"]
mod stats;
#[path = "host_tune/toolchain.rs"]
mod toolchain;
#[path = "host_tune/workload.rs"]
mod workload;

use candidates::{build, existing_candidates, query};
use comparison::compare;
use config::Config;
use fixtures::validate_fixtures;
use pgo::train_pgo;
use toolchain::PinnedToolchain;
use workload::{baseline, workload};

type Result<T> = std::result::Result<T, String>;
const TOOLCHAIN: &str = "1.95.0";
const TARGET: &str = "aarch64-apple-darwin";
const ROSTER_HASH: &str = "002ac7aee51519b4657d56b887b859660cfda51cf925c76aae61574150f29cac";
const MODES: [&str; 3] = ["live", "stream", "final"];
const HELP: &str = "host_tune tune|build-candidates|compare|observe [OPTIONS]\n\
  --model DIR       verified v4.2.0 model directory\n\
  --fixtures DIR    pgo.json/comparison.json and their hashed PCM fixtures\n\
  --baseline DIR    original portable binary plus frozen live.json/final.json/stream.txt\n\
  --artifacts DIR   new tuning directory (compare resumes existing candidates)\n\
  --binary PATH     observe only: executable to run\n\
  --audio PATH      observe only: 16 kHz PCM to replay in real time\n\n\
Defaults use target/host-tune/mac-20261129/{download/isosyll-model,fixtures,baseline-pinned,tuning-pinned}.\n\
tune builds O3 portable/thin, O3 native/thin, O3 native/fat, O2 portable/thin, and PGO\n\
on the best native O3 LTO using the frozen permitted\n\
selection fixtures, then compares five counterbalanced repetitions with transcript parity.\n\
observe samples the actual child process counters once per second. All results are exploratory.\n";

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn hash_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn hash_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).map_err(err)?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let n = file.read(&mut buffer).map_err(err)?;
        if n == 0 {
            return Ok(format!("{:x}", hash.finalize()));
        }
        hash.update(&buffer[..n]);
    }
}

fn read_json(path: &Path) -> Result<Value> {
    serde_json::from_slice(&fs::read(path).map_err(err)?).map_err(err)
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    let mut text = serde_json::to_vec_pretty(value).map_err(err)?;
    text.push(b'\n');
    fs::write(path, text).map_err(err)
}

fn string<'a>(value: &'a Value, key: &str) -> Result<&'a str> {
    value[key]
        .as_str()
        .ok_or_else(|| format!("missing string {key}"))
}

fn run(c: Config) -> Result<()> {
    if !cfg!(target_os = "macos") {
        return Err("native Mac tuning requires macOS; replay TUI remains portable".into());
    }
    c.guard()?;
    let pinned = PinnedToolchain::resolve(&c.repo)?;
    let model_hash = provenance::verify_model(&c.model)?;
    if c.action != "compare"
        && c.artifacts.exists()
        && fs::read_dir(&c.artifacts).map_err(err)?.next().is_some()
    {
        return Err(format!(
            "refusing to overwrite artifacts {}; choose a fresh --artifacts directory",
            c.artifacts.display()
        ));
    }
    fs::create_dir_all(&c.artifacts).map_err(err)?;
    if !c.artifacts.canonicalize().map_err(err)?.starts_with(
        c.repo
            .join("target/host-tune")
            .canonicalize()
            .map_err(err)?,
    ) {
        return Err("artifact path resolves outside this checkout's target/host-tune".into());
    }
    if c.action == "observe" {
        let binary = c
            .binary
            .as_ref()
            .ok_or("observe needs --binary PATH")?
            .canonicalize()
            .map_err(err)?;
        let audio = c
            .audio
            .as_ref()
            .ok_or("observe needs --audio PATH")?
            .canonicalize()
            .map_err(err)?;
        let embedded = provenance::embedded_info(&binary, &pinned)?;
        let (measurement, text) = workload(
            &c,
            &binary,
            "stream",
            &audio,
            &c.artifacts.join("observe"),
            None,
            None,
            true,
        )?;
        write_json(
            &c.artifacts.join("observation.json"),
            &json!({"exploratory":true,"publishable_receipt":null,"binary":binary,"binary_sha256":hash_file(&binary)?,"embedded_build_info":embedded,"pinned_toolchain":pinned.identity(),"model_manifest_sha256":model_hash,"audio":audio,"audio_sha256":hash_file(&audio)?,"transcript_sha256":hash_bytes(&text),"measurement":measurement.json(),"wakeups_scope":"actual cumulative process counters at sample times; final interval may be unobserved"}),
        )?;
        return Ok(());
    }
    let fixtures = validate_fixtures(&c)?;
    let expected = baseline(&c)?;
    let compiler = &pinned.verbose;
    if c.action != "compare" {
        let source = query("git", &["diff", "--binary", "HEAD"], &c.repo)?;
        fs::write(c.artifacts.join("source.diff"), &source).map_err(err)?;
        write_json(
            &c.artifacts.join("run.json"),
            &json!({"exploratory":true,"publishable_receipt":null,"compiler":compiler,"pinned_toolchain":pinned.identity(),"target":TARGET,"harness_build":run_info::build_identity(),"fixtures":fixtures.identities,"model":c.model,"model_manifest_sha256":model_hash,"baseline":c.baseline,"baseline_binary_sha256":hash_file(&c.baseline.join("isosyll"))?,"baseline_transcript_sha256":expected.iter().map(|(mode,text)|(mode.clone(),hash_bytes(text))).collect::<BTreeMap<_,_>>(),"source_diff_sha256":hash_bytes(source.as_bytes()),"resource_limits":{"target_bytes":8u64*1024*1024*1024,"minimum_free_bytes":24u64*1024*1024*1024}}),
        )?;
    }
    let mut candidates = if c.action == "compare" {
        existing_candidates(&c)?
    } else {
        vec![
            build(&c, "portable-thin", "thin", "", "none", 3)?,
            build(&c, "native-thin", "thin", "-Ctarget-cpu=native", "none", 3)?,
            build(&c, "native-fat", "fat", "-Ctarget-cpu=native", "none", 3)?,
            build(&c, "portable-o2-thin", "thin", "-Copt-level=2", "none", 2)?,
        ]
    };
    if c.action == "build-candidates" {
        return Ok(());
    }
    if c.action == "tune" {
        candidates.push(train_pgo(&c, &fixtures, &candidates, &expected)?);
    }
    compare(&c, &fixtures, &candidates, &expected)
}

fn main() -> std::process::ExitCode {
    match Config::parse().and_then(|c| match c {
        Some(c) => run(c),
        None => {
            print!("{HELP}");
            Ok(())
        }
    }) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("host_tune: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}
