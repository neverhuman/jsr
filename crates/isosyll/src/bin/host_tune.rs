//! Reproducible, exploratory Mac build tuning. Never reads sealed data or emits a qualifying receipt.
//! Run `cargo run -p isosyll --bin host_tune -- --help` for the command interface.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CString;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use ultra_engine::run_info;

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
Defaults use target/host-tune/mac-20261129/{download/isosyll-model,fixtures,baseline,tuning}.\n\
tune builds portable/thin, native/thin, native/fat, trains PGO on the frozen permitted\n\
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

fn under(root: &Path, relative: &str) -> Result<PathBuf> {
    let path = root.join(relative).canonicalize().map_err(err)?;
    if !path.starts_with(root) {
        return Err(format!("fixture escapes {}: {relative}", root.display()));
    }
    Ok(path)
}

struct Config {
    action: String,
    repo: PathBuf,
    model: PathBuf,
    fixtures: PathBuf,
    baseline: PathBuf,
    artifacts: PathBuf,
    binary: Option<PathBuf>,
    audio: Option<PathBuf>,
}

impl Config {
    fn parse() -> Result<Option<Self>> {
        let mut args = std::env::args().skip(1);
        let Some(action) = args.next() else {
            return Ok(None);
        };
        if action == "--help" || action == "-h" {
            return Ok(None);
        }
        if !["tune", "build-candidates", "compare", "observe"].contains(&action.as_str()) {
            return Err(format!("unknown command {action}"));
        }
        let mut options = BTreeMap::new();
        while let Some(key) = args.next() {
            if key == "--help" || key == "-h" {
                return Ok(None);
            }
            if ![
                "--model",
                "--fixtures",
                "--baseline",
                "--artifacts",
                "--binary",
                "--audio",
            ]
            .contains(&key.as_str())
            {
                return Err(format!("unknown option {key}"));
            }
            let value = args.next().ok_or_else(|| format!("{key} needs a path"))?;
            if options.insert(key.clone(), PathBuf::from(value)).is_some() {
                return Err(format!("duplicate option {key}"));
            }
        }
        let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .map_err(err)?;
        let run = repo.join("target/host-tune/mac-20261129");
        let take = |key: &str, default: PathBuf| options.get(key).cloned().unwrap_or(default);
        let model = take("--model", run.join("download/isosyll-model"))
            .canonicalize()
            .map_err(err)?;
        let fixtures = take("--fixtures", run.join("fixtures"))
            .canonicalize()
            .map_err(err)?;
        let baseline = take("--baseline", run.join("baseline"))
            .canonicalize()
            .map_err(err)?;
        let artifacts = take("--artifacts", run.join("tuning"));
        let artifacts = if artifacts.is_absolute() {
            artifacts
        } else {
            repo.join(artifacts)
        };
        if !artifacts.starts_with(repo.join("target/host-tune"))
            || artifacts
                .components()
                .any(|p| p == std::path::Component::ParentDir)
        {
            return Err("--artifacts must be beneath this checkout's target/host-tune".into());
        }
        Ok(Some(Self {
            action,
            repo,
            model,
            fixtures,
            baseline,
            artifacts,
            binary: options.get("--binary").cloned(),
            audio: options.get("--audio").cloned(),
        }))
    }

    fn target(&self) -> PathBuf {
        self.repo.join("target")
    }

    fn guard(&self) -> Result<()> {
        let size = tree_bytes(&self.target())?;
        if size > 8 * 1024 * 1024 * 1024 {
            return Err(format!(
                "STOP resource limit: target has {size} bytes (>8 GiB)"
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let name = CString::new(self.repo.as_os_str().as_bytes()).map_err(err)?;
            let mut info = std::mem::MaybeUninit::<libc::statvfs>::zeroed();
            // SAFETY: name is NUL-terminated and info points to an aligned output struct.
            if unsafe { libc::statvfs(name.as_ptr(), info.as_mut_ptr()) } != 0 {
                return Err(format!("statvfs: {}", std::io::Error::last_os_error()));
            }
            // SAFETY: successful statvfs initialized the output.
            let info = unsafe { info.assume_init() };
            let free = u128::from(info.f_bavail) * u128::from(info.f_frsize);
            if free < 24 * 1024 * 1024 * 1024 {
                return Err(format!(
                    "STOP resource limit: only {free} bytes free (<24 GiB)"
                ));
            }
        }
        Ok(())
    }
}

fn tree_bytes(path: &Path) -> Result<u64> {
    if !path.exists() {
        return Ok(0);
    }
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(err(e)),
    };
    if metadata.is_symlink() {
        return Ok(0);
    }
    if !metadata.is_dir() {
        return Ok(metadata.len());
    }
    let mut size = 0u64;
    let directory = match fs::read_dir(path) {
        Ok(directory) => directory,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(err(e)),
    };
    for item in directory {
        size = size
            .checked_add(tree_bytes(&item.map_err(err)?.path())?)
            .ok_or("size overflow")?;
    }
    Ok(size)
}

struct Fixtures {
    pgo: PathBuf,
    comparison: PathBuf,
    identities: Value,
}

fn validate_fixtures(c: &Config) -> Result<Fixtures> {
    let roster_path = c
        .repo
        .join("research/H45_zero_training_wins/prereg/dev_split_v2.json");
    if hash_file(&roster_path)? != ROSTER_HASH {
        return Err("frozen permitted selection roster hash differs".into());
    }
    let roster = read_json(&roster_path)?;
    let mut all_ids = BTreeSet::new();
    let mut all_speakers = BTreeSet::new();
    let mut combined = Vec::new();
    let mut identities = Vec::new();
    for role in ["pgo", "comparison"] {
        let path = c.fixtures.join(format!("{role}.json"));
        let manifest = read_json(&path)?;
        if manifest["schema"] != "isosyll.native-tune-fixtures/v1"
            || manifest["role"] != role
            || manifest["format"] != "s16le"
            || manifest["sample_rate"] != 16000
            || manifest["selection_roster_sha256"] != ROSTER_HASH
        {
            return Err(format!(
                "invalid frozen fixture manifest {}",
                path.display()
            ));
        }
        let files = manifest["files"]
            .as_array()
            .ok_or("missing fixture files")?;
        if files.is_empty() {
            return Err("empty fixture selection".into());
        }
        let mut speakers = BTreeSet::new();
        let mut replay_hash = Sha256::new();
        let mut replay_samples = 0u64;
        for row in files {
            let subset = string(row, "subset")?;
            if !["dev-clean", "dev-other"].contains(&subset) {
                return Err(format!("refusing non-DEV source {subset}"));
            }
            let speaker = row["speaker"]
                .as_u64()
                .ok_or("missing speaker")?
                .to_string();
            let selection = roster["subsets"][subset]["selection"]
                .as_array()
                .ok_or("missing selection roster")?;
            if !selection.iter().any(|v| v.as_str() == Some(&speaker)) {
                return Err(format!(
                    "refusing speaker outside selection half: {speaker}"
                ));
            }
            let uid = string(row, "uid")?;
            if uid.split('-').next() != Some(&speaker) || !all_ids.insert(uid.to_owned()) {
                return Err(format!("duplicate or mismatched fixture ID {uid}"));
            }
            speakers.insert((subset.to_owned(), speaker));
            let file = under(&c.fixtures, string(row, "path")?)?;
            let samples = row["samples"].as_u64().ok_or("missing sample count")?;
            if fs::metadata(&file).map_err(err)?.len()
                != samples.checked_mul(2).ok_or("samples overflow")?
                || hash_file(&file)? != string(row, "sha256")?
            {
                return Err(format!("fixture integrity failed {}", file.display()));
            }
            let data = fs::read(&file).map_err(err)?;
            replay_hash.update(&data);
            replay_hash.update([0u8; 32000]);
            replay_samples = replay_samples
                .checked_add(samples)
                .and_then(|s| s.checked_add(16000))
                .ok_or("replay sample overflow")?;
        }
        if !all_speakers.is_disjoint(&speakers) {
            return Err("PGO and comparison speakers overlap".into());
        }
        all_speakers.extend(speakers);
        let replay = &manifest["combined_replay"];
        let audio = under(&c.fixtures, string(replay, "path")?)?;
        if hash_file(&audio)? != string(replay, "sha256")?
            || format!("{:x}", replay_hash.finalize()) != string(replay, "sha256")?
            || replay["samples"].as_u64() != Some(replay_samples)
            || fs::metadata(&audio).map_err(err)?.len()
                != replay["samples"]
                    .as_u64()
                    .ok_or("missing combined samples")?
                    .checked_mul(2)
                    .ok_or("sample count overflow")?
        {
            return Err(format!(
                "combined fixture integrity failed {}",
                audio.display()
            ));
        }
        combined.push(audio);
        identities.push(
            json!({"role":role,"manifest":path,"sha256":hash_file(&path)?,"selection":manifest}),
        );
    }
    Ok(Fixtures {
        pgo: combined[0].clone(),
        comparison: combined[1].clone(),
        identities: json!(identities),
    })
}

#[derive(Clone)]
struct Measurement {
    wall_s: f64,
    cpu_s: f64,
    peak_rss_bytes: Option<u64>,
    observations: Vec<Value>,
}

impl Measurement {
    fn json(&self) -> Value {
        json!({"wall_s":self.wall_s,"process_cpu_s":self.cpu_s,"peak_rss_bytes":self.peak_rss_bytes,
            "observations":self.observations,"timing_scope":"complete CLI process including model load",
            "exploratory":true,"publishable_receipt":null,"observed_threads":null,"cap_hits":null,
            "chunk_percentiles":null,"watts":null,"joules":null})
    }
}

fn command_text(command: &Command) -> String {
    format!(
        "{:?} {:?}",
        command.get_program(),
        command.get_args().collect::<Vec<_>>()
    )
}

fn metrics_json(pid: u32, elapsed: f64) -> Value {
    run_info::process_metrics_for_pid(pid).map_or_else(
        || {
            json!({"elapsed_s":elapsed,"process_cpu_s":null,"rss_bytes":null,
            "package_idle_wakeups":null,"interrupt_wakeups":null})
        },
        |m| {
            json!({"elapsed_s":elapsed,"process_cpu_s":m.cpu_s,"rss_bytes":m.rss_bytes,
            "package_idle_wakeups":m.package_idle_wakeups,"interrupt_wakeups":m.interrupt_wakeups})
        },
    )
}

/// wait4 measures this exact child; one-second supervision never adds polling delay to wall time.
fn execute(c: &Config, command: &mut Command, stem: &Path, observe: bool) -> Result<Measurement> {
    c.guard()?;
    fs::create_dir_all(stem.parent().ok_or("missing log parent")?).map_err(err)?;
    fs::write(stem.with_extension("command.txt"), command_text(command)).map_err(err)?;
    command
        .stdout(Stdio::from(
            File::create(stem.with_extension("stdout")).map_err(err)?,
        ))
        .stderr(Stdio::from(
            File::create(stem.with_extension("stderr")).map_err(err)?,
        ))
        .stdin(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let start = Instant::now();
    let child = command.spawn().map_err(err)?;
    let pid = child.id();
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    std::thread::spawn(move || {
        #[cfg(unix)]
        let result = {
            let _child = child;
            let mut status = 0;
            let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
            loop {
                // SAFETY: PID belongs to our child and both output pointers are valid. No
                // other thread waits on this child. A process group isolates budget cancellation.
                let rc = unsafe { libc::wait4(pid as i32, &mut status, 0, usage.as_mut_ptr()) };
                if rc < 0 {
                    let error = std::io::Error::last_os_error();
                    if error.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    break Err(error.to_string());
                }
                // SAFETY: successful wait4 initialized usage.
                let u = unsafe { usage.assume_init() };
                let seconds = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
                let rss = u64::try_from(u.ru_maxrss).ok().map(|v| {
                    if cfg!(target_os = "macos") {
                        v
                    } else {
                        v * 1024
                    }
                });
                let ok = libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0;
                break Ok((
                    ok,
                    status,
                    start.elapsed().as_secs_f64(),
                    seconds(u.ru_utime) + seconds(u.ru_stime),
                    rss,
                ));
            }
        };
        #[cfg(not(unix))]
        let result: Result<(bool, i32, f64, f64, Option<u64>)> = {
            let mut child = child;
            child.wait().map_err(err).map(|s| {
                (
                    s.success(),
                    s.code().unwrap_or(-1),
                    start.elapsed().as_secs_f64(),
                    f64::NAN,
                    None,
                )
            })
        };
        let _ = tx.send(result);
    });
    let mut observations = Vec::new();
    if observe {
        observations.push(metrics_json(pid, 0.0));
    }
    let result = loop {
        match rx.recv_timeout(Duration::from_secs(1)) {
            Ok(result) => break result?,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if observe {
                    observations.push(metrics_json(pid, start.elapsed().as_secs_f64()));
                }
                if let Err(reason) = c.guard() {
                    #[cfg(unix)]
                    // SAFETY: only the isolated process group created above is terminated.
                    unsafe {
                        libc::kill(-(pid as i32), libc::SIGKILL);
                    }
                    let _ = rx.recv_timeout(Duration::from_secs(5));
                    return Err(reason);
                }
            }
            Err(e) => return Err(e.to_string()),
        }
    };
    let measurement = Measurement {
        wall_s: result.2,
        cpu_s: result.3,
        peak_rss_bytes: result.4,
        observations,
    };
    write_json(
        &stem.with_extension("measurement.json"),
        &measurement.json(),
    )?;
    if !result.0 {
        return Err(format!(
            "command failed wait_status={}; see {}",
            result.1,
            stem.with_extension("stderr").display()
        ));
    }
    c.guard()?;
    Ok(measurement)
}

fn transcript(mode: &str, bytes: &[u8]) -> Result<Vec<u8>> {
    if mode == "stream" {
        return Ok(bytes.to_vec());
    }
    let value: Value = serde_json::from_slice(bytes).map_err(err)?;
    Ok(string(&value, "text")?.as_bytes().to_vec())
}

#[allow(clippy::too_many_arguments)] // One fully recorded child workload; no implicit global settings.
fn workload(
    c: &Config,
    binary: &Path,
    mode: &str,
    audio: &Path,
    stem: &Path,
    expected: Option<&[u8]>,
    profile: Option<&Path>,
    realtime: bool,
) -> Result<(Measurement, Vec<u8>)> {
    let mut command = Command::new(binary);
    command.current_dir(&c.repo).env_remove("LLVM_PROFILE_FILE");
    if mode == "stream" {
        command
            .arg("stream")
            .arg(audio)
            .args(["--speed", if realtime { "1" } else { "0" }]);
    } else {
        command
            .arg("transcribe")
            .arg(audio)
            .args(["--mode", mode, "--json", "--threads", "1"]);
    }
    command.arg("--model").arg(&c.model);
    if let Some(profile) = profile {
        command.env("LLVM_PROFILE_FILE", profile.join("%m-%p.profraw"));
    }
    let measurement = execute(c, &mut command, stem, realtime)?;
    let output = fs::read(stem.with_extension("stdout")).map_err(err)?;
    let text = transcript(mode, &output)?;
    if expected.is_some_and(|expected| expected != text) {
        fs::write(
            stem.with_extension("DRIFT"),
            "Transcript drift: stop; preserve outputs and rerun command.\n",
        )
        .map_err(err)?;
        return Err(format!(
            "STOP transcript drift mode={mode}; {}",
            stem.display()
        ));
    }
    Ok((measurement, text))
}

fn baseline(c: &Config) -> Result<BTreeMap<String, Vec<u8>>> {
    let sums = fs::read_to_string(c.baseline.join("SHA256SUMS")).map_err(err)?;
    let binary_hash = hash_file(&c.baseline.join("isosyll"))?;
    if !sums
        .lines()
        .any(|line| line.split_whitespace().next() == Some(&binary_hash))
    {
        return Err("preserved baseline executable hash differs from SHA256SUMS".into());
    }
    let mut result = BTreeMap::new();
    for mode in MODES {
        let path = c.baseline.join(if mode == "stream" {
            "stream.txt".into()
        } else {
            format!("{mode}.json")
        });
        result.insert(
            mode.into(),
            transcript(mode, &fs::read(path).map_err(err)?)?,
        );
    }
    Ok(result)
}

#[derive(Clone)]
struct Candidate {
    name: String,
    lto: String,
    flags: String,
    binary: PathBuf,
}

fn query(program: &str, args: &[&str], dir: &Path) -> Result<String> {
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

fn build(c: &Config, name: &str, lto: &str, flags: &str, pgo_id: &str) -> Result<Candidate> {
    let directory = c.artifacts.join("candidates").join(name);
    fs::create_dir_all(&directory).map_err(err)?;
    let binary = directory.join("isosyll");
    if binary.exists() {
        return Err(format!(
            "refusing to overwrite preserved binary {}",
            binary.display()
        ));
    }
    let mut command = Command::new("rustup");
    command.current_dir(&c.repo).args([
        "run",
        TOOLCHAIN,
        "cargo",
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
        .env_remove("RUSTC")
        .env("CARGO_TARGET_DIR", c.target())
        .env("CARGO_INCREMENTAL", "0")
        .env("CARGO_PROFILE_RELEASE_CODEGEN_UNITS", "1")
        .env("CARGO_PROFILE_RELEASE_LTO", lto)
        .env("RUSTFLAGS", flags)
        .env("ISOSYLL_PGO_ID", pgo_id);
    println!("building {name} (LTO {lto})");
    execute(c, &mut command, &directory.join("build"), false)?;
    fs::copy(c.target().join(TARGET).join("release/isosyll"), &binary).map_err(err)?;
    let metadata = json!({"name":name,"binary":binary,"sha256":hash_file(&binary)?,
        "compiler":query("rustup",&["run",TOOLCHAIN,"rustc","-vV"],&c.repo)?,
        "target":TARGET,"flags":flags,"lto":lto,"codegen_units":1,"incremental":false,"pgo":pgo_id,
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
    })
}

fn existing_candidates(c: &Config) -> Result<Vec<Candidate>> {
    let mut result = Vec::new();
    for name in ["portable-thin", "native-thin", "native-fat", "native-pgo"] {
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
        result.push(Candidate {
            name: name.into(),
            lto: string(&value, "lto")?.into(),
            flags: string(&value, "flags")?.into(),
            binary,
        });
    }
    if result.is_empty() {
        return Err("no preserved candidates; run build-candidates or tune first".into());
    }
    Ok(result)
}

fn geometric_mean(values: &[f64]) -> f64 {
    (values.iter().map(|v| v.ln()).sum::<f64>() / values.len() as f64).exp()
}

fn median(values: &[f64]) -> f64 {
    let mut values = values.to_vec();
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn improves(current: &[f64], candidate: &[f64]) -> bool {
    candidate
        .iter()
        .zip(current)
        .all(|(new, old)| *new <= old * 1.05)
        && geometric_mean(candidate) <= geometric_mean(current) * 0.97
}

fn train_pgo(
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

fn compare(
    c: &Config,
    fixtures: &Fixtures,
    candidates: &[Candidate],
    expected: &BTreeMap<String, Vec<u8>>,
) -> Result<()> {
    let mut samples = vec![vec![Vec::new(); 3]; candidates.len()];
    let mut log = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(c.artifacts.join("comparison.jsonl"))
        .map_err(err)?;
    // Warm model/filesystem/code pages without including warmup in the recorded five repeats.
    for candidate in candidates {
        for mode in MODES {
            workload(
                c,
                &candidate.binary,
                mode,
                &fixtures.comparison,
                &c.artifacts.join("warmup").join(&candidate.name).join(mode),
                Some(&expected[mode]),
                None,
                false,
            )?;
        }
    }
    for repetition in 0..5 {
        let mut order: Vec<_> = (0..candidates.len()).collect();
        order.rotate_left(repetition % candidates.len());
        if repetition % 2 == 1 {
            order.reverse();
        }
        for index in order {
            let candidate = &candidates[index];
            for offset in 0..3 {
                let mode_index = (offset + repetition) % 3;
                let mode = MODES[mode_index];
                println!("repeat {}/5 {} {mode}", repetition + 1, candidate.name);
                let stem = c
                    .artifacts
                    .join("runs")
                    .join(format!("repeat-{repetition}"))
                    .join(&candidate.name)
                    .join(mode);
                let (m, text) = workload(
                    c,
                    &candidate.binary,
                    mode,
                    &fixtures.comparison,
                    &stem,
                    Some(&expected[mode]),
                    None,
                    false,
                )?;
                if !m.cpu_s.is_finite() || m.cpu_s <= 0.0 {
                    return Err(
                        "process CPU measurement unavailable; cannot choose tuning winner".into(),
                    );
                }
                samples[index][mode_index].push(m.cpu_s);
                writeln!(log,"{}",json!({"candidate":candidate.name,"mode":mode,"repetition":repetition,"transcript_sha256":hash_bytes(&text),"parity":true,"measurement":m.json()})).map_err(err)?;
                log.flush().map_err(err)?;
            }
        }
    }
    let medians: Vec<Vec<f64>> = samples
        .iter()
        .map(|modes| modes.iter().map(|values| median(values)).collect())
        .collect();
    let mut winner = 0;
    let mut decisions = Vec::new();
    for index in 1..candidates.len() {
        let promoted = improves(&medians[winner], &medians[index])
            && medians[index]
                .iter()
                .zip(&medians[0])
                .all(|(new, baseline)| *new <= baseline * 1.05);
        decisions.push(json!({"incumbent":candidates[winner].name,"challenger":candidates[index].name,"promoted":promoted,
            "geometric_mean_cpu_ratio":geometric_mean(&medians[index])/geometric_mean(&medians[winner]),
            "mode_cpu_ratios":medians[index].iter().zip(&medians[winner]).map(|(a,b)|a/b).collect::<Vec<_>>() }));
        if promoted {
            winner = index;
        }
    }
    let chosen = &candidates[winner];
    let directory = c.artifacts.join("winner");
    fs::create_dir_all(&directory).map_err(err)?;
    fs::copy(&chosen.binary, directory.join("isosyll")).map_err(err)?;
    let summary = json!({"exploratory":true,"publishable_receipt":null,"winner":chosen.name,"winner_binary":directory.join("isosyll"),
        "winner_sha256":hash_file(&directory.join("isosyll"))?,"modes":MODES,"repetitions":5,"all_transcripts_identical":true,
        "criterion":"at least 3% lower geometric mean process CPU; no mode more than 5% slower; retain simpler incumbent otherwise",
        "timing_scope":"complete CLI process including model load","median_process_cpu_s":candidates.iter().zip(&medians).map(|(c,m)|json!({"candidate":c.name,"cpu_s_by_mode":m})).collect::<Vec<_>>(),
        "decisions":decisions,"observed_threads":null,"cap_hits":null,"chunk_percentiles":null,"watts":null,"joules":null});
    write_json(&c.artifacts.join("summary.json"), &summary)?;
    println!(
        "exploratory winning build: {} ({})",
        chosen.name,
        directory.join("isosyll").display()
    );
    Ok(())
}

fn run(c: Config) -> Result<()> {
    if !cfg!(target_os = "macos") {
        return Err("native Mac tuning requires macOS; replay TUI remains portable".into());
    }
    c.guard()?;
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
            &json!({"exploratory":true,"publishable_receipt":null,"binary":binary,"binary_sha256":hash_file(&binary)?,"model_manifest_sha256":hash_file(&c.model.join("MANIFEST"))?,"audio":audio,"audio_sha256":hash_file(&audio)?,"transcript_sha256":hash_bytes(&text),"measurement":measurement.json(),"wakeups_scope":"actual cumulative process counters at sample times; final interval may be unobserved"}),
        )?;
        return Ok(());
    }
    let fixtures = validate_fixtures(&c)?;
    let expected = baseline(&c)?;
    let compiler = query("rustup", &["run", TOOLCHAIN, "rustc", "-vV"], &c.repo)?;
    if !compiler.starts_with("rustc 1.95.0 ") || !compiler.contains("host: aarch64-apple-darwin") {
        return Err("pinned compiler/host differs".into());
    }
    if c.action != "compare" {
        let source = query("git", &["diff", "--binary", "HEAD"], &c.repo)?;
        fs::write(c.artifacts.join("source.diff"), &source).map_err(err)?;
        write_json(
            &c.artifacts.join("run.json"),
            &json!({"exploratory":true,"publishable_receipt":null,"compiler":compiler,"target":TARGET,"harness_build":run_info::build_identity(),"fixtures":fixtures.identities,"model":c.model,"model_manifest_sha256":hash_file(&c.model.join("MANIFEST"))?,"baseline":c.baseline,"baseline_binary_sha256":hash_file(&c.baseline.join("isosyll"))?,"baseline_transcript_sha256":expected.iter().map(|(mode,text)|(mode.clone(),hash_bytes(text))).collect::<BTreeMap<_,_>>(),"source_diff_sha256":hash_bytes(source.as_bytes()),"resource_limits":{"target_bytes":8u64*1024*1024*1024,"minimum_free_bytes":24u64*1024*1024*1024}}),
        )?;
    }
    let mut candidates = if c.action == "compare" {
        existing_candidates(&c)?
    } else {
        vec![
            build(&c, "portable-thin", "thin", "", "none")?,
            build(&c, "native-thin", "thin", "-Ctarget-cpu=native", "none")?,
            build(&c, "native-fat", "fat", "-Ctarget-cpu=native", "none")?,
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn promotion_requires_gain_and_each_mode_guard() {
        assert!(!improves(&[1.0, 1.0, 1.0], &[0.98, 0.98, 0.98]));
        assert!(improves(&[1.0, 1.0, 1.0], &[0.96, 0.96, 0.96]));
        assert!(!improves(&[1.0, 1.0, 1.0], &[0.80, 0.80, 1.051]));
    }
    #[test]
    fn parity_excludes_measurement_fields_but_preserves_stream_bytes() {
        assert_eq!(
            transcript("live", br#"{"text":"A","wall_s":1}"#).expect("test fixture"),
            transcript("live", br#"{"text":"A","wall_s":2}"#).expect("test fixture")
        );
        assert_ne!(
            transcript("stream", b"A\n").expect("test fixture"),
            transcript("stream", b"A").expect("test fixture")
        );
        assert!(transcript("final", br#"{"wall_s":1}"#).is_err());
    }
}
