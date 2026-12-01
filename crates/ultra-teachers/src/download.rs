//! Resumable Hugging Face Hub SafeTensors downloader using standard `HF_TOKEN` auth via
//! `curl -K -` (never exposing tokens in process arguments or logs), pre-download free-space
//! enforcement on the data drive, and SHA-256 `MANIFEST.sha256` verification.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::registry::TeacherModelSpec;
use crate::safetensors_io::SafeTensorsStore;
use crate::TeacherError;

/// Provenance metadata written alongside every downloaded teacher model (`model_meta.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadedModelMeta {
    pub alias: String,
    pub repo_id: String,
    pub revision: String,
    pub license: String,
    pub commercial_ok: bool,
    pub arch: String,
    pub downloaded_at_ms: u64,
    pub files: BTreeMap<String, String>,
}

/// Locate standard Hugging Face auth token without ever logging or persisting it.
pub fn resolve_hf_token(token_file: Option<&Path>) -> Option<String> {
    if let Some(p) = token_file {
        if let Ok(raw) = fs::read_to_string(p) {
            let t = raw.trim();
            if !t.is_empty() {
                return Some(t.to_owned());
            }
        }
    }
    for var in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(val) = std::env::var(var) {
            let t = val.trim();
            if !t.is_empty() {
                return Some(t.to_owned());
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(home)
            .join(".cache")
            .join("huggingface")
            .join("token");
        if let Ok(raw) = fs::read_to_string(p) {
            let t = raw.trim();
            if !t.is_empty() {
                return Some(t.to_owned());
            }
        }
    }
    None
}

/// Check available free bytes on the filesystem containing `path` using `df -Pk` (portable, safe).
pub fn available_disk_bytes(path: &Path) -> Result<u64, TeacherError> {
    let probe = existing_ancestor(path);
    let out = Command::new("df")
        .arg("-Pk")
        .arg(&probe)
        .output()
        .map_err(|e| TeacherError::Download(format!("failed to run df: {e}")))?;
    if !out.status.success() {
        return Err(TeacherError::Download("df -Pk exited non-zero".into()));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let data_line = stdout
        .lines()
        .nth(1)
        .ok_or_else(|| TeacherError::Download("unexpected df -Pk output".into()))?;
    let cols: Vec<&str> = data_line.split_whitespace().collect();
    if cols.len() < 4 {
        return Err(TeacherError::Download("malformed df -Pk columns".into()));
    }
    let avail_kib: u64 = cols[3]
        .parse()
        .map_err(|e| TeacherError::Download(format!("invalid df available KiB: {e}")))?;
    Ok(avail_kib.saturating_mul(1024))
}

fn existing_ancestor(path: &Path) -> PathBuf {
    let mut cur = path.to_path_buf();
    while !cur.exists() {
        match cur.parent() {
            Some(p) if !p.as_os_str().is_empty() => cur = p.to_path_buf(),
            _ => return PathBuf::from("/"),
        }
    }
    cur
}

#[derive(Deserialize)]
struct HfApiModel {
    sha: Option<String>,
    siblings: Option<Vec<HfSibling>>,
}

#[derive(Deserialize)]
struct HfSibling {
    rfilename: String,
}

fn curl_get_bytes(url: &str, token: Option<&str>) -> Result<Vec<u8>, TeacherError> {
    let mut cfg = format!("url = \"{url}\"\nfail-with-body\nsilent\nshow-error\nlocation\n");
    if let Some(tok) = token {
        cfg.push_str(&format!("header = \"Authorization: Bearer {tok}\"\n"));
    }
    let mut child = Command::new("curl")
        .arg("-K")
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| TeacherError::Download(format!("spawn curl: {e}")))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(cfg.as_bytes())?;
    }
    let out = child.wait_with_output()?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(TeacherError::Download(format!(
            "curl GET failed for {url}: {}",
            err.trim()
        )));
    }
    Ok(out.stdout)
}

fn curl_download_resumable(url: &str, dst: &Path, token: Option<&str>) -> Result<(), TeacherError> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    let part = dst.with_extension("part");
    let mut cfg = format!(
        "url = \"{url}\"\noutput = \"{}\"\ncontinue-at = \"-\"\nfail\nlocation\nretry = 3\nretry-delay = 2\n",
        part.display()
    );
    if let Some(tok) = token {
        cfg.push_str(&format!("header = \"Authorization: Bearer {tok}\"\n"));
    }
    let mut child = Command::new("curl")
        .arg("-K")
        .arg("-")
        .arg("--progress-bar")
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| TeacherError::Download(format!("spawn curl download: {e}")))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(cfg.as_bytes())?;
    }
    let status = child.wait()?;
    if !status.success() {
        return Err(TeacherError::Download(format!(
            "curl download failed for {url} (exit {:?})",
            status.code()
        )));
    }
    fs::rename(&part, dst)?;
    Ok(())
}

/// Compute SHA-256 hex digest of a file in streaming 1 MiB chunks.
pub fn sha256_file(path: &Path) -> Result<String, TeacherError> {
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Reject any `models_dir` residing inside a Git repository so multi-GiB weights are never
/// accidentally stored or committed in version control.
pub fn ensure_outside_git_repo(models_dir: &Path) -> Result<(), TeacherError> {
    let abs = if models_dir.is_absolute() {
        models_dir.to_path_buf()
    } else {
        std::env::current_dir()?.join(models_dir)
    };
    let mut cur = abs.as_path();
    loop {
        if cur.join(".git").exists() {
            return Err(TeacherError::Config(format!(
                "refusing to store multi-GiB teacher weights inside git repository '{}' — pass --models-dir outside git (default: /mnt/xbabe3-external/jsr/teacher-models)",
                cur.display()
            )));
        }
        match cur.parent() {
            Some(p) if !p.as_os_str().is_empty() => cur = p,
            _ => return Ok(()),
        }
    }
}

/// Download and verify a registered leaderboard model onto `models_dir/<org>__<repo>@<sha>/`.
pub fn download_model(
    spec: &TeacherModelSpec,
    models_dir: &Path,
    allow_noncommercial: bool,
    token: Option<&str>,
) -> Result<PathBuf, TeacherError> {
    download_model_with_progress(spec, models_dir, allow_noncommercial, token, &mut |_| {})
}

/// Download and verify a registered leaderboard model, reporting per-file progress messages.
pub fn download_model_with_progress(
    spec: &TeacherModelSpec,
    models_dir: &Path,
    allow_noncommercial: bool,
    token: Option<&str>,
    on_progress: &mut dyn FnMut(&str),
) -> Result<PathBuf, TeacherError> {
    ensure_outside_git_repo(models_dir)?;
    if !spec.commercial_ok && !allow_noncommercial {
        return Err(TeacherError::License(format!(
            "{} ({}) is licensed {} — pass --allow-noncommercial for personal non-commercial use",
            spec.alias, spec.repo_id, spec.license
        )));
    }

    fs::create_dir_all(models_dir)?;
    let need_bytes = (spec.approx_bytes() as f64 * 1.5) as u64;
    let avail_bytes = available_disk_bytes(models_dir)?;
    if avail_bytes < need_bytes {
        return Err(TeacherError::DiskSpace {
            path: models_dir.display().to_string(),
            need_bytes,
            avail_bytes,
        });
    }

    let api_url = format!("https://huggingface.co/api/models/{}", spec.repo_id);
    let api_bytes = curl_get_bytes(&api_url, token)?;
    let info: HfApiModel = serde_json::from_slice(&api_bytes)?;
    let rev = info.sha.unwrap_or_else(|| "main".to_owned());
    let short_rev = &rev[..rev.len().min(12)];

    let available_files: Vec<String> = info
        .siblings
        .unwrap_or_default()
        .into_iter()
        .map(|s| s.rfilename)
        .collect();

    let files_to_fetch: Vec<String> = if !spec.required_files.is_empty() {
        spec.required_files
            .iter()
            .filter(|f| available_files.iter().any(|a| a == **f))
            .map(|s| (*s).to_owned())
            .collect()
    } else {
        available_files
            .iter()
            .filter(|f| {
                !f.contains('/')
                    && (f.ends_with(".safetensors") || f.ends_with(".json") || f.ends_with(".txt"))
            })
            .cloned()
            .collect()
    };

    if files_to_fetch.is_empty() {
        return Err(TeacherError::Download(format!(
            "no matching SafeTensors/config files found in {}",
            spec.repo_id
        )));
    }

    let dest_dir = models_dir.join(format!("{}@{}", spec.dir_prefix(), short_rev));
    fs::create_dir_all(&dest_dir)?;

    let mut manifest = BTreeMap::new();
    let total = files_to_fetch.len();
    for (idx, rel) in files_to_fetch.iter().enumerate() {
        let target = dest_dir.join(rel);
        if !target.is_file() {
            let url = format!(
                "https://huggingface.co/{}/resolve/{}/{}",
                spec.repo_id, rev, rel
            );
            on_progress(&format!(
                "Pulling {}/{}: {} ({:.2} GiB)…",
                idx + 1,
                total,
                rel,
                spec.approx_gib
            ));
            eprintln!(
                "[ultra-teacher] downloading {} -> {}",
                rel,
                target.display()
            );
            curl_download_resumable(&url, &target, token)?;
        }
        let digest = sha256_file(&target)?;
        manifest.insert(rel.clone(), digest);
    }

    on_progress(&format!(
        "Verifying SafeTensors headers for {}…",
        spec.alias
    ));
    // Validate SafeTensors headers immediately so broken downloads fail loud & early.
    let store = SafeTensorsStore::open(&dest_dir)?;
    eprintln!(
        "[ultra-teacher] verified {} SafeTensors tensors in {}",
        store.tensors.len(),
        dest_dir.display()
    );

    let mut manifest_txt = String::new();
    for (rel, digest) in &manifest {
        manifest_txt.push_str(&format!("{digest}  {rel}\n"));
    }
    fs::write(dest_dir.join("MANIFEST.sha256"), manifest_txt)?;

    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let meta = DownloadedModelMeta {
        alias: spec.alias.to_owned(),
        repo_id: spec.repo_id.to_owned(),
        revision: rev,
        license: spec.license.to_owned(),
        commercial_ok: spec.commercial_ok,
        arch: spec.arch.as_str().to_owned(),
        downloaded_at_ms: now_ms,
        files: manifest,
    };
    fs::write(
        dest_dir.join("model_meta.json"),
        serde_json::to_vec_pretty(&meta)?,
    )?;

    // Record pointer `<models_dir>/<alias>.current` pointing to exact pinned directory name.
    let ptr_name = dest_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    fs::write(
        models_dir.join(format!("{}.current", spec.alias)),
        format!("{ptr_name}\n"),
    )?;

    Ok(dest_dir)
}

/// Find the latest downloaded pinned directory for `spec` under `models_dir`.
pub fn locate_downloaded_model(spec: &TeacherModelSpec, models_dir: &Path) -> Option<PathBuf> {
    let ptr = models_dir.join(format!("{}.current", spec.alias));
    if let Ok(raw) = fs::read_to_string(&ptr) {
        let rel = raw.trim();
        let candidate = models_dir.join(rel);
        if candidate.join("model_meta.json").is_file() {
            return Some(candidate);
        }
    }
    let prefix = format!("{}@", spec.dir_prefix());
    let Ok(entries) = fs::read_dir(models_dir) else {
        return None;
    };
    entries.filter_map(|e| e.ok()).map(|e| e.path()).find(|p| {
        p.is_dir()
            && p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with(&prefix))
            && p.join("model_meta.json").is_file()
    })
}
