//! CLI paths and task-local disk-budget admission checks.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use super::{err, Result};

pub(super) struct Config {
    pub(super) action: String,
    pub(super) repo: PathBuf,
    pub(super) model: PathBuf,
    pub(super) fixtures: PathBuf,
    pub(super) baseline: PathBuf,
    pub(super) artifacts: PathBuf,
    pub(super) binary: Option<PathBuf>,
    pub(super) audio: Option<PathBuf>,
}

impl Config {
    pub(super) fn parse() -> Result<Option<Self>> {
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
        let baseline = take("--baseline", run.join("baseline-pinned"))
            .canonicalize()
            .map_err(err)?;
        let artifacts = take("--artifacts", run.join("tuning-pinned"));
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

    pub(super) fn target(&self) -> PathBuf {
        self.repo.join("target")
    }

    pub(super) fn guard(&self) -> Result<()> {
        let size = tree_bytes(&self.target())?;
        if size > 8 * 1024 * 1024 * 1024 {
            return Err(format!(
                "STOP resource limit: target has {size} bytes (>8 GiB)"
            ));
        }
        #[cfg(unix)]
        {
            let info = nix::sys::statvfs::statvfs(&self.repo).map_err(err)?;
            let free = u128::from(info.blocks_available()) * u128::from(info.fragment_size());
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
