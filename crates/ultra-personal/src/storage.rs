//! Private, exclusive and durable filesystem operations used by personal data writers.
#![forbid(unsafe_code)]

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};

#[cfg(test)]
thread_local! { static FAIL_NEXT: std::cell::RefCell<Option<&'static str>> = const { std::cell::RefCell::new(None) }; }

#[cfg(test)]
pub(crate) fn fail_next(stage: &'static str) {
    FAIL_NEXT.with(|s| *s.borrow_mut() = Some(stage));
}

pub(crate) fn check_failure(stage: &str) -> io::Result<()> {
    #[cfg(test)]
    if FAIL_NEXT.with(|s| {
        if *s.borrow() == Some(stage) {
            s.borrow_mut().take();
            true
        } else {
            false
        }
    }) {
        return Err(io::Error::other(format!("injected {stage} failure")));
    }
    let _ = stage;
    Ok(())
}

pub fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

pub fn safe_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name != "."
        && !name.contains("..")
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

/// OS randomness, independent of metadata timestamps or monotonic session deadlines.
pub fn random_id(prefix: &str) -> io::Result<String> {
    let mut bytes = [0u8; 16];
    File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    Ok(format!(
        "{prefix}{}",
        bytes.iter().map(|b| format!("{b:02x}")).collect::<String>()
    ))
}

pub fn unix_ms() -> io::Result<u64> {
    let elapsed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(io::Error::other)?;
    u64::try_from(elapsed.as_millis()).map_err(io::Error::other)
}

/// Refuse symlinks in every existing component; relative paths may contain only normal names.
pub fn confined_path(root: &Path, relative: &Path) -> io::Result<PathBuf> {
    if relative.as_os_str().is_empty()
        || relative
            .components()
            .any(|c| !matches!(c, Component::Normal(_)))
    {
        return Err(invalid("unsafe relative personal-data path"));
    }
    reject_symlinks(root)?;
    let path = root.join(relative);
    reject_symlinks(&path)?;
    Ok(path)
}

fn reject_symlinks(path: &Path) -> io::Result<()> {
    let mut current = PathBuf::new();
    for component in path.components() {
        current.push(component.as_os_str());
        match fs::symlink_metadata(&current) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(invalid("symlinks are forbidden in personal-data paths"))
            }
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

pub fn private_dir(path: &Path) -> io::Result<()> {
    reject_symlinks(path)?;
    if !path.exists() {
        if let Some(parent) = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty() && !p.exists())
        {
            private_dir(parent)?;
        }
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        builder.mode(0o700);
        match builder.create(path) {
            Ok(()) => {
                let parent = path
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new("."));
                sync_dir(parent)?;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    if !path.is_dir() {
        return Err(invalid("personal-data directory is not a directory"));
    }
    #[cfg(unix)]
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    Ok(())
}

pub fn sync_dir(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

pub fn private_write_new(path: &Path, bytes: &[u8]) -> io::Result<()> {
    reject_symlinks(path)?;
    let mut options = OpenOptions::new();
    options.create_new(true).write(true);
    #[cfg(unix)]
    options.mode(0o600);
    let mut file = options.open(path)?;
    if let Err(error) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        fs::remove_file(path)?;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        sync_dir(parent)?;
        return Err(error);
    }
    Ok(())
}

/// Publish a complete new file without replacing any existing destination.
pub fn atomic_write_new(path: &Path, bytes: &[u8]) -> io::Result<()> {
    reject_symlinks(path)?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let temporary = parent.join(random_id(".tmp_")?);
    private_write_new(&temporary, bytes)?;
    if let Err(error) = fs::hard_link(&temporary, path) {
        fs::remove_file(&temporary)?;
        sync_dir(parent)?;
        return Err(error);
    }
    fs::remove_file(&temporary)?;
    sync_dir(parent)
}

pub fn atomic_replace(path: &Path, bytes: &[u8]) -> io::Result<()> {
    reject_symlinks(path)?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    private_dir(parent)?;
    let temporary = parent.join(random_id(".tmp_")?);
    private_write_new(&temporary, bytes)?;
    if let Err(error) = fs::rename(&temporary, path) {
        fs::remove_file(&temporary)?;
        sync_dir(parent)?;
        return Err(error);
    }
    sync_dir(parent)
}

#[derive(Debug)]
pub struct WriterLease {
    _file: File,
}
impl WriterLease {
    pub fn acquire(profile_dir: &Path) -> io::Result<Self> {
        private_dir(profile_dir)?;
        let path = confined_path(profile_dir, Path::new(".writer.lock"))?;
        let mut options = OpenOptions::new();
        options.create(true).read(true).write(true).truncate(false);
        #[cfg(unix)]
        options.mode(0o600);
        let file = options.open(path)?;
        file.try_lock().map_err(|e| {
            io::Error::other(format!(
                "profile already has a writer or locking failed: {e}"
            ))
        })?;
        Ok(Self { _file: file })
    }
}
