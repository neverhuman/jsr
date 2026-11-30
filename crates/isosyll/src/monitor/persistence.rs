//! Private, application-managed JSONL files. Persistence errors never stop recognition.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use super::types::{ResourceSnapshot, ResourceTotals, ENERGY_SCOPE};

pub(super) const SCHEMA: &str = "isosyll.metrics/v1";
pub(super) const ROTATE_BYTES: u64 = 8 * 1_024 * 1_024;
const RETAIN_BYTES: u64 = 256 * 1_024 * 1_024;
const RETAIN_MS: u64 = 30 * 24 * 60 * 60 * 1_000;
pub(super) const MAX_LINE_BYTES: usize = 16 * 1_024;

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum Record {
    Session {
        schema: String,
        id: String,
        started_unix_ms: u64,
        energy_scope: String,
        part: u32,
    },
    Sample {
        snapshot: Box<ResourceSnapshot>,
    },
    Summary {
        totals: ResourceTotals,
        complete: bool,
    },
}

pub(super) fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

pub fn metrics_directory() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    #[cfg(target_os = "macos")]
    {
        home.map(|p| p.join("Library/Logs/isosyll/metrics"))
    }
    #[cfg(not(target_os = "macos"))]
    {
        std::env::var_os("XDG_STATE_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .or_else(|| home.map(|p| p.join(".local/state")))
            .map(|p| p.join("isosyll/metrics"))
    }
}

pub(super) fn managed_name(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let Some(stem) = name
        .strip_prefix("isosyll-")
        .and_then(|s| s.strip_suffix(".jsonl"))
    else {
        return false;
    };
    let pieces: Vec<&str> = stem.split('-').collect();
    pieces.len() == 4
        && pieces
            .iter()
            .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
}

pub(super) fn lock(file: &File) -> std::io::Result<()> {
    // SAFETY: flock receives a live descriptor and constant nonblocking lock flags.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

pub(super) fn line(reader: &mut impl BufRead) -> std::io::Result<Option<Vec<u8>>> {
    let mut bytes = Vec::new();
    let read = reader
        .take((MAX_LINE_BYTES + 1) as u64)
        .read_until(b'\n', &mut bytes)?;
    if read == 0 {
        return Ok(None);
    }
    if bytes.len() > MAX_LINE_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "oversized metrics record",
        ));
    }
    Ok(Some(bytes))
}

pub(super) fn header(path: &Path) -> std::io::Result<(String, u64)> {
    let mut reader = BufReader::new(File::open(path)?);
    let bytes = line(&mut reader)?
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "empty metrics log"))?;
    match serde_json::from_slice::<Record>(&bytes)? {
        Record::Session {
            schema,
            id,
            started_unix_ms,
            ..
        } if schema == SCHEMA => Ok((id, started_unix_ms)),
        _ => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "unrecognized metrics log",
        )),
    }
}

pub(super) fn prune(directory: &Path, now_ms: u64) -> std::io::Result<()> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        let path = entry.path();
        if !managed_name(&path) || !entry.file_type()?.is_file() {
            continue;
        }
        let metadata = entry.metadata()?;
        // Names alone cannot authorize deletion. Require our on-disk schema as well.
        if let Ok((_, started)) = header(&path) {
            files.push((started, metadata.len(), path));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
    let mut total: u64 = files.iter().map(|(_, size, _)| *size).sum();
    for (started, size, path) in files {
        if now_ms.saturating_sub(started) <= RETAIN_MS && total <= RETAIN_BYTES {
            continue;
        }
        let Ok(file) = OpenOptions::new().read(true).write(true).open(&path) else {
            continue;
        };
        if lock(&file).is_err() {
            continue;
        }
        if std::fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(size);
        }
    }
    Ok(())
}

pub(super) struct Persistence {
    directory: PathBuf,
    id: String,
    started_ms: u64,
    part: u32,
    writer: BufWriter<File>,
    bytes: u64,
    rotate_bytes: u64,
    last_flush_ns: u64,
    pub path: PathBuf,
}

impl Persistence {
    pub fn create(directory: PathBuf) -> std::io::Result<Self> {
        std::fs::create_dir_all(&directory)?;
        let started_ms = unix_ms();
        prune(&directory, started_ms)?;
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos() as u64)
            .saturating_add(NEXT.fetch_add(1, Ordering::Relaxed));
        let id = format!("{started_ms}-{}-{nonce}", std::process::id());
        let path = directory.join(format!("isosyll-{id}-0000.jsonl"));
        let writer = Self::open(&path)?;
        let mut persistence = Self {
            directory,
            id,
            started_ms,
            part: 0,
            writer,
            bytes: 0,
            rotate_bytes: ROTATE_BYTES,
            last_flush_ns: 0,
            path,
        };
        persistence.write_header()?;
        Ok(persistence)
    }

    fn open(path: &Path) -> std::io::Result<BufWriter<File>> {
        use std::os::unix::fs::OpenOptionsExt;
        let file = OpenOptions::new()
            .write(true)
            .read(true)
            .create_new(true)
            .mode(0o600)
            .open(path)?;
        lock(&file)?;
        Ok(BufWriter::with_capacity(64 * 1_024, file))
    }

    fn write_header(&mut self) -> std::io::Result<()> {
        self.write(&Record::Session {
            schema: SCHEMA.into(),
            id: self.id.clone(),
            started_unix_ms: self.started_ms,
            energy_scope: ENERGY_SCOPE.into(),
            part: self.part,
        })
    }

    fn write(&mut self, record: &Record) -> std::io::Result<()> {
        let mut bytes = serde_json::to_vec(record)?;
        bytes.push(b'\n');
        self.writer.write_all(&bytes)?;
        self.bytes += bytes.len() as u64;
        Ok(())
    }

    fn ensure_room(&mut self, record: &Record) -> std::io::Result<()> {
        let record_bytes = serde_json::to_vec(record)?.len() as u64 + 1;
        if self.bytes + record_bytes > self.rotate_bytes {
            self.writer.flush()?;
            self.part = self
                .part
                .checked_add(1)
                .ok_or_else(|| std::io::Error::other("metrics rotation limit reached"))?;
            let path = self
                .directory
                .join(format!("isosyll-{}-{:04}.jsonl", self.id, self.part));
            let writer = Self::open(&path)?;
            // The closed rotation is eligible for retention. Only the actively
            // written file stays locked; long sessions must not accumulate FDs
            // or prevent their own old history from being pruned.
            drop(
                std::mem::replace(&mut self.writer, writer)
                    .into_inner()
                    .map_err(|e| e.into_error())?,
            );
            self.path = path;
            self.bytes = 0;
            self.write_header()?;
        }
        Ok(())
    }

    pub fn sample(&mut self, snapshot: ResourceSnapshot) -> std::io::Result<()> {
        let elapsed = snapshot.elapsed_ns;
        let record = Record::Sample {
            snapshot: Box::new(snapshot),
        };
        self.ensure_room(&record)?;
        self.write(&record)?;
        if elapsed.saturating_sub(self.last_flush_ns) >= 10_000_000_000 {
            self.writer.flush()?;
            self.last_flush_ns = elapsed;
            prune(&self.directory, unix_ms())?;
        }
        Ok(())
    }

    pub fn finish(&mut self, totals: ResourceTotals, complete: bool) -> std::io::Result<()> {
        let record = Record::Summary { totals, complete };
        self.ensure_room(&record)?;
        self.write(&record)?;
        self.writer.flush()
    }

    #[cfg(test)]
    pub(super) fn set_rotation_limit(&mut self, bytes: u64) {
        self.rotate_bytes = bytes;
    }
}
