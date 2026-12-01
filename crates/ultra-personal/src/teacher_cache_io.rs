//! Strict cache reads and private, serialized append-only teacher evidence writes.
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use super::{TeacherCheckRecord, TEACHER_CHECK_SCHEMA};

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn reject_symlinks(path: &Path) -> io::Result<()> {
    let mut current = PathBuf::new();
    for component in path.components() {
        current.push(component.as_os_str());
        match fs::symlink_metadata(&current) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                return Err(invalid("symlinks are forbidden in teacher cache paths"));
            }
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

fn parse_records(raw: &str) -> io::Result<Vec<TeacherCheckRecord>> {
    if !raw.is_empty() && !raw.ends_with('\n') {
        return Err(invalid("teacher cache has a truncated final row"));
    }
    let mut records = Vec::new();
    for (index, line) in raw.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let record: TeacherCheckRecord = serde_json::from_str(line).map_err(|error| {
            invalid(format!("invalid teacher cache row {}: {error}", index + 1))
        })?;
        if record.schema != TEACHER_CHECK_SCHEMA {
            return Err(invalid(format!(
                "unsupported teacher cache schema at row {}",
                index + 1
            )));
        }
        records.push(record);
    }
    Ok(records)
}

pub(super) fn read_records(path: &Path) -> io::Result<Vec<TeacherCheckRecord>> {
    reject_symlinks(path)?;
    match fs::symlink_metadata(path) {
        Ok(metadata) if !metadata.is_file() => Err(invalid("teacher cache must be a regular file")),
        Ok(_) => parse_records(&fs::read_to_string(path)?),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(error) => Err(error),
    }
}

pub(super) fn append_record(
    path: &Path,
    record: &TeacherCheckRecord,
) -> io::Result<Vec<TeacherCheckRecord>> {
    // Validate the exact serialization before creating a file; nonfinite numeric
    // values serialize as null and must not create an unreadable cache row.
    let mut line = serde_json::to_string(record).map_err(|error| invalid(error.to_string()))?;
    line.push('\n');
    parse_records(&line)?;
    reject_symlinks(path)?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if !parent.exists() {
        let mut builder = DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        builder.mode(0o700);
        builder.create(parent)?;
    }
    reject_symlinks(path)?;
    match fs::symlink_metadata(path) {
        Ok(metadata) if !metadata.is_file() => {
            return Err(invalid("teacher cache must be a regular file"))
        }
        Ok(_) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    let mut options = OpenOptions::new();
    options.create(true).append(true).read(true);
    #[cfg(unix)]
    options.mode(0o600);
    let mut file = options.open(path)?;
    file.try_lock().map_err(|error| {
        io::Error::new(
            io::ErrorKind::WouldBlock,
            format!("teacher cache is busy: {error}"),
        )
    })?;
    let path_metadata = fs::symlink_metadata(path)?;
    if !path_metadata.is_file() {
        return Err(invalid("teacher cache must remain a regular file"));
    }
    #[cfg(unix)]
    {
        let opened = file.metadata()?;
        if opened.dev() != path_metadata.dev() || opened.ino() != path_metadata.ino() {
            return Err(invalid("teacher cache changed while opening"));
        }
    }
    let mut raw = String::new();
    file.read_to_string(&mut raw)?;
    let mut records = parse_records(&raw)?;
    #[cfg(unix)]
    file.set_permissions(fs::Permissions::from_mode(0o600))?;
    // Failed writes/syncs remain visible on disk and are never truncated or
    // deleted. A partial row makes later reads/appends refuse the cache.
    file.write_all(line.as_bytes())?;
    file.sync_all()?;
    File::open(parent)?.sync_all()?;
    records.push(record.clone());
    Ok(records)
}
