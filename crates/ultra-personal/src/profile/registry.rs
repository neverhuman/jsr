//! Private profile registry writes protected by the profile writer lease.
use super::*;

/// Filesystem registry managing strictly isolated per-microphone profiles.
#[derive(Debug, Clone)]
pub struct ProfileStore {
    root: PathBuf,
}

impl ProfileStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Resolve default personal data root: `$ISOSYLL_PERSONAL_DIR` -> OS standard user data dir.
    pub fn default_root() -> PathBuf {
        if let Ok(p) = std::env::var("ISOSYLL_PERSONAL_DIR") {
            if !p.trim().is_empty() {
                return PathBuf::from(p);
            }
        }
        #[cfg(target_os = "macos")]
        {
            if let Ok(home) = std::env::var("HOME") {
                return PathBuf::from(home)
                    .join("Library")
                    .join("Application Support")
                    .join("isosyll")
                    .join("personal");
            }
        }
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("isosyll").join("personal");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("isosyll")
                .join("personal");
        }
        PathBuf::from(".isosyll-personal")
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn profiles_dir(&self) -> PathBuf {
        self.root.join("profiles")
    }

    pub fn profile_dir(&self, profile_id: &str) -> Result<PathBuf, ProfileError> {
        validate_profile_id(profile_id)?;
        Ok(self.profiles_dir().join(profile_id))
    }

    /// Save `profile.json` atomically (`tmp` + `rename`) and ensure profile subdirectories exist.
    pub fn save_profile(&self, record: &ProfileRecord) -> Result<PathBuf, ProfileError> {
        let dir = self.profile_dir(&record.profile_id)?;
        let _lease = storage::WriterLease::acquire(&dir)?;
        self.write_profile(record)
    }

    /// Write under the caller's existing exclusive profile writer lease.
    pub fn save_profile_locked(
        &self,
        record: &ProfileRecord,
        ledger: &crate::ledger::ProfileLedger,
    ) -> Result<PathBuf, ProfileError> {
        let dir = self.profile_dir(&record.profile_id)?;
        if ledger.profile_dir() != dir {
            return Err(ProfileError::InvalidId(record.profile_id.clone()));
        }
        ledger
            .ensure_certain()
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        self.write_profile(record)
    }

    pub(super) fn write_profile(&self, record: &ProfileRecord) -> Result<PathBuf, ProfileError> {
        let dir = self.profile_dir(&record.profile_id)?;
        storage::private_dir(&dir.join("audio").join("pcm16k"))?;
        storage::private_dir(&dir.join("snapshots"))?;
        storage::private_dir(&dir.join("gens"))?;
        let path = storage::confined_path(&dir, Path::new("profile.json"))?;
        if path.exists() {
            let previous = self.load_profile(&record.profile_id)?;
            if previous.device != record.device
                || previous.speaker_id != record.speaker_id
                || previous.chain_revision_id != record.chain_revision_id
            {
                return Err(storage::invalid(
                    "profile identifier collision; existing profile retained",
                )
                .into());
            }
        }
        storage::check_failure("profile_sync")?;
        storage::atomic_replace(&path, &serde_json::to_vec_pretty(record)?)?;
        Ok(dir)
    }

    pub fn load_profile(&self, profile_id: &str) -> Result<ProfileRecord, ProfileError> {
        let dir = self.profile_dir(profile_id)?;
        let path = storage::confined_path(&dir, Path::new("profile.json"))?;
        if !path.exists() {
            return Err(ProfileError::NotFound(profile_id.to_owned()));
        }
        let bytes = fs::read(path)?;
        let record: ProfileRecord = serde_json::from_slice(&bytes)?;
        if record.schema_version != 1
            || record.profile_id != profile_id
            || record.device.chain_revision_id() != record.chain_revision_id
        {
            return Err(ProfileError::InvalidId(profile_id.to_owned()));
        }
        Ok(record)
    }

    pub fn list_profiles(&self) -> Result<Vec<ProfileRecord>, ProfileError> {
        let dir = storage::confined_path(&self.root, Path::new("profiles"))?;
        if !dir.exists() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            if entry.file_type()?.is_symlink() {
                return Err(std::io::Error::other("symlink profile directory refused").into());
            }
            if !entry.file_type()?.is_dir() {
                return Err(std::io::Error::other("unexpected file in profile registry").into());
            }
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| ProfileError::InvalidId("non-UTF8 profile identity".into()))?;
            out.push(self.load_profile(&name)?);
        }

        out.sort_by(|a, b| a.profile_id.cmp(&b.profile_id));
        Ok(out)
    }

    /// Read-only, exact capture-chain lookup. Ambiguous identities never select by list order.
    pub fn find_matching_profile(
        &self,
        device: &DeviceIdentity,
        speaker_id: Option<&str>,
    ) -> Result<Option<ProfileRecord>, ProfileError> {
        if device
            .device_id
            .as_deref()
            .is_none_or(|id| id.trim().is_empty())
        {
            return Err(storage::invalid("stable microphone identity is required").into());
        }
        let revision = device.chain_revision_id();
        let mut found = None;
        for profile in self.list_profiles()? {
            if speaker_id.is_some_and(|speaker| profile.speaker_id != speaker) {
                continue;
            }
            if profile.chain_revision_id == revision {
                if profile.device != *device {
                    return Err(storage::invalid("microphone chain hash collision").into());
                }
                if found.is_some() {
                    return Err(storage::invalid(
                        "ambiguous exact microphone profiles; choose --profile",
                    )
                    .into());
                }
                found = Some(profile);
            }
        }
        Ok(found)
    }

    /// Find an existing profile matching exact L1 `chain_revision_id`, or create a new isolated one.
    pub fn open_or_create_for_device(
        &self,
        speaker_id: &str,
        device: DeviceIdentity,
        now_ms: u64,
    ) -> Result<ProfileRecord, ProfileError> {
        if device
            .device_id
            .as_ref()
            .is_none_or(|id| id.trim().is_empty())
        {
            return Err(ProfileError::InvalidId(
                "stable microphone hardware identity is unavailable".into(),
            ));
        }
        if let Some(profile) = self.find_matching_profile(&device, Some(speaker_id))? {
            return Ok(profile);
        }
        let rec = ProfileRecord::new(speaker_id, device, now_ms);
        let dir = self.profile_dir(&rec.profile_id)?;
        let _lease = storage::WriterLease::acquire(&dir)?;
        if dir.join("profile.json").try_exists()? {
            let existing = self.load_profile(&rec.profile_id)?;
            if existing.speaker_id == rec.speaker_id
                && existing.device == rec.device
                && existing.chain_revision_id == rec.chain_revision_id
            {
                return Ok(existing);
            }
            return Err(storage::invalid(
                "profile identifier collision; existing profile retained",
            )
            .into());
        }
        self.write_profile(&rec)?;
        Ok(rec)
    }
}
