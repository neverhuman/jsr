//! Durable intent fences around model pointer publication; raw ledgers/audio are untouched.
use super::*;
pub(super) const INTENT_FILE: &str = "model-update-pending.json";

pub(super) fn pending(dir: &Path) -> Result<Option<ModelIntent>, ProfileError> {
    let path = storage::confined_path(dir, Path::new(INTENT_FILE))?;
    match fs::read(path) {
        Ok(bytes) => {
            let intent: ModelIntent = serde_json::from_slice(&bytes)?;
            if intent.schema != "isosyll.personal-model-intent/v1"
                || !intent.receipt_file.starts_with("model-activations/")
            {
                return Err(storage::invalid(
                    "unknown model publication intent; retained for explicit inspection",
                )
                .into());
            }
            let receipt = storage::confined_path(dir, Path::new(&intent.receipt_file))?;
            if sha256_hex(&fs::read(receipt)?) != intent.receipt_sha256 {
                return Err(storage::invalid("pending model publication receipt changed").into());
            }
            Ok(Some(intent))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

pub(super) fn begin(
    dir: &Path,
    intent: &ModelIntent,
    replace_pending: bool,
) -> Result<(), ProfileError> {
    let path = storage::confined_path(dir, Path::new(INTENT_FILE))?;
    let bytes = serde_json::to_vec_pretty(intent)?;
    if replace_pending {
        storage::atomic_replace(&path, &bytes)?;
    } else {
        storage::atomic_write_new(&path, &bytes)?;
    }
    Ok(())
}

pub(super) fn publish(
    dir: &Path,
    profile: &ProfileRecord,
    intent: &ModelIntent,
) -> Result<bool, ProfileError> {
    let path = storage::confined_path(dir, Path::new(INTENT_FILE))?;
    let intent_bytes = serde_json::to_vec_pretty(intent)?;
    let result = (|| -> std::io::Result<()> {
        storage::check_failure("profile_sync")?;
        let destination = storage::confined_path(dir, Path::new("profile.json"))?;
        let temporary =
            storage::confined_path(dir, Path::new(&storage::random_id(".model-profile-")?))?;
        storage::private_write_new(
            &temporary,
            &serde_json::to_vec_pretty(profile).map_err(std::io::Error::other)?,
        )?;
        fs::rename(temporary, destination)?;
        // Inject at the actual post-rename/pre-parent-fsync boundary.
        storage::check_failure("model_pointer_parent_sync")?;
        storage::sync_dir(dir)
    })();
    if let Err(error) = result {
        return Err(storage::invalid(format!("model pointer publication uncertain: {error}; intent and receipts retained; explicitly deactivate the pending profile/rate")).into());
    }
    // The pointer and its directory are now acknowledged durable. Cleanup errors
    // must not be reported as an uncommitted activation/deactivation.
    let cleanup = fs::remove_file(&path).and_then(|()| {
        storage::check_failure("model_intent_cleanup_sync")?;
        storage::sync_dir(dir)
    });
    if cleanup.is_err() {
        // Restore a fail-closed fence when possible. The caller is told that the
        // pointer committed even if this cleanup/restore cannot be acknowledged.
        if let Ok(false) = path.try_exists() {
            let _restoration = storage::atomic_write_new(&path, &intent_bytes);
        }
        // An existing or unreadable fence remains fail-closed.
        return Ok(true);
    }
    Ok(false)
}
