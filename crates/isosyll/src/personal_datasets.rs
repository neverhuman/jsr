//! Durable portable exports. Original capture files and previous datasets stay intact.
use super::*;
use std::path::Path;

pub(super) fn export(
    ledger: &ProfileLedger,
    store: &ProfileStore,
    profile: &str,
    id: &str,
    explicit_out: Option<&Path>,
) -> Result<ultra_personal::SnapshotSummary, String> {
    if !ultra_personal::storage::safe_name(id) {
        return Err("invalid snapshot identifier".into());
    }
    let default_out = store.root().join("datasets").join(profile).join(id);
    let out = explicit_out.unwrap_or(&default_out);
    let receipt = ultra_personal::storage::confined_path(
        store.root(),
        Path::new(&format!("receipts/{profile}/{id}.json")),
    )
    .map_err(|error| error.to_string())?;
    if explicit_out.is_none() && receipt.try_exists().map_err(|error| error.to_string())? {
        return Err("dataset receipt already exists; choose a new snapshot ID".into());
    }
    let inventory = if explicit_out.is_none() {
        let inventory = ultra_personal::inventory::inspect_profile(ledger.profile_dir())
            .map_err(|error| error.to_string())?;
        if inventory.recorded_clips == 0 {
            return Err("No durable recordings exist in this profile".into());
        }
        Some(inventory)
    } else {
        None
    };
    let summary = ledger
        .export_portable_snapshot(id, out)
        .map_err(|error| error.to_string())?;
    if let Some(inventory) = inventory {
        let manifest = fs::read(out.join("MANIFEST.json")).map_err(|error| error.to_string())?;
        let executable = std::env::current_exe().map_err(|error| error.to_string())?;
        let binary = fs::read(&executable).map_err(|error| error.to_string())?;
        let body = serde_json::json!({
            "schema":"isosyll.personal-dataset-receipt/v1","dataset_id":id,"dataset_path":out,
            "profile_id":profile,"source_profile_dir":ledger.profile_dir(),
            "manifest_sha256":ultra_personal::sha256_hex(&manifest),
            "ledger_sha256":inventory.ledger_sha256,"ledger_head":inventory.ledger_head,
            "recorded_clips":inventory.recorded_clips,"active_captures":inventory.active_captures,
            "withdrawn_captures":inventory.withdrawn_captures,"wav_files":inventory.wav_files,
            "recording_file_bytes":inventory.recording_file_bytes,"pcm_samples":inventory.pcm_samples,
            "audio_seconds":inventory.audio_seconds,"eligible_captures":summary.total_captures,
            "eligible_counts_by_split":summary.counts_by_split,"eligible_counts_by_rate":summary.counts_by_rate,
            "executable":executable,"executable_sha256":ultra_personal::sha256_hex(&binary),
            "created_at_ms":ultra_personal::storage::unix_ms().map_err(|error| error.to_string())?,
            "original_recordings_retained":true,
        });
        let parent = receipt
            .parent()
            .ok_or("receipt requires a parent directory")?;
        ultra_personal::storage::private_dir(parent).map_err(|error| error.to_string())?;
        ultra_personal::storage::private_write_new(
            &receipt,
            &serde_json::to_vec_pretty(&body).map_err(|error| error.to_string())?,
        )
        .map_err(|error| {
            format!(
                "dataset retained at {}; receipt publication failed: {error}",
                out.display()
            )
        })?;
        ultra_personal::storage::sync_dir(parent).map_err(|error| error.to_string())?;
    }
    Ok(summary)
}
