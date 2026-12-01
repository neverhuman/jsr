//! Read-only profile inventory; listing data never acquires a writer or repairs it.
use super::*;

pub(super) fn show(store: &ProfileStore, json: bool) -> Result<(), String> {
    let profiles = store.list_profiles().map_err(|error| error.to_string())?;
    let mut rows = Vec::new();
    let mut unavailable = false;
    for profile in profiles {
        let dir = store
            .profile_dir(&profile.profile_id)
            .map_err(|error| error.to_string())?;
        match ultra_personal::inventory::inspect_profile(&dir) {
            Ok(inventory) => {
                if !json {
                    println!("{}\t{}\tretained={} active={} withdrawn={}\t{:.2} audio seconds\t{} WAV file bytes",
                        profile.profile_id, profile.device.device_name, inventory.recorded_clips,
                        inventory.active_captures, inventory.withdrawn_captures,
                        inventory.audio_seconds, inventory.recording_file_bytes);
                    println!("  Data: {}", dir.display());
                }
                rows.push(serde_json::json!({
                    "status": "verified", "profile_id":profile.profile_id,
                    "speaker_id":profile.speaker_id,"device_name":profile.device.device_name,
                    "device_id":profile.device.device_id,"chain_revision_id":profile.chain_revision_id,
                    "active_models":profile.active_models,"data_root":store.root(),"profile_dir":dir,
                    "total_captures":inventory.active_captures,"total_voiced_sec":inventory.total_voiced_sec,
                    "counts_by_rate":inventory.counts_by_rate,"counts_by_split":inventory.counts_by_split,
                    "recorded_clips":inventory.recorded_clips,"withdrawn_captures":inventory.withdrawn_captures,
                    "wav_files":inventory.wav_files,"recording_file_bytes":inventory.recording_file_bytes,
                    "pcm_samples":inventory.pcm_samples,"audio_seconds":inventory.audio_seconds,
                    "unreferenced_wavs":inventory.unreferenced_wavs,"ledger_sha256":inventory.ledger_sha256,
                    "ledger_head":inventory.ledger_head,
                }));
            }
            Err(error) => {
                unavailable = true;
                if !json {
                    eprintln!(
                        "{}\tUNAVAILABLE: {error}\n  Data: {}",
                        profile.profile_id,
                        dir.display()
                    );
                }
                rows.push(
                    serde_json::json!({"status":"unavailable","profile_id":profile.profile_id,
                    "profile_dir":dir,"error":error.to_string()}),
                );
            }
        }
    }
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&rows).map_err(|error| error.to_string())?
        );
    } else if rows.is_empty() {
        println!(
            "No microphone profiles found in {}. Start capture with isosyll tui --train.",
            store.root().display()
        );
    }
    if unavailable {
        Err("Some profile totals are unavailable; no data was changed".into())
    } else {
        Ok(())
    }
}
