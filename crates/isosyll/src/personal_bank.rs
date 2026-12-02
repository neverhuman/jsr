//! Offline bank generation and lease-protected durable appends.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use ultra_personal::{
    builtin_starter_prompts, load_personal_bank_jsonl_verified, normalise_text, storage,
    ProfileLedger, ProfileStore, PromptCategory, PromptGenerator, PromptItem, RateBucket,
};

#[derive(Default)]
struct Exclusions {
    ids: BTreeSet<String>,
    texts: BTreeSet<String>,
    grams: BTreeSet<String>,
}

impl Exclusions {
    fn add(&mut self, id: String, spoken: &str) {
        self.ids.insert(id);
        self.texts.insert(normalise_text(spoken));
        self.grams
            .extend(ultra_personal::text::word_six_grams(spoken));
    }

    fn builtins() -> Self {
        let mut result = Self::default();
        for item in builtin_starter_prompts() {
            result.add(item.id, &item.spoken_text);
        }
        result
    }
}

/// Preserve original lightweight/full row bytes, but never admit silent parse loss.
/// Cooperating writers must hold the profile lease across this read and replacement.
pub(super) fn read_existing(path: &Path) -> Result<(String, Vec<PromptItem>), String> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = path
        .file_name()
        .ok_or("personal bank path needs a filename")?;
    let checked =
        storage::confined_path(parent, Path::new(name)).map_err(|error| error.to_string())?;
    let path = checked.as_path();
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() || !meta.is_file() => {
            return Err("personal bank must be a regular file".into());
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.to_string()),
    }
    let read = || match fs::read_to_string(path) {
        Ok(raw) => Ok(raw),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(error) => Err(error.to_string()),
    };
    let content = read()?;
    let items = load_personal_bank_jsonl_verified(path).map_err(|error| {
        format!(
            "{}: corrupt or unsafe personal bank: {error}",
            path.display()
        )
    })?;
    if read()? != content {
        return Err("personal bank changed during verified read".into());
    }
    Ok((content, items))
}

fn generate_items(
    seed: u64,
    count: usize,
    category: PromptCategory,
    rate: RateBucket,
    exclusions: &mut Exclusions,
) -> Vec<PromptItem> {
    PromptGenerator::new(seed)
        .generate_batch(
            count,
            category,
            rate,
            &BTreeMap::new(),
            &mut exclusions.ids,
            &mut exclusions.grams,
        )
        .into_iter()
        .filter(|item| exclusions.texts.insert(normalise_text(&item.spoken_text)))
        .collect()
}

fn save_generated(
    store: &ProfileStore,
    profile: &str,
    seed: u64,
    category: PromptCategory,
    rate: RateBucket,
    count: usize,
) -> Result<(Vec<PromptItem>, std::path::PathBuf), String> {
    let dir = store
        .profile_dir(profile)
        .map_err(|error| error.to_string())?;
    if !dir.join("profile.json").is_file() {
        return Err(format!(
            "profile '{profile}' not found in {}",
            store.root().display()
        ));
    }
    // Keep the capture/export writer lease until the replacement has synced.
    let ledger = ProfileLedger::open(&dir).map_err(|error| error.to_string())?;
    let bank = storage::confined_path(&dir, Path::new("personal_bank.jsonl"))
        .map_err(|error| error.to_string())?;
    let (mut content, existing) = read_existing(&bank)?;
    let mut exclusions = Exclusions::builtins();
    for capture in ledger
        .capture_history()
        .map_err(|error| error.to_string())?
    {
        exclusions.add(capture.prompt_id, &capture.spoken_text);
    }
    for item in existing {
        exclusions.add(item.id, &item.spoken_text);
    }
    let items = generate_items(seed, count, category, rate, &mut exclusions);
    if !items.is_empty() {
        if !content.is_empty() && !content.ends_with('\n') {
            content.push('\n');
        }
        for item in &items {
            content.push_str(&serde_json::to_string(item).map_err(|error| error.to_string())?);
            content.push('\n');
        }
        storage::atomic_replace(&bank, content.as_bytes()).map_err(|error| error.to_string())?;
    }
    drop(ledger);
    Ok((items, bank))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn generate(
    store: &ProfileStore,
    profile: Option<&str>,
    category: PromptCategory,
    rate: RateBucket,
    count: usize,
    save: bool,
    json: bool,
) -> Result<(), String> {
    let seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0x51a7_7e01);
    if save {
        let profile = profile.ok_or("personal bank-generate --save needs --profile <id>")?;
        let (items, bank) = save_generated(store, profile, seed, category, rate, count)?;
        println!(
            "Saved {} generated [{}] prompts to {}",
            items.len(),
            category.display_badge(),
            bank.display()
        );
        return Ok(());
    }
    // Preview does not open a profile or acquire a lease, create directories,
    // reconcile a ledger, or write bank data.
    let items = generate_items(seed, count, category, rate, &mut Exclusions::builtins());
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&items).map_err(|error| error.to_string())?
        );
    } else {
        for item in items {
            println!("{}", item.display_text);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_existing_bank_accepts_lightweight_rows_and_refuses_corruption() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().canonicalize().unwrap().join("bank.jsonl");
        let valid = "{\"display_text\":\"Purple lanterns brighten our quiet garden tonight.\"}\n";
        fs::write(&path, valid).unwrap();
        let (raw, items) = read_existing(&path).unwrap();
        assert_eq!(raw, valid);
        assert_eq!(items.len(), 1);
        let corrupt = format!("{valid}not-json\n");
        fs::write(&path, &corrupt).unwrap();
        assert!(read_existing(&path).is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), corrupt);
    }

    #[test]
    fn preview_creates_no_profile_root_and_saved_append_respects_writer_lease() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().canonicalize().unwrap().join("personal");
        let store = ProfileStore::new(&root);
        generate(
            &store,
            None,
            PromptCategory::Questions,
            RateBucket::Normal,
            2,
            false,
            true,
        )
        .unwrap();
        assert!(!root.exists());
        let profile = store
            .open_or_create_for_device(
                "fixture",
                ultra_personal::DeviceIdentity {
                    os: "fixture".into(),
                    backend: "fixture".into(),
                    device_id: Some("fixture".into()),
                    device_name: "fixture".into(),
                    sample_rate_hz: 16000,
                    channels: 1,
                    sample_format: "i16".into(),
                    channel_policy: "mono".into(),
                },
                1,
            )
            .unwrap();
        let dir = store.profile_dir(&profile.profile_id).unwrap();
        let ledger = ProfileLedger::open(&dir).unwrap();
        assert!(save_generated(
            &store,
            &profile.profile_id,
            19,
            PromptCategory::Questions,
            RateBucket::Normal,
            2
        )
        .is_err());
        assert!(!dir.join("personal_bank.jsonl").exists());
        drop(ledger);
        let (_, bank) = save_generated(
            &store,
            &profile.profile_id,
            19,
            PromptCategory::Questions,
            RateBucket::Normal,
            2,
        )
        .unwrap();
        let first = load_personal_bank_jsonl_verified(&bank).unwrap();
        save_generated(
            &store,
            &profile.profile_id,
            19,
            PromptCategory::Questions,
            RateBucket::Normal,
            2,
        )
        .unwrap();
        let second = load_personal_bank_jsonl_verified(&bank).unwrap();
        let texts: BTreeSet<_> = second
            .iter()
            .map(|item| normalise_text(&item.spoken_text))
            .collect();
        assert!(!first.is_empty());
        assert_eq!(texts.len(), second.len());
        assert!(first.iter().all(|item| second.contains(item)));
    }
}
