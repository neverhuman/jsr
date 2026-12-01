//! Read-only admission and owned PCM for a frozen DEV-only evaluation.

use super::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use ultra_personal::{DataSplit, SnapshotManifest};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Row {
    pub utt_id: String,
    pub profile_id: String,
    pub session_id: String,
    pub chain_revision_id: String,
    pub prompt_id: String,
    pub family_id: String,
    pub split: DataSplit,
    pub text: String,
    pub audio_path: String,
    pub audio_sha256: String,
    pub wav_sha256: String,
    pub measured_rate: String,
}

#[derive(Clone, Serialize)]
pub(crate) struct Clip {
    pub row: Row,
    pub cluster: String,
    #[serde(skip)]
    pub pcm: Vec<i16>,
}

#[derive(Serialize)]
pub(crate) struct Snapshot {
    pub root: PathBuf,
    pub manifest_sha256: String,
    pub ledger_sha256: String,
    pub snapshot_id: String,
    pub profile_id: String,
    pub clips: Vec<Clip>,
}

fn bytes(root: &Path, manifest: &SnapshotManifest, name: &str) -> Result<Vec<u8>, String> {
    let spec = manifest
        .files
        .iter()
        .find(|file| file.path == name)
        .ok_or_else(|| format!("snapshot inventory lacks {name}"))?;
    let data =
        fs::read(storage::confined_path(root, Path::new(name)).map_err(err)?).map_err(err)?;
    if data.len() as u64 != spec.bytes || sha256_hex(&data) != spec.sha256 {
        return Err(format!("snapshot file changed after verification: {name}"));
    }
    Ok(data)
}

pub(crate) fn snapshot(root: &Path) -> Result<Snapshot, String> {
    let path = storage::confined_path(root, Path::new("MANIFEST.json")).map_err(err)?;
    let original = fs::read(&path).map_err(err)?;
    ultra_personal::verify_portable_snapshot(root).map_err(err)?;
    if fs::read(path).map_err(err)? != original {
        return Err("snapshot manifest changed during verification".into());
    }
    let manifest: SnapshotManifest = serde_json::from_slice(&original).map_err(err)?;
    let metadata = bytes(root, &manifest, "meta.jsonl")?;
    let rows = std::str::from_utf8(&metadata)
        .map_err(err)?
        .lines()
        .map(serde_json::from_str::<Row>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(err)?;
    let train: Vec<_> = rows
        .iter()
        .filter(|row| row.split == DataSplit::Train)
        .collect();
    let mut clips = Vec::new();
    for row in rows.iter().filter(|row| row.split == DataSplit::Dev) {
        if train.iter().any(|training| {
            training.audio_sha256 == row.audio_sha256
                || training.family_id == row.family_id
                || ultra_personal::normalise_text(&training.text)
                    == ultra_personal::normalise_text(&row.text)
        }) {
            return Err(
                "DEV capture overlaps training PCM, reference text or prompt family".into(),
            );
        }
        let wav = bytes(root, &manifest, &row.audio_path)?;
        if sha256_hex(&wav) != row.wav_sha256 {
            return Err("DEV WAV hash differs from frozen metadata".into());
        }
        let audio = ultra_frontend::read_wav_pcm(&wav).map_err(err)?;
        let pcm_bytes: Vec<_> = audio
            .samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect();
        if audio.channels != 1
            || audio.sample_rate_hz != 16_000
            || sha256_hex(&pcm_bytes) != row.audio_sha256
        {
            return Err("DEV PCM differs from frozen metadata".into());
        }
        clips.push(Clip {
            row: row.clone(),
            pcm: audio.samples,
            cluster: String::new(),
        });
    }
    if clips.is_empty() {
        return Err("snapshot has no eligible DEV captures; training and sealed audio are never fallback evaluation data".into());
    }
    clips.sort_by(|a, b| a.row.utt_id.cmp(&b.row.utt_id));
    cluster(&mut clips);
    let ledger = bytes(root, &manifest, "ledger.jsonl")?;
    if sha256_hex(&ledger) != manifest.ledger_sha256 {
        return Err("snapshot ledger identity differs from manifest".into());
    }
    Ok(Snapshot {
        root: root.canonicalize().map_err(err)?,
        manifest_sha256: sha256_hex(&original),
        ledger_sha256: manifest.ledger_sha256,
        snapshot_id: manifest.snapshot_id,
        profile_id: manifest.profile_id,
        clips,
    })
}

/// A session or repeated prompt family joins dependent clips, including transitive links.
pub(super) fn cluster(clips: &mut [Clip]) {
    let mut parent: Vec<usize> = (0..clips.len()).collect();
    fn find(parent: &mut [usize], mut index: usize) -> usize {
        while parent[index] != index {
            parent[index] = parent[parent[index]];
            index = parent[index];
        }
        index
    }
    let mut sessions = BTreeMap::new();
    let mut families = BTreeMap::new();
    for (index, clip) in clips.iter().enumerate() {
        for old in [
            sessions.insert(clip.row.session_id.clone(), index),
            families.insert(clip.row.family_id.clone(), index),
        ]
        .into_iter()
        .flatten()
        {
            let a = find(&mut parent, index);
            let b = find(&mut parent, old);
            parent[a.max(b)] = a.min(b);
        }
    }
    let ids: Vec<_> = clips.iter().map(|clip| clip.row.utt_id.clone()).collect();
    for (index, clip) in clips.iter_mut().enumerate() {
        let root = find(&mut parent, index);
        clip.cluster = format!("dependent_{}", ids[root]);
    }
}

#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct ModelIdentity {
    pub root: PathBuf,
    pub manifest_sha256: String,
    pub files: usize,
}

fn inventory(root: &Path, dir: &Path, names: &mut BTreeSet<String>) -> Result<(), String> {
    for entry in fs::read_dir(dir).map_err(err)? {
        let entry = entry.map_err(err)?;
        let kind = entry.file_type().map_err(err)?;
        if kind.is_dir() {
            inventory(root, &entry.path(), names)?;
        } else if kind.is_file() {
            let name = entry
                .path()
                .strip_prefix(root)
                .map_err(err)?
                .to_str()
                .ok_or("model inventory has a non-UTF8 path")?
                .to_owned();
            names.insert(name);
        } else {
            return Err("model inventory contains a link or special file".into());
        }
    }
    Ok(())
}

pub(crate) fn model(root: &Path) -> Result<ModelIdentity, String> {
    let path = storage::confined_path(root, Path::new("MANIFEST")).map_err(err)?;
    let original = fs::read(&path).map_err(err)?;
    let parsed = crate::model::parse_manifest(std::str::from_utf8(&original).map_err(err)?)?;
    let mut declared = BTreeSet::from(["MANIFEST".to_owned()]);
    for file in parsed {
        if !declared.insert(file.path.clone()) {
            return Err("model MANIFEST contains a duplicate or recursive entry".into());
        }
        let path = storage::confined_path(root, Path::new(&file.path)).map_err(err)?;
        if crate::model::sha256_file(&path).map_err(err)? != file.sha256 {
            return Err(format!("model hash mismatch: {}", file.path));
        }
    }
    for required in [
        "arch.json",
        "weights.int8.safetensors",
        "tokens.txt",
        "bpe.model",
        "mel_fbank.f32",
        "lm/live.ulm",
    ] {
        if !declared.contains(required) {
            return Err(format!(
                "model MANIFEST lacks required live asset {required}"
            ));
        }
    }
    let mut actual = BTreeSet::new();
    inventory(root, root, &mut actual)?;
    if actual != declared || fs::read(path).map_err(err)? != original {
        return Err("model inventory differs from its frozen MANIFEST".into());
    }
    Ok(ModelIdentity {
        root: root.canonicalize().map_err(err)?,
        manifest_sha256: sha256_hex(&original),
        files: declared.len() - 1,
    })
}

pub(crate) fn postflight(snapshot: &Snapshot, models: &[ModelIdentity]) -> Result<(), String> {
    ultra_personal::verify_portable_snapshot(&snapshot.root).map_err(err)?;
    let path = snapshot.root.join("MANIFEST.json");
    if crate::model::sha256_file(&path).map_err(err)? != snapshot.manifest_sha256 {
        return Err("snapshot changed during evaluation".into());
    }
    for before in models {
        if model(&before.root)? != *before {
            return Err("model changed during evaluation".into());
        }
    }
    Ok(())
}
