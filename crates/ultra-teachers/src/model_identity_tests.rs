use super::*;
use crate::registry::ArchFamily;
use tempfile::TempDir;

const REVISION: &str = "2495b5a00a3bafe2f9320f99ca8913201f6a7b91";
const REQUIRED: &[&str] = &[
    "config.json",
    "tokenizer.json",
    "vocab.json",
    "tokenizer_config.json",
    "merges.txt",
    "model.safetensors",
];

fn spec() -> TeacherModelSpec {
    TeacherModelSpec {
        alias: "fixture-whisper",
        repo_id: "Fixture/whisper",
        leaderboard_rank: 0,
        leaderboard_avg_wer_pct: 0.0,
        license: "fixture",
        commercial_ok: true,
        arch: ArchFamily::Whisper,
        approx_gib: 0.0,
        required_files: REQUIRED,
        notes: "synthetic",
    }
}

struct Fixture {
    _temporary: TempDir,
    dir: PathBuf,
    meta: DownloadedModelMeta,
}

impl Fixture {
    fn new(classic: bool) -> Self {
        let temporary = tempfile::tempdir().expect("owned synthetic directory");
        let dir = temporary.path().canonicalize().unwrap().join(format!(
            "{}@{}",
            spec().dir_prefix(),
            &REVISION[..12]
        ));
        fs::create_dir(&dir).unwrap();
        let mut files = BTreeMap::new();
        for &name in REQUIRED {
            if classic && name == "tokenizer.json" {
                continue;
            }
            let data = format!("synthetic contents for {name}\n");
            fs::write(dir.join(name), &data).unwrap();
            files.insert(
                name.to_owned(),
                format!("{:x}", Sha256::digest(data.as_bytes())),
            );
        }
        let meta = DownloadedModelMeta {
            alias: spec().alias.into(),
            repo_id: spec().repo_id.into(),
            revision: REVISION.into(),
            license: spec().license.into(),
            commercial_ok: true,
            arch: "whisper".into(),
            downloaded_at_ms: 1,
            files,
        };
        let fixture = Self {
            _temporary: temporary,
            dir,
            meta,
        };
        fixture.publish();
        fixture
    }

    fn publish(&self) {
        fs::write(
            self.dir.join("model_meta.json"),
            serde_json::to_vec(&self.meta).unwrap(),
        )
        .unwrap();
        let manifest: String = self
            .meta
            .files
            .iter()
            .map(|(name, digest)| format!("{digest}  {name}\n"))
            .collect();
        fs::write(self.dir.join("MANIFEST.sha256"), manifest).unwrap();
    }

    fn rejected(&self) {
        assert!(verify_downloaded_model(&spec(), &self.dir).is_err());
    }
}

#[test]
fn verifies_preferred_and_classic_whisper_tokenizers_without_rewriting_identity() {
    for classic in [false, true] {
        let fixture = Fixture::new(classic);
        let before: BTreeMap<_, _> = fs::read_dir(&fixture.dir)
            .unwrap()
            .map(|entry| {
                let path = entry.unwrap().path();
                (path.clone(), fs::read(path).unwrap())
            })
            .collect();
        let meta = verify_downloaded_model(&spec(), &fixture.dir).unwrap();
        assert_eq!(meta.revision, REVISION);
        assert_eq!(meta.files.contains_key("tokenizer.json"), !classic);
        for (path, bytes) in before {
            assert_eq!(fs::read(path).unwrap(), bytes);
        }
    }
}

#[test]
fn rejects_corrupt_missing_and_undeclared_assets_without_repair() {
    let fixture = Fixture::new(false);
    let manifest = fs::read(fixture.dir.join("MANIFEST.sha256")).unwrap();
    fs::write(fixture.dir.join("model.safetensors"), b"changed weights").unwrap();
    fixture.rejected();
    assert_eq!(
        fs::read(fixture.dir.join("MANIFEST.sha256")).unwrap(),
        manifest
    );
    assert_eq!(
        fs::read(fixture.dir.join("model.safetensors")).unwrap(),
        b"changed weights"
    );
    let fixture = Fixture::new(false);
    fs::remove_file(fixture.dir.join("config.json")).unwrap();
    fixture.rejected();
    assert!(!fixture.dir.join("config.json").exists());
    let fixture = Fixture::new(false);
    fs::write(
        fixture.dir.join("unlisted.safetensors"),
        b"untrusted extra weights",
    )
    .unwrap();
    fixture.rejected();
}

#[test]
fn rejects_metadata_alias_repo_revision_license_and_directory_mismatches() {
    for field in ["alias", "repo", "revision", "license", "commercial", "arch"] {
        let mut fixture = Fixture::new(false);
        match field {
            "alias" => fixture.meta.alias = "another-model".into(),
            "repo" => fixture.meta.repo_id = "Another/repo".into(),
            "revision" => fixture.meta.revision = "main".into(),
            "license" => fixture.meta.license = "changed-license".into(),
            "commercial" => fixture.meta.commercial_ok = false,
            "arch" => fixture.meta.arch = "another-architecture".into(),
            _ => unreachable!(),
        }
        fixture.publish();
        fixture.rejected();
    }
    let fixture = Fixture::new(false);
    let changed = fixture.dir.with_file_name("Fixture__whisper@000000000000");
    fs::rename(&fixture.dir, &changed).unwrap();
    assert!(verify_downloaded_model(&spec(), &changed).is_err());
}

#[test]
fn rejects_malformed_duplicate_traversing_and_conflicting_manifest_rows() {
    for replacement in [
        "invalid\n".to_owned(),
        format!("{}  ../outside\n", "a".repeat(64)),
        format!("{}  /absolute\n", "a".repeat(64)),
        format!("{}  nested//file\n", "a".repeat(64)),
        format!("{}  model_meta.json\n", "a".repeat(64)),
        format!(
            "{}  config.json\n{}  config.json\n",
            "a".repeat(64),
            "a".repeat(64)
        ),
    ] {
        let fixture = Fixture::new(false);
        fs::write(fixture.dir.join("MANIFEST.sha256"), replacement).unwrap();
        fixture.rejected();
    }
    let fixture = Fixture::new(false);
    fs::write(
        fixture.dir.join("MANIFEST.sha256"),
        format!("{}  config.json\n", "b".repeat(64)),
    )
    .unwrap();
    fixture.rejected();
}

#[test]
fn classic_tokenizer_requires_both_declared_hashed_alternative_files() {
    for name in ["vocab.json", "tokenizer_config.json", "merges.txt"] {
        let mut fixture = Fixture::new(true);
        fixture.meta.files.remove(name);
        fs::remove_file(fixture.dir.join(name)).unwrap();
        fixture.publish();
        fixture.rejected();
    }
    let fixture = Fixture::new(true);
    let mut non_whisper = spec();
    non_whisper.arch = ArchFamily::Qwen3Asr;
    let mut metadata = fixture.meta.clone();
    metadata.arch = non_whisper.arch.as_str().into();
    fs::write(
        fixture.dir.join("model_meta.json"),
        serde_json::to_vec(&metadata).unwrap(),
    )
    .unwrap();
    assert!(verify_downloaded_model(&non_whisper, &fixture.dir).is_err());
}

#[test]
fn empty_weight_inventory_and_noncanonical_hashes_are_refused() {
    let mut fixture = Fixture::new(false);
    fixture.meta.files.remove("model.safetensors");
    fs::remove_file(fixture.dir.join("model.safetensors")).unwrap();
    fixture.publish();
    let mut no_required_weights = spec();
    no_required_weights.required_files = &[];
    assert!(verify_downloaded_model(&no_required_weights, &fixture.dir).is_err());
    let mut fixture = Fixture::new(false);
    fixture
        .meta
        .files
        .insert("config.json".into(), "A".repeat(64));
    fixture.publish();
    fixture.rejected();
}

#[cfg(unix)]
#[test]
fn rejects_symlinked_assets_metadata_model_root_and_parent_directories() {
    use std::os::unix::fs::symlink;
    for name in ["config.json", "MANIFEST.sha256", "model_meta.json"] {
        let fixture = Fixture::new(false);
        let file = fixture.dir.join(name);
        let moved = fixture._temporary.path().join("outside-file");
        fs::rename(&file, &moved).unwrap();
        symlink(moved, file).unwrap();
        fixture.rejected();
    }
    let fixture = Fixture::new(false);
    let link = fixture._temporary.path().join("alias");
    symlink(&fixture.dir, &link).unwrap();
    assert!(verify_downloaded_model(&spec(), &link).is_err());
    let parent = fixture._temporary.path().join("parent-alias");
    symlink(fixture._temporary.path(), &parent).unwrap();
    assert!(
        verify_downloaded_model(&spec(), &parent.join(fixture.dir.file_name().unwrap())).is_err()
    );
}
