use super::*;
use crate::infer::{TeacherEngine, TeacherOutput};
use crate::math::PrecisionMode;
use crate::sanity::run_queue_once;
use std::cell::RefCell;
use std::rc::Rc;
use ultra_personal::{DataSplit, PendingSave, ProfileLedger, PromptItem, PromptTier, RateBucket};

fn capture(root: &Path, split: DataSplit, sample: i16, attempt: u64) -> CaptureRecord {
    let mut ledger = ProfileLedger::open(root).unwrap();
    let text = format!("A synthetic speaker reads the fixture number {attempt}.");
    let prompt = (0..1024)
        .map(|index| {
            PromptItem::new(
                PromptTier::CorePhonetic,
                "isolated-teacher-test",
                &text,
                &text,
                Some(&format!("teacher-fixture-{split:?}-{attempt}-{index}")),
            )
        })
        .find(|prompt| prompt.split == split)
        .unwrap();
    let pcm = vec![sample; 3200];
    let pending = PendingSave {
        attempt_id: attempt,
        live_hyp: text,
        final_hyp: None,
        rate: ultra_personal::measure_rate(&prompt.spoken_text, &pcm),
        prompt,
        pcm_16k: pcm,
        word_sim: 0.6432704159005838,
        char_sim: 0.9712345678901234,
        target_rate: RateBucket::Normal,
        high_value_error: false,
        acoustic_drift: false,
        note: "synthetic fixture".into(),
        captured_at_ms: 0,
        commit_deadline_ms: 0,
    };
    ledger
        .commit_pending(
            &pending,
            "sess_fixture",
            "fixture-profile",
            "fixture-chain",
            attempt * 1000,
        )
        .unwrap()
}

struct Fake {
    calls: Rc<RefCell<Vec<i16>>>,
    precision: PrecisionMode,
}
impl TeacherEngine for Fake {
    fn model_id(&self) -> &str {
        "synthetic-teacher"
    }
    fn model_rev(&self) -> &str {
        "fixed-synthetic-revision"
    }
    fn precision(&self) -> PrecisionMode {
        self.precision
    }
    fn transcribe_pcm16k(&mut self, pcm: &[i16]) -> Result<TeacherOutput, TeacherError> {
        self.calls.borrow_mut().push(pcm[0]);
        Ok(TeacherOutput {
            text: "Synthetic reference blind output.".into(),
            tokens: vec![],
            word_scores: vec![],
            mean_token_prob: 0.9,
            min_token_prob: 0.8,
            avg_logprob: 0.9_f32.ln(),
            no_speech_prob: Some(0.01),
            compression_ratio: 1.0,
            infer_ms: 1,
        })
    }
}
fn engines(calls: &Rc<RefCell<Vec<i16>>>, precision: PrecisionMode) -> Vec<Box<dyn TeacherEngine>> {
    vec![Box::new(Fake {
        calls: Rc::clone(calls),
        precision,
    })]
}
fn names(root: &Path) -> BTreeSet<String> {
    fs::read_dir(root)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect()
}

#[test]
fn reader_preserves_exact_float_payload_and_source_files() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let cap = capture(&root, DataSplit::Train, 1000, 1);
    let original = fs::read(root.join("ledger.jsonl")).unwrap();
    let wav = fs::read(root.join(&cap.audio_relpath)).unwrap();
    let before = names(&root);
    validate_native_profile(&root).unwrap();
    assert_eq!(active_captures(&root).unwrap(), vec![cap.clone()]);
    assert_eq!(verified_pcm(&root, &cap).unwrap(), vec![1000; 3200]);
    assert_eq!(fs::read(root.join("ledger.jsonl")).unwrap(), original);
    assert_eq!(fs::read(root.join(cap.audio_relpath)).unwrap(), wav);
    assert_eq!(names(&root), before);
}

#[test]
fn portable_missing_uncertain_and_corrupt_inputs_have_no_queue_side_effects() {
    let calls = Rc::new(RefCell::new(Vec::new()));
    for problem in [
        "portable",
        "metadata",
        "uncertain",
        "partial",
        "hash",
        "sequence",
    ] {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        capture(&root, DataSplit::Train, 1000, 1);
        let path = root.join("ledger.jsonl");
        match problem {
            "portable" => {
                fs::write(root.join("MANIFEST.json"), b"synthetic snapshot marker").unwrap()
            }
            "metadata" => {
                fs::write(root.join("meta.jsonl"), b"synthetic snapshot metadata").unwrap()
            }
            "uncertain" => fs::write(root.join("UNCERTAIN.json"), b"{}").unwrap(),
            "partial" => {
                let mut bytes = fs::read(&path).unwrap();
                bytes.pop();
                fs::write(&path, bytes).unwrap();
            }
            _ => {
                let mut row: serde_json::Value =
                    serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
                if problem == "hash" {
                    row["payload"]["spoken_text"] = "changed".into();
                } else {
                    row["seq"] = 2.into();
                }
                fs::write(&path, format!("{}\n", serde_json::to_string(&row).unwrap())).unwrap();
            }
        }
        let before = names(&root);
        let ledger = fs::read(&path).unwrap();
        assert!(
            run_queue_once(&root, &mut engines(&calls, PrecisionMode::Exact)).is_err(),
            "{problem}"
        );
        assert_eq!(names(&root), before, "{problem}");
        assert_eq!(fs::read(path).unwrap(), ledger);
    }
    let temp = tempfile::tempdir().unwrap();
    let missing = temp.path().join("missing-profile");
    assert!(run_queue_once(&missing, &mut engines(&calls, PrecisionMode::Exact)).is_err());
    assert!(!missing.exists());
    assert!(calls.borrow().is_empty());
}

#[test]
fn queue_checks_only_training_and_precision_prompt_identity_controls_reuse() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let train = capture(&root, DataSplit::Train, 1000, 1);
    let dev = capture(&root, DataSplit::Dev, 2000, 2);
    let seal = capture(&root, DataSplit::Seal, 3000, 3);
    let calls = Rc::new(RefCell::new(Vec::new()));
    let originals: Vec<_> = [&train, &dev, &seal]
        .into_iter()
        .map(|cap| {
            (
                root.join(&cap.audio_relpath),
                fs::read(root.join(&cap.audio_relpath)).unwrap(),
            )
        })
        .collect();
    let once = run_queue_once(&root, &mut engines(&calls, PrecisionMode::Int8)).unwrap();
    assert_eq!(once.active_clips, 1);
    assert_eq!(once.newly_scored, 1);
    assert_eq!(*calls.borrow(), vec![1000]);
    let exact = run_queue_once(&root, &mut engines(&calls, PrecisionMode::Exact)).unwrap();
    assert_eq!(
        exact.newly_scored, 1,
        "INT8 cache cannot substitute for exact inference"
    );
    let again = run_queue_once(&root, &mut engines(&calls, PrecisionMode::Exact)).unwrap();
    assert_eq!(again.newly_scored, 0);
    assert_eq!(*calls.borrow(), vec![1000, 1000]);
    let cache = ultra_personal::TeacherCheckCache::open(&root).unwrap();
    assert!(cache.records().iter().all(|row| row.utt_id == train.utt_id));
    for (path, bytes) in originals {
        assert_eq!(fs::read(path).unwrap(), bytes);
    }
}

#[test]
fn changed_pcm_or_escaping_path_never_reaches_reference_blind_engine() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let mut cap = capture(&root, DataSplit::Train, 1000, 1);
    let path = root.join(&cap.audio_relpath);
    let mut bytes = fs::read(&path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&path, &bytes).unwrap();
    let calls = Rc::new(RefCell::new(Vec::new()));
    let mut cache = ultra_personal::TeacherCheckCache::open(&root).unwrap();
    let mut engine = Fake {
        calls: Rc::clone(&calls),
        precision: PrecisionMode::Exact,
    };
    assert!(crate::sanity::score_single_clip(&root, &cap, &mut engine, &mut cache).is_err());
    assert!(calls.borrow().is_empty());
    assert!(!root.join("teacher_checks.jsonl").exists());
    cap.audio_relpath = "../foreign.wav".into();
    assert!(verified_pcm(&root, &cap).is_err());
    assert_eq!(fs::read(path).unwrap(), bytes);
}

#[cfg(unix)]
#[test]
fn symlink_ledger_audio_or_teacher_sidecar_is_refused_without_following_it() {
    use std::os::unix::fs::symlink;
    for name in ["ledger.jsonl", "audio/pcm16k", "teacher_checks.jsonl"] {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let cap = capture(&root, DataSplit::Train, 1000, 1);
        let foreign = temp.path().join("foreign");
        fs::write(&foreign, b"foreign bytes retained").unwrap();
        let path = root.join(name);
        if path.is_dir() {
            fs::rename(&path, root.join("retained-audio")).unwrap();
        } else if path.exists() {
            fs::rename(&path, root.join("retained-ledger")).unwrap();
        }
        symlink(&foreign, &path).unwrap();
        let calls = Rc::new(RefCell::new(Vec::new()));
        if name == "audio/pcm16k" {
            assert!(verified_pcm(&root, &cap).is_err());
        } else {
            assert!(run_queue_once(&root, &mut engines(&calls, PrecisionMode::Exact)).is_err());
        }
        assert_eq!(fs::read(&foreign).unwrap(), b"foreign bytes retained");
        assert!(calls.borrow().is_empty());
    }
}

#[test]
fn malformed_pcm16_container_is_not_accepted_on_the_strength_of_matching_samples() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let cap = capture(&root, DataSplit::Train, 1000, 1);
    let path = root.join(&cap.audio_relpath);
    let original = fs::read(&path).unwrap();
    for field in [28usize, 32, 34] {
        let mut changed = original.clone();
        changed[field] ^= 1;
        fs::write(&path, &changed).unwrap();
        assert!(verified_pcm(&root, &cap).is_err());
        assert_eq!(fs::read(&path).unwrap(), changed);
    }
}

// Build signed historical variants only inside these isolated synthetic fixtures.
fn stored_partition(root: &Path, utt: &str, family: &str, split: DataSplit) {
    let path = root.join("ledger.jsonl");
    let mut previous = "0".repeat(64);
    let mut rewritten = String::new();
    for line in fs::read_to_string(&path).unwrap().lines() {
        let mut row: LedgerEntry = serde_json::from_str(line).unwrap();
        if let LedgerPayload::CaptureCommit(cap) = &mut row.payload {
            if cap.utt_id == utt {
                cap.family_id = family.into();
                cap.split = split;
            }
        }
        row.prev_sha256 = previous;
        let payload = serde_json::to_string(&row.payload).unwrap();
        row.entry_sha256 = ultra_personal::sha256_hex(
            format!("{}:{}:{}", row.seq, row.prev_sha256, payload).as_bytes(),
        );
        previous = row.entry_sha256.clone();
        rewritten.push_str(&serde_json::to_string(&row).unwrap());
        rewritten.push('\n');
    }
    fs::write(path, rewritten).unwrap();
}

#[test]
fn stored_training_override_is_authoritative_and_queue_preserves_it() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let cap = capture(&root, DataSplit::Dev, 1000, 1);
    assert_eq!(ultra_personal::assign_split(&cap.family_id), DataSplit::Dev);
    stored_partition(&root, &cap.utt_id, &cap.family_id, DataSplit::Train);
    let ledger = fs::read(root.join("ledger.jsonl")).unwrap();
    let wav = fs::read(root.join(&cap.audio_relpath)).unwrap();
    assert_eq!(active_captures(&root).unwrap()[0].split, DataSplit::Train);
    let calls = Rc::new(RefCell::new(Vec::new()));
    let result = run_queue_once(&root, &mut engines(&calls, PrecisionMode::Exact)).unwrap();
    assert_eq!(result.newly_scored, 1);
    assert_eq!(*calls.borrow(), vec![1000]);
    assert_eq!(fs::read(root.join("ledger.jsonl")).unwrap(), ledger);
    assert_eq!(fs::read(root.join(cap.audio_relpath)).unwrap(), wav);
}

#[test]
fn family_partition_changes_in_history_refuse_before_side_effects() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let train = capture(&root, DataSplit::Train, 1000, 1);
    let dev = capture(&root, DataSplit::Dev, 2000, 2);
    stored_partition(&root, &dev.utt_id, &train.family_id, DataSplit::Dev);
    let before = names(&root);
    let ledger = fs::read(root.join("ledger.jsonl")).unwrap();
    let calls = Rc::new(RefCell::new(Vec::new()));
    assert!(run_queue_once(&root, &mut engines(&calls, PrecisionMode::Exact)).is_err());
    assert!(calls.borrow().is_empty());
    assert_eq!(names(&root), before);
    assert_eq!(fs::read(root.join("ledger.jsonl")).unwrap(), ledger);
}
