use super::*;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use ultra_personal::{DataSplit, PendingSave, ProfileLedger, PromptItem, PromptTier, RateBucket};

struct Fixture {
    _temporary: tempfile::TempDir,
    root: PathBuf,
    args: EvalArgs,
}

fn prompt(text: &str, split: DataSplit, name: &str) -> PromptItem {
    (0..1024)
        .map(|index| {
            PromptItem::new(
                PromptTier::CorePhonetic,
                "isolated-evaluation-fixture",
                text,
                text,
                Some(&format!("{name}-{index}")),
            )
        })
        .find(|prompt| prompt.split == split)
        .unwrap()
}

fn model(root: &Path, name: &str) -> PathBuf {
    let root = root.join(name);
    fs::create_dir(&root).unwrap();
    fs::create_dir(root.join("lm")).unwrap();
    let names = [
        "arch.json",
        "weights.int8.safetensors",
        "tokens.txt",
        "bpe.model",
        "mel_fbank.f32",
        "lm/live.ulm",
    ];
    let mut manifest = String::new();
    for path in names {
        let bytes = format!("synthetic {name} {path}");
        fs::write(root.join(path), &bytes).unwrap();
        manifest.push_str(&format!("{}  {path}\n", sha256_hex(bytes.as_bytes())));
    }
    fs::write(root.join("MANIFEST"), manifest).unwrap();
    root
}

fn fixture(include_dev: bool) -> Fixture {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let mut ledger = ProfileLedger::open(root.join("profile")).unwrap();
    let mut prompts = vec![
        prompt(
            "Training labels must stay outside evaluation.",
            DataSplit::Train,
            "train",
        ),
        prompt(
            "Sealed labels must stay outside evaluation.",
            DataSplit::Seal,
            "seal",
        ),
    ];
    if include_dev {
        prompts.push(prompt("alpha beta gamma", DataSplit::Dev, "dev-a"));
        prompts.push(prompt("delta epsilon zeta", DataSplit::Dev, "dev-b"));
    }
    for (index, prompt) in prompts.into_iter().enumerate() {
        let pcm = vec![index as i16 + 1; 3200];
        let pending = PendingSave {
            attempt_id: index as u64,
            live_hyp: prompt.spoken_text.clone(),
            final_hyp: None,
            rate: ultra_personal::measure_rate(&prompt.spoken_text, &pcm),
            prompt,
            pcm_16k: pcm,
            word_sim: 1.0,
            char_sim: 1.0,
            target_rate: RateBucket::Normal,
            high_value_error: false,
            acoustic_drift: false,
            note: "synthetic evaluation fixture".into(),
            captured_at_ms: 0,
            commit_deadline_ms: 0,
        };
        ledger
            .commit_pending(
                &pending,
                "sess_fixture",
                "fixture-profile",
                "fixture-chain",
                1,
            )
            .unwrap();
    }
    let snapshot = root.join("snapshot");
    ledger
        .export_portable_snapshot("fixture-snapshot", &snapshot)
        .unwrap();
    let baseline = model(&root, "baseline");
    let candidate = Some(model(&root, "candidate"));
    let args = EvalArgs {
        snapshot,
        baseline,
        candidate,
        out: root.join("evaluation"),
    };
    Fixture {
        _temporary: temporary,
        root,
        args,
    }
}

struct Fake {
    candidate: bool,
    calls: Rc<RefCell<Vec<i16>>>,
    fail_after: Option<usize>,
}

impl Decoder for Fake {
    fn decode(&mut self, pcm: &[i16]) -> Result<String, String> {
        let count = self.calls.borrow().len();
        if self.fail_after.is_some_and(|limit| count >= limit) {
            return Err("synthetic decoder failure".into());
        }
        self.calls.borrow_mut().push(pcm[0]);
        match (self.candidate, pcm[0]) {
            (false, 3) => Ok("alpha wrong gamma extra".into()),
            (false, 4) => Ok("delta zeta".into()),
            (true, 3) => Ok("alpha beta gamma".into()),
            (true, 4) => Ok("delta epsilon zeta".into()),
            _ => panic!("training or sealed PCM reached decoder"),
        }
    }
}

fn predictions(path: &Path) -> Vec<ScoreRecord> {
    ultra_eval::score::parse_jsonl(&fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn paired_dev_evaluation_freezes_protocol_and_reports_exact_rust_counts() {
    let fixture = fixture(true);
    let calls = Rc::new(RefCell::new(Vec::new()));
    let report = run_with(&fixture.args, |model| {
        let protocol: Value =
            serde_json::from_slice(&fs::read(fixture.args.out.join("PROTOCOL.json")).unwrap())
                .unwrap();
        assert_eq!(protocol["reference_basis"], REFERENCE_BASIS);
        assert_eq!(protocol["partition"], "dev");
        assert_eq!(protocol["snapshot"]["clips"].as_array().unwrap().len(), 2);
        assert!(protocol["snapshot"]["clips"][0].get("pcm").is_none());
        assert!(protocol["executable_sha256"].as_str().unwrap().len() == 64);
        Ok(Box::new(Fake {
            candidate: model.root.ends_with("candidate"),
            calls: Rc::clone(&calls),
            fail_after: None,
        }) as Box<dyn Decoder>)
    })
    .unwrap();
    assert_eq!(calls.borrow().len(), 4);
    assert!(calls.borrow().iter().all(|sample| [3, 4].contains(sample)));
    let counts = &report["score"]["system_a"]["datasets"][DATASET]["counts"];
    assert_eq!(counts["substitutions"], 1);
    assert_eq!(counts["deletions"], 1);
    assert_eq!(counts["insertions"], 1);
    assert_eq!(counts["ref_words"], 6);
    assert_eq!(report["score"]["system_a"]["pooled_wer"], 0.5);
    assert_eq!(report["score"]["system_b"]["pooled_wer"], 0.0);
    assert_eq!(report["score"]["comparison"]["pooled_delta"]["delta"], -0.5);
    assert_eq!(
        report["score"]["comparison"]["pooled_delta"]["limited"],
        true
    );
    let a = predictions(&fixture.args.out.join("baseline.jsonl"));
    let b = predictions(&fixture.args.out.join("candidate.jsonl"));
    assert_eq!(
        a.iter().map(|row| &row.id).collect::<BTreeSet<_>>(),
        b.iter().map(|row| &row.id).collect::<BTreeSet<_>>()
    );
    assert_eq!(a[0].cluster_id, a[1].cluster_id);
    assert_eq!(report["metric_label"], "Intended-prompt WER");
    let status: Value =
        serde_json::from_slice(&fs::read(fixture.args.out.join("STATUS.json")).unwrap()).unwrap();
    assert_eq!(status["state"], "completed");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(&fixture.args.out)
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        for file in fs::read_dir(&fixture.args.out).unwrap() {
            assert_eq!(
                file.unwrap().metadata().unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
    }
}

#[test]
fn baseline_only_retains_empty_hypotheses_in_the_denominator() {
    struct Empty;
    impl Decoder for Empty {
        fn decode(&mut self, _pcm: &[i16]) -> Result<String, String> {
            Ok(String::new())
        }
    }
    let mut fixture = fixture(true);
    fixture.args.candidate = None;
    let report = run_with(&fixture.args, |_| Ok(Box::new(Empty) as Box<dyn Decoder>)).unwrap();
    assert_eq!(report["score"]["system_a"]["pooled_wer"], 1.0);
    assert_eq!(report["score"]["system_a"]["utterances"], 2);
    assert!(report["score"]["system_b"].is_null());
    assert!(predictions(&fixture.args.out.join("baseline.jsonl"))
        .iter()
        .all(|row| row.hyp.is_empty()));
    assert!(!fixture.args.out.join("candidate.jsonl").exists());
}

#[test]
fn failed_decode_retains_synced_prefix_and_never_publishes_a_complete_report() {
    let fixture = fixture(true);
    let before = fs::read(fixture.args.snapshot.join("MANIFEST.json")).unwrap();
    let calls = Rc::new(RefCell::new(Vec::new()));
    let result = run_with(&fixture.args, |_| {
        Ok(Box::new(Fake {
            candidate: false,
            calls: Rc::clone(&calls),
            fail_after: Some(1),
        }) as Box<dyn Decoder>)
    });
    assert!(result.unwrap_err().contains("outputs retained"));
    assert_eq!(
        predictions(&fixture.args.out.join("baseline.jsonl")).len(),
        1
    );
    assert!(!fixture.args.out.join("REPORT.json").exists());
    assert!(!fixture.args.out.join("candidate.jsonl").exists());
    let status: Value =
        serde_json::from_slice(&fs::read(fixture.args.out.join("STATUS.json")).unwrap()).unwrap();
    assert_eq!(status["state"], "failed");
    assert_eq!(status["stage"], "baseline-decoding");
    assert_eq!(
        fs::read(fixture.args.snapshot.join("MANIFEST.json")).unwrap(),
        before
    );
}

#[test]
fn no_dev_data_has_no_held_out_or_training_fallback() {
    let fixture = fixture(false);
    assert!(run_with(&fixture.args, |_| panic!("no decoder may load"))
        .unwrap_err()
        .contains("no eligible DEV"));
    assert!(!fixture.args.out.exists());
}

#[test]
fn existing_output_and_incomplete_model_inventory_are_never_modified() {
    let fixture = fixture(true);
    fs::create_dir(&fixture.args.out).unwrap();
    fs::write(fixture.args.out.join("foreign"), b"untouched").unwrap();
    assert!(run_with(&fixture.args, |_| panic!("existing destination admitted")).is_err());
    assert_eq!(
        fs::read(fixture.args.out.join("foreign")).unwrap(),
        b"untouched"
    );
    assert_eq!(fs::read_dir(&fixture.args.out).unwrap().count(), 1);
    fs::write(fixture.args.baseline.join("undeclared"), b"foreign").unwrap();
    assert!(inputs::model(&fixture.args.baseline).is_err());
}

#[test]
fn pcm_is_owned_before_decoder_loading_and_postflight_detects_source_mutation() {
    let fixture = fixture(true);
    let admitted = inputs::snapshot(&fixture.args.snapshot).unwrap();
    let path = fixture
        .args
        .snapshot
        .join(&admitted.clips[0].row.audio_path);
    let calls = Rc::new(RefCell::new(Vec::new()));
    let result = run_with(&fixture.args, |_| {
        fs::write(&path, b"changed after owned PCM verification").unwrap();
        Ok(Box::new(Fake {
            candidate: false,
            calls: Rc::clone(&calls),
            fail_after: None,
        }) as Box<dyn Decoder>)
    });
    assert!(result.is_err());
    assert!(
        !calls.borrow().is_empty(),
        "decode consumed frozen PCM without reopening changed paths"
    );
    assert!(!fixture.args.out.join("REPORT.json").exists());
}

#[test]
fn dependent_clusters_include_transitive_session_and_family_connections() {
    let fixture = fixture(true);
    let mut clips = inputs::snapshot(&fixture.args.snapshot).unwrap().clips;
    let mut extra = clips[0].clone();
    extra.row.utt_id = "third".into();
    extra.row.session_id = "another-session".into();
    extra.row.family_id = clips[1].row.family_id.clone();
    clips.push(extra);
    inputs::cluster(&mut clips);
    assert_eq!(
        clips
            .iter()
            .map(|clip| &clip.cluster)
            .collect::<BTreeSet<_>>()
            .len(),
        1
    );
    let mut ids = BTreeMap::new();
    for clip in clips {
        ids.insert(clip.row.utt_id, clip.cluster);
    }
    assert_eq!(ids.len(), 3);
    assert!(fixture.root.is_dir());
}

#[test]
fn training_overlap_is_refused_for_pcm_text_and_cross_split_families() {
    for attack in ["pcm", "text", "family"] {
        let temporary = tempfile::tempdir().unwrap();
        let root = temporary.path().canonicalize().unwrap();
        let mut ledger = ProfileLedger::open(root.join("profile")).unwrap();
        let training = prompt("Alpha beta gamma.", DataSplit::Train, "overlap-train");
        let mut dev = prompt(
            if attack == "text" {
                "alpha BETA gamma!"
            } else {
                "Delta epsilon zeta."
            },
            DataSplit::Dev,
            "overlap-dev",
        );
        if attack == "family" {
            dev.family_id.clone_from(&training.family_id);
        }
        let mut family_refused = false;
        for (index, prompt) in [training, dev].into_iter().enumerate() {
            let pcm = vec![
                if index == 0 || attack == "pcm" {
                    1000
                } else {
                    2000
                };
                3200
            ];
            let pending = PendingSave {
                attempt_id: index as u64,
                live_hyp: prompt.spoken_text.clone(),
                final_hyp: None,
                rate: ultra_personal::measure_rate(&prompt.spoken_text, &pcm),
                prompt,
                pcm_16k: pcm,
                word_sim: 1.0,
                char_sim: 1.0,
                target_rate: RateBucket::Normal,
                high_value_error: false,
                acoustic_drift: false,
                note: "isolated leakage regression".into(),
                captured_at_ms: 0,
                commit_deadline_ms: 0,
            };
            let result = ledger.commit_pending(
                &pending,
                "sess_overlap",
                "fixture-profile",
                "fixture-chain",
                1,
            );
            if attack == "family" && index == 1 {
                assert!(result.unwrap_err().to_string().contains("split"));
                family_refused = true;
            } else {
                result.unwrap();
            }
        }
        let snapshot = root.join("snapshot");
        if family_refused {
            assert!(ledger
                .export_portable_snapshot("overlap", &snapshot)
                .is_err());
        } else {
            ledger
                .export_portable_snapshot("overlap", &snapshot)
                .unwrap();
            ultra_personal::verify_portable_snapshot(&snapshot).unwrap();
            let error = inputs::snapshot(&snapshot)
                .err()
                .expect("leaking DEV data admitted");
            assert!(error.contains("overlaps training"), "{attack}: {error}");
        }
    }
}
