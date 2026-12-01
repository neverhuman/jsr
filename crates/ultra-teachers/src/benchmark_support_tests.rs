use super::*;
use crate::benchmark::run_personal_benchmark;
use crate::infer::{TeacherEngine, TeacherOutput};
use crate::math::PrecisionMode;
use crate::tests::{commit_clip, temp_dir};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use ultra_personal::ProfileLedger;
struct Teacher(Arc<AtomicUsize>);
impl TeacherEngine for Teacher {
    fn model_id(&self) -> &str {
        "test-teacher"
    }
    fn model_rev(&self) -> &str {
        "revision"
    }
    fn precision(&self) -> PrecisionMode {
        PrecisionMode::Exact
    }
    fn transcribe_pcm16k(&mut self, _: &[i16]) -> Result<TeacherOutput, TeacherError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(TeacherOutput {
            text: "the reference words".into(),
            tokens: Vec::new(),
            word_scores: Vec::new(),
            mean_token_prob: 1.0,
            min_token_prob: 1.0,
            avg_logprob: 0.0,
            no_speech_prob: None,
            compression_ratio: 1.0,
            infer_ms: 123,
        })
    }
}
#[test]
fn reports_refuse_overwrite_and_use_private_permissions() {
    let dir = temp_dir("private_report");
    let (_, json) = write_reports(&dir, "dev", 1, b"original", "original").unwrap();
    assert!(write_reports(&dir, "dev", 1, b"replacement", "replacement").is_err());
    assert_eq!(fs::read(&json).unwrap(), b"original");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(json).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            fs::metadata(dir.join("teacher_reports"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
    }
    fs::remove_dir_all(dir).unwrap();
}
#[test]
fn reports_reject_symlink_directory_without_touching_target() {
    #[cfg(unix)]
    {
        let dir = temp_dir("linked_report");
        let other = temp_dir("report_target");
        std::os::unix::fs::symlink(&other, dir.join("teacher_reports")).unwrap();
        assert!(write_reports(&dir, "dev", 1, b"x", "x").is_err());
        assert_eq!(fs::read_dir(&other).unwrap().count(), 0);
        fs::remove_dir_all(dir).unwrap();
        fs::remove_dir_all(other).unwrap();
    }
}
#[test]
fn transitive_session_family_links_form_one_cluster() {
    let dir = temp_dir("clusters");
    let mut ledger = ProfileLedger::open(&dir).unwrap();
    let a = commit_clip(
        &mut ledger,
        "a",
        "alpha words",
        "",
        DataSplit::Dev,
        vec![100; 160],
        1,
    );
    let mut b = a.clone();
    b.session_id = "session-b".into();
    let mut c = b.clone();
    c.family_id = "family-c".into();
    let ids = cluster_ids(&[a, b, c]);
    assert_eq!(ids[0], ids[1]);
    assert_eq!(ids[1], ids[2]);
    fs::remove_dir_all(dir).unwrap();
}
#[test]
fn benchmark_rejects_normalized_training_overlap() {
    let dir = temp_dir("overlap");
    let mut ledger = ProfileLedger::open(&dir).unwrap();
    let train = commit_clip(
        &mut ledger,
        "a",
        "The reference words.",
        "",
        DataSplit::Train,
        vec![100; 160],
        1,
    );
    let dev = commit_clip(
        &mut ledger,
        "b",
        "the reference words",
        "",
        DataSplit::Dev,
        vec![200; 160],
        2,
    );
    assert!(validate_overlap(&[train, dev], BenchmarkSplit::Dev).is_err());
    fs::remove_dir_all(dir).unwrap();
}
#[test]
fn benchmark_freshly_decodes_without_creating_collection_cache() {
    let dir = temp_dir("fresh_benchmark");
    let mut ledger = ProfileLedger::open(&dir).unwrap();
    commit_clip(
        &mut ledger,
        "dev",
        "the reference words",
        "the wrong words",
        DataSplit::Dev,
        vec![100; 160],
        1,
    );
    let calls = Arc::new(AtomicUsize::new(0));
    let mut teachers: Vec<Box<dyn TeacherEngine>> = vec![Box::new(Teacher(calls.clone()))];
    let (report, _, _) =
        run_personal_benchmark(&dir, BenchmarkSplit::Dev, None, &mut teachers).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        report.reference_label,
        "intended_prompt_not_verified_verbatim"
    );
    assert_eq!(
        report.isosyll_policy,
        "historical_recorded_live_hyp_not_fresh_decode"
    );
    assert_eq!(
        report
            .rows
            .iter()
            .find(|r| r.model_name == "test-teacher")
            .unwrap()
            .wer,
        0.0
    );
    assert!(!dir.join("teacher_checks.jsonl").exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn zero_reference_words_refuse_before_teacher_or_report_side_effects() {
    let dir = temp_dir("empty_reference");
    let mut ledger = ProfileLedger::open(&dir).unwrap();
    commit_clip(
        &mut ledger,
        "empty",
        "...",
        "",
        DataSplit::Dev,
        vec![100; 160],
        1,
    );
    let calls = Arc::new(AtomicUsize::new(0));
    let mut teachers: Vec<Box<dyn TeacherEngine>> = vec![Box::new(Teacher(calls.clone()))];
    let error = run_personal_benchmark(&dir, BenchmarkSplit::Dev, None, &mut teachers).unwrap_err();
    assert!(error
        .to_string()
        .contains("zero normalized reference words"));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert!(!dir.join("teacher_reports").exists());
    fs::remove_dir_all(dir).unwrap();
}
