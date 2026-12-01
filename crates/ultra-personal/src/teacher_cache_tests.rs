use super::*;
use crate::bank::{DataSplit, PromptTier};
use crate::rate::RateMetrics;

fn fake_capture(utt_id: &str, sha: &str, prompt: &str, at_ms: u64) -> CaptureRecord {
    CaptureRecord {
        utt_id: utt_id.to_owned(),
        attempt_id: 1,
        session_id: "s1".to_owned(),
        profile_id: "p1".to_owned(),
        chain_revision_id: "c1".to_owned(),
        prompt_id: format!("pr_{utt_id}"),
        family_id: "fam_1".to_owned(),
        tier: PromptTier::CorePhonetic,
        split: DataSplit::Train,
        sampling: None,
        display_text: prompt.to_owned(),
        spoken_text: prompt.to_owned(),
        live_hyp: prompt.to_owned(),
        final_hyp: None,
        word_sim: 1.0,
        char_sim: 1.0,
        high_value_error: false,
        acoustic_drift: false,
        target_rate: RateBucket::Normal,
        rate: RateMetrics {
            words: 6,
            syllables: 9,
            est_bpe_tokens: 10,
            wpm: 165.0,
            syllables_per_sec: 3.5,
            bpe_tokens_per_sec: 4.1,
            voiced_sec: 2.5,
            total_sec: 3.0,
            measured_bucket: RateBucket::Normal,
            ctc_feasible_25hz: true,
        },
        audio_relpath: format!("audio/pcm16k/{utt_id}.wav"),
        audio_sha256: sha.to_owned(),
        committed_at_ms: at_ms,
    }
}

#[test]
fn cache_skips_scored_clips_and_detects_rerecorded_clip_as_unscored() {
    let tmp = tempfile::tempdir().unwrap();
    let mut cache = TeacherCheckCache::open(tmp.path()).unwrap();
    let c1 = fake_capture(
        "u1",
        "sha_old",
        "Fresh coffee steamed beside the keyboard.",
        100,
    );
    assert_eq!(
        cache
            .next_unscored_job(std::slice::from_ref(&c1), "thewhisper", "rev1")
            .unwrap()
            .utt_id,
        "u1"
    );

    cache
        .append(TeacherCheckRecord::from_inference(
            "u1",
            "sha_old",
            "thewhisper",
            "rev1",
            "exact",
            &c1.spoken_text,
            &c1.spoken_text,
            false,
            0.96,
            0.89,
            -0.04,
            Some(0.01),
            1.0,
            vec![],
            300,
            1_000,
        ))
        .unwrap();

    // Already scored -> single-input queue returns None!
    assert!(cache
        .next_unscored_job(&[c1], "thewhisper", "rev1")
        .is_none());

    // Re-recorded clip gets new utt_id + new audio_sha256 -> immediately UNSCORED and queued!
    let c1_rerecord = fake_capture(
        "u2",
        "sha_new",
        "Fresh coffee steamed beside the keyboard.",
        200,
    );
    let rows = cache.ranked_recordings(std::slice::from_ref(&c1_rerecord));
    assert_eq!(rows.len(), 1);
    assert!(!rows[0].is_scored);
    assert_eq!(rows[0].verdict, SanityVerdict::Unscored);
    assert_eq!(
        cache
            .next_unscored_job(&[c1_rerecord], "thewhisper", "rev1")
            .unwrap()
            .utt_id,
        "u2"
    );
}

#[test]
fn ranked_recordings_places_consensus_misread_then_needs_listen_then_unscored_then_pass() {
    let tmp = tempfile::tempdir().unwrap();
    let mut cache = TeacherCheckCache::open(tmp.path()).unwrap();

    let c_pass = fake_capture(
        "u_pass",
        "s1",
        "Bright clouds drifted past the harbor.",
        100,
    );
    let c_low = fake_capture("u_low", "s2", "Bright clouds drifted past the harbor.", 200);
    let c_mis = fake_capture("u_mis", "s3", "Did he say fifteen frames today?", 300);
    let c_new = fake_capture(
        "u_new",
        "s4",
        "Crisp sparks glided through the valley.",
        400,
    );

    cache
        .append(TeacherCheckRecord::from_inference(
            "u_pass",
            "s1",
            "thewhisper",
            "r1",
            "exact",
            &c_pass.spoken_text,
            &c_pass.spoken_text,
            false,
            0.97,
            0.92,
            -0.03,
            Some(0.01),
            1.0,
            vec![],
            250,
            1_000,
        ))
        .unwrap();
    cache
        .append(TeacherCheckRecord::from_inference(
            "u_low",
            "s2",
            "thewhisper",
            "r1",
            "exact",
            &c_low.spoken_text,
            &c_low.spoken_text,
            false,
            0.70,
            0.35,
            -0.35,
            Some(0.10),
            1.1,
            vec![],
            260,
            2_000,
        ))
        .unwrap();
    for m in ["thewhisper", "musci-qwen3-asr"] {
        cache
            .append(TeacherCheckRecord::from_inference(
                "u_mis",
                "s3",
                m,
                "r1",
                "exact",
                &c_mis.spoken_text,
                "Did he say fifty frames today?",
                false,
                0.94,
                0.85,
                -0.06,
                Some(0.01),
                1.0,
                vec![],
                280,
                3_000,
            ))
            .unwrap();
    }

    let rows = cache.ranked_recordings(&[c_pass, c_low, c_mis, c_new]);
    let order: Vec<(&str, SanityVerdict)> = rows
        .iter()
        .map(|r| (r.utt_id.as_str(), r.verdict))
        .collect();
    assert_eq!(
        order,
        vec![
            ("u_mis", SanityVerdict::ConsensusMisread),
            ("u_low", SanityVerdict::NeedsListen),
            ("u_new", SanityVerdict::Unscored),
            ("u_pass", SanityVerdict::Pass),
        ]
    );
}

fn scored_record(
    model: &str,
    revision: &str,
    precision: &str,
    hypothesis: &str,
    at: u64,
) -> TeacherCheckRecord {
    TeacherCheckRecord::from_inference(
        "u1",
        "sha1",
        model,
        revision,
        precision,
        "Did he say fifteen frames today?",
        hypothesis,
        false,
        0.96,
        0.9,
        -0.04,
        Some(0.01),
        1.0,
        vec![],
        20,
        at,
    )
}

#[test]
fn malformed_truncated_and_unknown_schema_cache_rows_are_refused_without_changes() {
    for failure in 0..4 {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("teacher_checks.jsonl");
        let mut record = scored_record(
            "teacher",
            "r1",
            "exact",
            "Did he say fifty frames today?",
            1,
        );
        if failure == 3 {
            record.schema = "ultra.teacher-check/v999".into();
        }
        let line = serde_json::to_string(&record).unwrap();
        let bytes = match failure {
            0 => format!("{line}\nnot JSON\n{line}\n"),
            1 => format!("{line}\n{{\"schema\":"),
            2 => line,
            _ => format!("{line}\n"),
        }
        .into_bytes();
        std::fs::write(&path, &bytes).unwrap();
        assert!(
            TeacherCheckCache::open(tmp.path()).is_err(),
            "failure={failure}"
        );
        assert_eq!(std::fs::read(path).unwrap(), bytes);
    }
}

#[test]
fn missing_cache_open_is_read_only_and_append_revalidates_stale_handles() {
    let tmp = tempfile::tempdir().unwrap();
    let missing = tmp.path().join("not-created");
    assert!(TeacherCheckCache::open(&missing)
        .unwrap()
        .records()
        .is_empty());
    assert!(!missing.exists());
    let mut first = TeacherCheckCache::open(tmp.path()).unwrap();
    let mut second = TeacherCheckCache::open(tmp.path()).unwrap();
    assert!(!first.path().exists());
    let record = scored_record(
        "first",
        "r1",
        "exact",
        "Did he say fifteen frames today?",
        1,
    );
    first.append(record.clone()).unwrap();
    second
        .append(scored_record(
            "second",
            "r1",
            "int8",
            "Did he say fifty frames today?",
            2,
        ))
        .unwrap();
    assert_eq!(
        second.records().len(),
        2,
        "stale writer refreshes complete durable cache"
    );
    assert_eq!(
        TeacherCheckCache::open(tmp.path()).unwrap().records().len(),
        2
    );
    let corrupt = b"retained partial row";
    std::fs::write(first.path(), corrupt).unwrap();
    assert!(first.append(record).is_err());
    assert_eq!(std::fs::read(first.path()).unwrap(), corrupt);
    assert_eq!(
        first.records().len(),
        1,
        "failed append does not acknowledge new state"
    );
}

#[test]
fn invalid_append_is_rejected_before_creating_a_cache() {
    let tmp = tempfile::tempdir().unwrap();
    let mut cache = TeacherCheckCache::open(tmp.path()).unwrap();
    let mut record = scored_record(
        "teacher",
        "r1",
        "exact",
        "Did he say fifteen frames today?",
        1,
    );
    record.schema = "unsupported".into();
    assert!(cache.append(record).is_err());
    assert!(!cache.path().exists());
}

#[cfg(unix)]
#[test]
fn private_append_respects_writer_lock_and_refuses_cache_or_parent_symlinks() {
    use std::fs::{File, Permissions};
    use std::os::unix::fs::{symlink, PermissionsExt};
    let tmp = tempfile::tempdir().unwrap();
    let mut cache = TeacherCheckCache::open(tmp.path()).unwrap();
    let record = scored_record(
        "teacher",
        "r1",
        "exact",
        "Did he say fifteen frames today?",
        1,
    );
    cache.append(record.clone()).unwrap();
    assert_eq!(
        std::fs::metadata(cache.path())
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    std::fs::set_permissions(cache.path(), Permissions::from_mode(0o644)).unwrap();
    let lock = File::options()
        .read(true)
        .write(true)
        .open(cache.path())
        .unwrap();
    lock.try_lock().unwrap();
    let before = std::fs::read(cache.path()).unwrap();
    let error = cache.append(record.clone()).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::WouldBlock);
    assert_eq!(std::fs::read(cache.path()).unwrap(), before);
    drop(lock);
    cache.append(record.clone()).unwrap();
    assert_eq!(
        std::fs::metadata(cache.path())
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    let outside = tmp.path().join("outside.jsonl");
    std::fs::rename(cache.path(), &outside).unwrap();
    let before = std::fs::read(&outside).unwrap();
    symlink(&outside, cache.path()).unwrap();
    assert!(TeacherCheckCache::open(tmp.path()).is_err());
    assert!(cache.append(record).is_err());
    assert_eq!(std::fs::read(&outside).unwrap(), before);
    let linked = tmp.path().join("linked-profile");
    symlink(tmp.path(), &linked).unwrap();
    assert!(TeacherCheckCache::open(&linked).is_err());
}

#[test]
fn one_model_in_multiple_precisions_or_revisions_is_not_independent_consensus() {
    let tmp = tempfile::tempdir().unwrap();
    let mut cache = TeacherCheckCache::open(tmp.path()).unwrap();
    for (revision, precision, at) in [("r1", "exact", 1), ("r1", "int8", 2), ("r2", "exact", 3)] {
        cache
            .append(scored_record(
                "same-teacher",
                revision,
                precision,
                "Did he say fifty frames today?",
                at,
            ))
            .unwrap();
    }
    let capture = fake_capture("u1", "sha1", "Did he say fifteen frames today?", 100);
    let row = cache.ranked_recordings(&[capture]).pop().unwrap();
    assert_eq!(row.checks.len(), 3);
    assert_ne!(row.verdict, SanityVerdict::ConsensusMisread);
    assert_eq!(row.inter_teacher_wer, None);
}

#[test]
fn consensus_requires_every_independent_teacher_pair_to_agree() {
    let tmp = tempfile::tempdir().unwrap();
    let mut cache = TeacherCheckCache::open(tmp.path()).unwrap();
    let capture = fake_capture("u1", "sha1", "Did he say fifteen frames today?", 100);
    for model in ["first", "second"] {
        cache
            .append(scored_record(
                model,
                "r1",
                "exact",
                "Did he say fifty frames today?",
                1,
            ))
            .unwrap();
    }
    assert_eq!(
        cache.ranked_recordings(std::slice::from_ref(&capture))[0].verdict,
        SanityVerdict::ConsensusMisread
    );
    cache
        .append(scored_record(
            "third",
            "r1",
            "exact",
            "A different recording was heard instead.",
            2,
        ))
        .unwrap();
    let row = cache.ranked_recordings(&[capture]).pop().unwrap();
    assert_ne!(row.verdict, SanityVerdict::ConsensusMisread);
    assert!(row.inter_teacher_wer.unwrap() >= 0.05);
}
