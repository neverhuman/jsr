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
