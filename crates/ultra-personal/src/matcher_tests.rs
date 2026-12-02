use super::*;
use crate::bank::PromptTier;

fn synth_speech(ms: usize) -> Vec<i16> {
    (0..(ms * 16))
        .map(|i| {
            let t = i as f32 / 16_000.0;
            ((2.0 * std::f32::consts::PI * 240.0 * t).sin() * 9_000.0) as i16
        })
        .collect()
}

fn mk_prompt(text: &str) -> PromptItem {
    PromptItem::new(PromptTier::CorePhonetic, "test", text, text, None)
}

#[test]
fn matcher_handles_zone_a_zone_b_zone_c_and_lookahead() {
    let q = vec![
        mk_prompt("The birch canoe slid on the smooth planks."),
        mk_prompt("Deploy the canary build to staging before Friday."),
    ];
    let cfg = MatcherConfig::default();
    let pcm_norm = synth_speech(2_800);

    // Zone A: clean match
    let d_a = evaluate_attempt(
        &q,
        "the birch canoe slid on the smooth planks",
        &pcm_norm,
        RateBucket::Normal,
        &cfg,
    );
    assert!(matches!(
        d_a,
        MatchDecision::AcceptClean { queue_index: 0, .. }
    ));

    // Zone B: high-value error (model stumbled on multiple words, char_sim ~0.70)
    let d_b = evaluate_attempt(
        &q,
        "the birch candle slid over smooth plants",
        &pcm_norm,
        RateBucket::Normal,
        &cfg,
    );
    assert!(matches!(
        d_b,
        MatchDecision::AcceptCloseHighValue { queue_index: 0, .. }
    ));

    // 2-Prompt Lookahead: user skipped #1 and read #2 cleanly
    let d_look = evaluate_attempt(
        &q,
        "deploy the canary build to staging before friday",
        &pcm_norm,
        RateBucket::Normal,
        &cfg,
    );
    assert!(matches!(
        d_look,
        MatchDecision::AcceptClean { queue_index: 1, .. }
    ));

    // Zone C: completely unrelated / cough
    let d_c = evaluate_attempt(&q, "zzzzz qqqqq xxxx", &pcm_norm, RateBucket::Normal, &cfg);
    assert!(matches!(d_c, MatchDecision::RejectHold { .. }));
}

#[test]
fn turbo_mode_accepts_very_fast_reads_with_base_model_deletions() {
    let q = vec![mk_prompt(
        "Deploy the canary build to staging before Friday afternoon please.",
    )];
    let cfg = MatcherConfig::default();
    // 10 words in 1.7s -> ~353 WPM (Turbo!)
    let pcm_turbo = synth_speech(1_700);
    let d = evaluate_attempt(
        &q,
        "deploy canary build staging friday",
        &pcm_turbo,
        RateBucket::Turbo,
        &cfg,
    );
    assert!(matches!(
        d,
        MatchDecision::AcceptCloseHighValue { queue_index: 0, .. }
    ));
}

#[test]
fn pending_save_queue_auto_saves_on_expiry_and_undoes_cleanly() {
    let mut q = PendingSaveQueue::default();
    let p = mk_prompt("Fresh coffee steamed beside the keyboard.");
    let pcm = synth_speech(2_000);
    let rate = measure_rate(&p.spoken_text, &pcm);
    q.push(PendingSave {
        attempt_id: 1,
        prompt: p.clone(),
        live_hyp: "fresh coffee steamed beside the keyboard".into(),
        final_hyp: None,
        pcm_16k: pcm.clone(),
        word_sim: 1.0,
        char_sim: 1.0,
        rate,
        target_rate: RateBucket::Normal,
        high_value_error: false,
        acoustic_drift: false,
        note: "clean".into(),
        captured_at_ms: 1_000,
        commit_deadline_ms: 5_000,
    });
    assert!(q.drain_expired(4_999).is_empty());
    assert_eq!(q.undo_latest().unwrap().attempt_id, 1);
    assert!(q.is_empty());

    // Second item expires -> default save!
    q.push(PendingSave {
        attempt_id: 2,
        prompt: p,
        live_hyp: "fresh coffee".into(),
        final_hyp: None,
        pcm_16k: pcm,
        word_sim: 0.7,
        char_sim: 0.7,
        rate,
        target_rate: RateBucket::Normal,
        high_value_error: true,
        acoustic_drift: false,
        note: "close".into(),
        captured_at_ms: 6_000,
        commit_deadline_ms: 11_000,
    });
    let drained = q.drain_expired(11_000);
    assert_eq!(drained.len(), 1);
    assert_eq!(drained[0].attempt_id, 2);
}

#[test]
fn strict_thirty_percent_boundary_is_identical_for_every_rate() {
    let queue = vec![mk_prompt("abcdefghij")];
    let pcm = synth_speech(1_000);
    for target in RateBucket::MODEL_BUCKETS {
        for (hypothesis, expected_score, accepted) in [
            ("ab", 0.20, false),
            ("abc", 0.30, false),
            ("abcd", 0.40, true),
        ] {
            let (alignment, chars) = score_pair(&queue[0].spoken_text, hypothesis);
            assert_eq!(
                acceptance_score(alignment.edits.similarity(), chars),
                expected_score
            );
            let decision =
                evaluate_attempt(&queue, hypothesis, &pcm, target, &MatcherConfig::default());
            assert_eq!(
                !matches!(decision, MatchDecision::RejectHold { .. }),
                accepted,
                "{target} {hypothesis}"
            );
        }
    }
}

#[test]
fn speaking_rate_is_telemetry_and_does_not_veto_a_match() {
    let queue = vec![mk_prompt("a b c d e f g h i j")];
    for target in RateBucket::MODEL_BUCKETS {
        assert!(
            matches!(evaluate_attempt(&queue,"a b c d",&synth_speech(500),target,&MatcherConfig::default()),MatchDecision::AcceptCloseHighValue {rate,..} if rate.wpm > 510.0)
        );
    }
    assert!(matches!(
        evaluate_attempt(
            &queue,
            &queue[0].spoken_text,
            &synth_speech(100),
            RateBucket::Normal,
            &MatcherConfig::default()
        ),
        MatchDecision::RejectHold { .. }
    ));
    assert!(matches!(
        evaluate_attempt(
            &queue,
            &queue[0].spoken_text,
            &vec![i16::MAX; 16000],
            RateBucket::Normal,
            &MatcherConfig::default()
        ),
        MatchDecision::RejectHold { .. }
    ));
}

#[test]
fn screenshot_phrase_accepts_fast_read_in_normal_target_and_matches_live_score() {
    let target = "Check the quiet noise floor before starting calibration.";
    let hypothesis = "CHAPTER THE QUIET NOISE FLOOR BEFORE STARTING CELEBRATION";
    let queue = vec![mk_prompt(target)];
    let (alignment, chars) = score_pair(target, hypothesis);
    let score = acceptance_score(alignment.edits.similarity(), chars);
    let mut live = StablePrefixTracker::default();
    live.update(&queue[0], hypothesis);
    assert_eq!(live.live_similarity(), score);
    assert!(score > AUTO_ACCEPT_MIN_SCORE);
    assert!(
        matches!(evaluate_attempt(&queue,hypothesis,&synth_speech(2300),RateBucket::Normal,&MatcherConfig::default()),MatchDecision::AcceptClean {rate,..} | MatchDecision::AcceptCloseHighValue {rate,..} if rate.measured_bucket==RateBucket::Fast)
    );
}

#[test]
fn permissive_top_match_does_not_steal_stronger_visible_lookahead() {
    let queue = vec![
        mk_prompt("Check the quiet noise floor before starting calibration."),
        mk_prompt("Check the quiet noise floor after the morning meeting."),
    ];
    let hypothesis = &queue[1].spoken_text;
    let (top, chars) = score_pair(&queue[0].spoken_text, hypothesis);
    assert!(acceptance_score(top.edits.similarity(), chars) > AUTO_ACCEPT_MIN_SCORE);
    assert!(matches!(
        evaluate_attempt(
            &queue,
            hypothesis,
            &synth_speech(2500),
            RateBucket::Normal,
            &MatcherConfig::default()
        ),
        MatchDecision::AcceptClean { queue_index: 1, .. }
    ));
}
