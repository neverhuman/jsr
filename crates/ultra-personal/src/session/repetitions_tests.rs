use super::*;

fn session(root: &std::path::Path) -> TrainSession {
    TrainSession::open(
        ProfileStore::new(root),
        "repeat-fixture",
        DeviceIdentity {
            os: "fixture".into(),
            backend: "fixture".into(),
            device_id: Some("isolated-repeat-fixture".into()),
            device_name: "Repeat fixture".into(),
            sample_rate_hz: 16_000,
            channels: 1,
            sample_format: "i16".into(),
            channel_policy: "mono".into(),
        },
        None,
        RateBucket::Normal,
        Some(4000),
        0,
    )
    .unwrap()
}

fn speech(frequency: f64) -> Vec<i16> {
    (0..40_000)
        .map(|sample| {
            ((sample as f64 * frequency * std::f64::consts::TAU / 16_000.0).sin() * 7000.0) as i16
        })
        .collect()
}

fn arm(session: &mut TrainSession) -> TrainingContext {
    session.mark_presented();
    session.mark_source_ready(100);
    session.capture_context(100).unwrap()
}

fn complete(session: &mut TrainSession, context: &TrainingContext, pcm: Vec<i16>, now: u64) {
    let text = context.prompts[0].spoken_text.clone();
    session
        .on_context_segment_complete(
            context,
            100,
            100 + pcm.len() as u64,
            0,
            false,
            false,
            &text,
            pcm,
            now,
        )
        .unwrap();
}

#[test]
fn two_fresh_attempts_keep_both_distinct_clips_then_advance() {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let mut session = session(&root);
    let prompt = session.top_prompt().unwrap().clone();
    assert_eq!(session.required_reads(), 2);
    assert_eq!(session.current_read_number(), 1);
    let first = arm(&mut session);
    complete(&mut session, &first, speech(250.0), 1000);
    assert_eq!(session.top_prompt(), Some(&prompt));
    assert_eq!(session.current_read_number(), 2);
    assert_eq!(session.pending_saves().len(), 1);
    assert!(session.capture_context(100).is_none());
    // Replaying a delayed result cannot count as the second recording.
    complete(&mut session, &first, speech(250.0), 1001);
    assert_eq!(session.pending_saves().len(), 1);
    let second = arm(&mut session);
    assert_ne!(first.attempt_id, second.attempt_id);
    complete(&mut session, &second, speech(350.0), 2000);
    assert_ne!(session.top_prompt().unwrap().id, prompt.id);
    assert_eq!(session.current_read_number(), 1);
    assert_eq!(session.pending_saves().len(), 2);
    assert_eq!(session.flush_pending(2001).unwrap(), 2);
    let captures = session.ledger.materialize().unwrap().captures;
    assert_eq!(captures.len(), 2);
    assert_eq!(captures[0].prompt_id, captures[1].prompt_id);
    assert_eq!(captures[0].split, captures[1].split);
    assert_eq!(captures[0].session_id, captures[1].session_id);
    assert_ne!(captures[0].utt_id, captures[1].utt_id);
    assert_ne!(captures[0].audio_relpath, captures[1].audio_relpath);
    assert_ne!(captures[0].audio_sha256, captures[1].audio_sha256);
}

#[test]
fn undo_each_pending_or_durable_read_restores_its_exact_repeat_position() {
    for durable in [false, true] {
        let temporary = tempfile::tempdir().unwrap();
        let root = temporary.path().canonicalize().unwrap();
        let mut session = session(&root);
        let prompt = session.top_prompt().unwrap().clone();
        let first = arm(&mut session);
        complete(&mut session, &first, speech(250.0), 1000);
        let second = arm(&mut session);
        complete(&mut session, &second, speech(350.0), 2000);
        if durable {
            assert_eq!(session.flush_pending(2001).unwrap(), 2);
        }
        assert!(session.undo_latest(2100).unwrap());
        assert_eq!(session.top_prompt(), Some(&prompt));
        assert_eq!(session.current_read_number(), 2);
        assert!(session.undo_latest(2101).unwrap());
        assert_eq!(session.top_prompt(), Some(&prompt));
        assert_eq!(session.current_read_number(), 1);
        assert!(session.pending_saves().is_empty());
        assert!(session.ledger.materialize().unwrap().captures.is_empty());
    }
}

#[test]
fn cancellation_reverses_only_unsaved_repeat_progress_without_duplicate_prompts() {
    for durable_first in [false, true] {
        let temporary = tempfile::tempdir().unwrap();
        let root = temporary.path().canonicalize().unwrap();
        let mut session = session(&root);
        let prompt = session.top_prompt().unwrap().clone();
        let first = arm(&mut session);
        complete(&mut session, &first, speech(250.0), 1000);
        if durable_first {
            assert_eq!(session.flush_pending(1001).unwrap(), 1);
        }
        let second = arm(&mut session);
        complete(&mut session, &second, speech(350.0), 2000);
        session.cancel_unsaved();
        assert_eq!(session.top_prompt(), Some(&prompt));
        assert_eq!(
            session.current_read_number(),
            if durable_first { 2 } else { 1 }
        );
        assert_eq!(
            std::iter::once(session.top_prompt().unwrap())
                .chain(session.lookahead_prompts())
                .filter(|queued| queued.id == prompt.id)
                .count(),
            1
        );
        assert!(session.pending_saves().is_empty());
        assert_eq!(
            session.ledger.materialize().unwrap().captures.len(),
            usize::from(durable_first)
        );
    }
}

#[test]
fn rejected_read_does_not_consume_repeat_and_lookahead_read_becomes_repeat_prompt() {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let mut session = session(&root);
    let context = arm(&mut session);
    // Empty PCM is rejected by source integrity before acceptance.
    complete(&mut session, &context, Vec::new(), 1000);
    assert_eq!(session.current_read_number(), 1);
    let context = arm(&mut session);
    let original_top = context.prompts[0].clone();
    let lookahead = context.prompts[1].clone();
    session
        .on_context_segment_complete(
            &context,
            100,
            40_100,
            0,
            false,
            false,
            &lookahead.spoken_text,
            speech(300.0),
            2000,
        )
        .unwrap();
    assert_eq!(session.top_prompt(), Some(&lookahead));
    assert_eq!(session.current_read_number(), 2);
    assert!(session
        .lookahead_prompts()
        .any(|prompt| prompt.id == original_top.id));
}

#[test]
fn undo_targets_last_read_even_when_its_shorter_deadline_commits_before_first_read() {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let mut session = session(&root);
    let prompt = session.top_prompt().unwrap().clone();
    let rate = measure_rate(&prompt.spoken_text, &speech(250.0));
    session.accept_from_queue(
        0,
        &prompt.spoken_text,
        speech(250.0),
        0.5,
        0.5,
        rate,
        Vec::new(),
        true,
        "first with longer undo".into(),
        5000,
        1000,
    );
    let first_attempt = session.pending_saves().iter().next().unwrap().attempt_id;
    session.accept_from_queue(
        0,
        &prompt.spoken_text,
        speech(350.0),
        1.0,
        1.0,
        rate,
        Vec::new(),
        false,
        "second with shorter undo".into(),
        4000,
        1500,
    );
    let second_attempt = session
        .pending_saves()
        .iter()
        .next_back()
        .unwrap()
        .attempt_id;
    assert_eq!(session.tick_commits(5500).unwrap().len(), 1);
    assert_eq!(session.recent_saved()[0].attempt_id, second_attempt);
    assert_eq!(
        session.pending_saves().iter().next().unwrap().attempt_id,
        first_attempt
    );
    assert!(session.undo_latest(5501).unwrap());
    // Undo withdraws the newer durable take while retaining the older pending read.
    assert!(session.recent_saved().is_empty());
    assert_eq!(session.pending_saves().len(), 1);
    assert_eq!(session.current_read_number(), 2);
    assert_eq!(session.top_prompt(), Some(&prompt));
    assert!(session.ledger.materialize().unwrap().captures.is_empty());
    assert!(session.undo_latest(5502).unwrap());
    assert_eq!(session.current_read_number(), 1);
    assert!(session.pending_saves().is_empty());
}
