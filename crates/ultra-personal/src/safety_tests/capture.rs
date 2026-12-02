use super::*;

#[test]
fn training_requires_device_draw_and_source_readiness() {
    let (_tmp, root) = temporary();
    let mut sess = session(&root);
    assert_eq!(sess.phase(), TrainingPhase::Arming);
    assert!(sess.capture_context(100).is_none());
    sess.mark_presented();
    assert!(sess.capture_context(0).is_some());
    assert_eq!(sess.phase(), TrainingPhase::Arming);
    sess.mark_source_ready(100);
    assert_eq!(sess.phase(), TrainingPhase::Read);
    let mut missing = device();
    missing.device_id = None;
    assert!(TrainSession::open(
        ProfileStore::new(root.join("missing")),
        "fixture",
        missing,
        None,
        RateBucket::Normal,
        None,
        1
    )
    .is_err());
    assert!(!root.join("missing").exists());
}

#[test]
fn frozen_context_consumed_once_and_lookahead_uses_presented_prompt() {
    let (_tmp, root) = temporary();
    let mut sess = session(&root);
    let context = arm(&mut sess);
    let prompt = context.prompts[1].clone();
    sess.on_context_segment_complete(
        &context,
        100,
        40100,
        0,
        false,
        false,
        &prompt.spoken_text,
        speech(),
        1000,
    )
    .unwrap();
    assert_eq!(sess.pending_saves().len(), 1);
    assert_eq!(sess.pending_saves().iter().next().unwrap().prompt, prompt);
    complete(&mut sess, &context, 1100);
    assert_eq!(sess.pending_saves().len(), 1);
}

#[test]
fn cancelled_rate_redo_skip_and_undo_contexts_cannot_save() {
    let (_tmp, root) = temporary();
    let mut sess = session(&root);
    let context = arm(&mut sess);
    sess.cancel_unsaved();
    complete(&mut sess, &context, 100);
    assert!(sess.pending_saves().is_empty());
    let context = arm(&mut sess);
    sess.cycle_target_rate();
    complete(&mut sess, &context, 100);
    assert!(sess.pending_saves().is_empty());
    let context = arm(&mut sess);
    sess.redo_current();
    complete(&mut sess, &context, 100);
    assert!(sess.pending_saves().is_empty());
    let context = arm(&mut sess);
    sess.skip_top(100).unwrap();
    complete(&mut sess, &context, 100);
    assert!(sess.pending_saves().is_empty());
    // Restore normal rate for an accepted take and invalidate a delayed result with Undo.
    sess.cycle_target_rate();
    sess.cycle_target_rate();
    let context = arm(&mut sess);
    complete(&mut sess, &context, 100);
    assert_eq!(sess.pending_saves().len(), 1);
    let delayed = arm(&mut sess);
    sess.undo_latest(101).unwrap();
    complete(&mut sess, &delayed, 102);
    assert!(sess.pending_saves().is_empty());
}

#[test]
fn retained_range_uses_pcm_tail_and_rejects_fence_truncation_and_discontinuity() {
    for failure in 0..4 {
        let (_tmp, root) = temporary();
        let mut sess = session(&root);
        let context = arm(&mut sess);
        let (start, end, truncated, discontinuous) = match failure {
            0 => (99, 40099, false, false),
            1 => (100, 40101, false, false),
            2 => (100, 40100, true, false),
            _ => (100, 40100, false, true),
        };
        sess.on_context_segment_complete(
            &context,
            start,
            end,
            0,
            truncated,
            discontinuous,
            &context.prompts[0].spoken_text,
            speech(),
            100,
        )
        .unwrap();
        assert!(sess.pending_saves().is_empty());
        assert!(sess.last_notice().unwrap().is_warn);
        complete(&mut sess, &context, 101);
        assert!(sess.pending_saves().is_empty());
    }
    let (_tmp, root) = temporary();
    let mut sess = session(&root);
    let context = arm(&mut sess);
    // Logical start precedes retained idle tail; retained PCM is still fully after the source fence.
    complete(&mut sess, &context, 100);
    assert_eq!(sess.pending_saves().len(), 1);
}

#[test]
fn pane_exit_restores_all_pending_prompts_without_duplicates() {
    let (_tmp, root) = temporary();
    let mut sess = session(&root);
    let first = arm(&mut sess);
    complete(&mut sess, &first, 100);
    let second = arm(&mut sess);
    complete(&mut sess, &second, 200);
    assert_eq!(sess.pending_saves().len(), 2);
    sess.cancel_unsaved();
    assert!(sess.pending_saves().is_empty());
    assert_eq!(sess.top_prompt().unwrap().id, first.prompts[0].id);
    let ids: Vec<_> = std::iter::once(sess.top_prompt().unwrap())
        .chain(sess.lookahead_prompts())
        .map(|p| p.id.clone())
        .collect();
    assert_eq!(ids.len(), ids.iter().collect::<BTreeSet<_>>().len());
    assert_eq!(second.prompts[0].id, first.prompts[0].id);
    assert_eq!(sess.current_read_number(), 1);
    assert_eq!(sess.flush_pending(5000).unwrap(), 0);
}

#[test]
fn graceful_drain_accepts_frozen_work_and_flushes_only_after_durable_ack() {
    let (_tmp, root) = temporary();
    let mut sess = session(&root);
    let context = arm(&mut sess);
    sess.begin_drain();
    assert!(sess.capture_context(100).is_none());
    complete(&mut sess, &context, 100);
    assert_eq!(sess.pending_saves().len(), 1);
    assert_eq!(sess.session_saved(), 0);
    assert_eq!(sess.flush_pending(101).unwrap(), 1);
    assert_eq!(sess.session_saved(), 1);
    assert!(sess.pending_saves().is_empty());
}
