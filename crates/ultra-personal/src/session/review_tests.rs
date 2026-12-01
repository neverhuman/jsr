use super::*;
use crate::bank::{assign_split, PromptTier};

fn session(root: &std::path::Path) -> TrainSession {
    TrainSession::open(
        ProfileStore::new(root),
        "review-fixture",
        DeviceIdentity {
            os: "fixture".into(),
            backend: "fixture".into(),
            device_id: Some("review-fixture-device".into()),
            device_name: "Review fixture".into(),
            sample_rate_hz: 16000,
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

fn save_pair(session: &mut TrainSession, prompt: PromptItem) -> Vec<CaptureRecord> {
    session.scheduler.add_prompts(vec![prompt.clone()]);
    session.queue = VecDeque::from([prompt]);
    for now in [1000, 2000] {
        session.mark_presented();
        session.mark_source_ready(100);
        let context = session.capture_context(100).unwrap();
        let pcm: Vec<i16> = (0..40000)
            .map(|sample| ((sample % 100) as i16 - 50) * 100)
            .collect();
        let text = context.prompts[0].spoken_text.clone();
        session
            .on_context_segment_complete(&context, 100, 40100, 0, false, false, &text, pcm, now)
            .unwrap();
    }
    session.flush_pending(2001).unwrap();
    session.ledger.materialize().unwrap().captures
}

#[test]
fn rerecord_preserves_exact_prompt_family_partition_and_retained_wav() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let mut session = session(&root);
    let prompt = builtin_starter_prompts()
        .into_iter()
        .find(|prompt| prompt.split == DataSplit::Train)
        .unwrap();
    let captures = save_pair(&mut session, prompt.clone());
    assert_eq!(captures.len(), 2);
    let before = std::fs::read(session.profile_dir().join(&captures[0].audio_relpath)).unwrap();
    assert!(session.rerecord_capture(&captures[0].utt_id, 3000).unwrap());
    let restored = session.top_prompt().unwrap();
    assert_eq!(restored.id, prompt.id);
    assert_eq!(restored.family_id, prompt.family_id);
    assert_eq!(restored.split, prompt.split);
    assert_eq!(session.current_read_number(), 2);
    assert!(session.lookahead_prompts().count() <= 2);
    assert_eq!(session.retained_recordings(), 2);
    assert_eq!(session.ledger.materialize().unwrap().captures.len(), 1);
    assert_eq!(
        std::fs::read(session.profile_dir().join(&captures[0].audio_relpath)).unwrap(),
        before
    );
}

#[test]
fn held_out_review_mutations_are_refused_without_touching_history() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let mut session = session(&root);
    let prompt = builtin_starter_prompts()
        .into_iter()
        .find(|prompt| prompt.split == DataSplit::Dev)
        .unwrap();
    let captures = save_pair(&mut session, prompt);
    let before = std::fs::read(session.ledger.ledger_path()).unwrap();
    assert!(session
        .withdraw_capture(&captures[0].utt_id, "review", 3000)
        .is_err());
    assert!(session.rerecord_capture(&captures[0].utt_id, 3001).is_err());
    assert_eq!(std::fs::read(session.ledger.ledger_path()).unwrap(), before);
}

#[test]
fn error_drill_training_override_survives_strict_ledger_and_portable_snapshot() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let mut session = session(&root);
    let mut prompt = (0..256)
        .map(|family| {
            PromptItem::new(
                PromptTier::ErrorDrill,
                "gen_error_drill",
                "Keep fifteen distinct from fifty today.",
                "Keep fifteen distinct from fifty today.",
                Some(&format!("drill-{family}")),
            )
        })
        .find(|prompt| assign_split(&prompt.family_id) != DataSplit::Train)
        .unwrap();
    prompt.split = DataSplit::Train;
    let family = prompt.family_id.clone();
    let captures = save_pair(&mut session, prompt);
    assert_eq!(captures.len(), 2);
    assert_eq!(captures[0].family_id, family);
    let out = root.join("portable-drills");
    session
        .ledger
        .export_portable_snapshot("drill-fixture", &out)
        .unwrap();
    assert_eq!(
        crate::verify_portable_snapshot(&out)
            .unwrap()
            .total_captures,
        2
    );
}

#[test]
fn category_change_preserves_pending_take_but_invalidates_its_old_context() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let mut session = session(&root);
    session.mark_presented();
    session.mark_source_ready(100);
    let context = session.capture_context(100).unwrap();
    let pcm: Vec<i16> = (0..40000)
        .map(|sample| ((sample % 100) as i16 - 50) * 100)
        .collect();
    session
        .on_context_segment_complete(
            &context,
            100,
            40100,
            0,
            false,
            false,
            &context.prompts[0].spoken_text,
            pcm.clone(),
            1000,
        )
        .unwrap();
    let accepted = session.pending_saves().len();
    assert_eq!(accepted, 1);
    session.cycle_prompt_category();
    assert_eq!(session.pending_saves().len(), accepted);
    assert!(session.capture_context(100).is_none());
    session
        .on_context_segment_complete(
            &context,
            100,
            40100,
            0,
            false,
            false,
            &context.prompts[0].spoken_text,
            pcm,
            1001,
        )
        .unwrap();
    assert_eq!(session.pending_saves().len(), accepted);
    session.begin_drain();
    session.resume_recording();
    assert!(
        session.capture_context(100).is_none(),
        "resume needs fresh presentation and source fence"
    );
}
