use super::*;
use crate::bank::assign_split;
use crate::text::normalise_words;

#[test]
fn retained_counter_survives_undo_and_restart_while_session_counter_resets() {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let mut first = session(&root);
    assert_eq!(first.retained_recordings(), 0);
    complete_read(&mut first, 1, 1000);
    first.flush_pending(6000).unwrap();
    assert_eq!(first.session_saved(), 1);
    assert_eq!(first.retained_recordings(), 1);
    let capture = first.ledger.capture_history().unwrap().pop().unwrap();
    let path = first.profile_directory().join(&capture.audio_relpath);
    let bytes = std::fs::read(&path).unwrap();
    assert!(first.undo_latest(6001).unwrap());
    assert_eq!(first.session_saved(), 0);
    assert_eq!(first.retained_recordings(), 1);
    drop(first);
    let reopened = session(&root);
    assert_eq!(reopened.session_saved(), 0);
    assert_eq!(reopened.retained_recordings(), 1);
    assert_eq!(std::fs::read(path).unwrap(), bytes);
    assert_eq!(reopened.data_directory(), root);
}

fn device() -> DeviceIdentity {
    DeviceIdentity {
        os: "fixture".into(),
        backend: "fixture".into(),
        device_id: Some("isolated-curriculum-fixture".into()),
        device_name: "Curriculum fixture".into(),
        sample_rate_hz: 16_000,
        channels: 1,
        sample_format: "i16".into(),
        channel_policy: "mono".into(),
    }
}

fn session(root: &Path) -> TrainSession {
    let mut session = TrainSession::open(
        ProfileStore::new(root),
        "curriculum-fixture",
        device(),
        None,
        RateBucket::Normal,
        Some(4000),
        0,
    )
    .unwrap();
    // Exercise the frozen legacy fallback independently of the nine-bank primary
    // generator; production uses it only after that primary returns no candidates.
    session.scheduler.use_legacy_fallback_fixture();
    session.queue.clear();
    session.refill_queue();
    if let Some(top) = session.queue.front() {
        session.prefix_tracker.reset(top);
    }
    session
}

fn speech(variant: usize) -> Vec<i16> {
    let frequency = 300.0 + variant as f64 / 10.0;
    (0..19_200)
        .map(|sample| {
            ((sample as f64 * frequency * std::f64::consts::TAU / 16_000.0).sin() * 7000.0) as i16
        })
        .collect()
}

fn complete_read(session: &mut TrainSession, variant: usize, now: u64) -> PromptItem {
    session.mark_presented();
    session.mark_source_ready(100);
    let context = session.capture_context(100).expect("visible prompt armed");
    let prompt = context.prompts[0].clone();
    let pcm = speech(variant);
    let pending_before = session.pending_saves().len();
    session
        .on_context_segment_complete(
            &context,
            100,
            100 + pcm.len() as u64,
            0,
            false,
            false,
            &prompt.spoken_text,
            pcm,
            now,
        )
        .unwrap();
    assert_eq!(session.pending_saves().len(), pending_before + 1);
    prompt
}

fn assert_queue(session: &TrainSession) {
    assert_eq!(session.queue.len(), LOOKAHEAD_LEN);
    let ids: BTreeSet<_> = session.queue.iter().map(|prompt| &prompt.id).collect();
    assert_eq!(ids.len(), LOOKAHEAD_LEN, "no duplicated visible labels");
}

fn starter_boundary(session: &mut TrainSession) -> PromptItem {
    let bank = builtin_starter_prompts();
    let last = bank.last().unwrap().clone();
    for prompt in bank.iter().take(bank.len() - 1) {
        session.scheduler.mark_completed(prompt);
    }
    session.queue = VecDeque::from([last.clone()]);
    session.prefix_tracker.reset(&last);
    last
}

fn skip_starters(session: &mut TrainSession) {
    for _ in 0..80 {
        assert!(ordinal_from_id(&session.top_prompt().unwrap().id).is_none());
        session.skip_top(0).unwrap();
    }
    assert!(ordinal_from_id(&session.top_prompt().unwrap().id).is_some());
    assert_queue(session);
}

#[test]
fn three_prompt_queue_continues_through_360_independent_reads() {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let mut session = session(&root);
    assert_eq!(session.remaining_prompts(), 80);
    let starter_ids: BTreeSet<_> = builtin_starter_prompts()
        .into_iter()
        .map(|prompt| prompt.id)
        .collect();
    let mut seen = BTreeSet::new();
    let mut generated = 0;
    for pair in 0..180 {
        assert_eq!(session.current_read_number(), 1);
        let first = complete_read(&mut session, pair * 2, 1000);
        assert_eq!(session.current_read_number(), 2);
        assert_eq!(session.top_prompt().unwrap().id, first.id);
        assert_queue(&session);
        let second = complete_read(&mut session, pair * 2 + 1, 1000);
        assert_eq!(first.id, second.id);
        assert_eq!(first.family_id, second.family_id);
        assert_eq!(first.split, second.split);
        assert!(seen.insert(first.id.clone()), "completed prompt repeated");
        if ordinal_from_id(&first.id).is_some() {
            generated += 1;
            assert_eq!(first.split, DataSplit::Train);
            assert_eq!(assign_split(&first.family_id), DataSplit::Train);
        }
        assert_queue(&session);
        assert!(session.remaining_prompts() <= 80);
    }
    assert!(
        starter_ids.is_subset(&seen),
        "all original prompts exhausted"
    );
    assert_eq!(generated, 100);
    assert_eq!(session.pending_saves().len(), 360);
    let takes: Vec<_> = session.pending_saves().iter().collect();
    let attempts: BTreeSet<_> = takes.iter().map(|take| take.attempt_id).collect();
    let buffers: BTreeSet<_> = takes.iter().map(|take| take.pcm_16k.as_ptr()).collect();
    assert_eq!(attempts.len(), 360);
    assert_eq!(buffers.len(), 360, "every take owns independent PCM");
    for pair in takes.chunks_exact(2) {
        assert_eq!(pair[0].prompt.id, pair[1].prompt.id);
        assert_ne!(pair[0].pcm_16k, pair[1].pcm_16k);
    }
    assert_eq!(session.session_saved(), 0, "Undo windows remain pending");
}

#[test]
fn pending_and_durable_undo_restore_reads_across_replenishment() {
    for durable in [false, true] {
        let temporary = tempfile::tempdir().unwrap();
        let root = temporary.path().canonicalize().unwrap();
        let mut session = session(&root);
        let last = starter_boundary(&mut session);
        assert_eq!(complete_read(&mut session, 0, 1000).id, last.id);
        assert_queue(&session);
        assert!(session
            .lookahead_prompts()
            .all(|p| ordinal_from_id(&p.id).is_some()));
        assert_eq!(complete_read(&mut session, 1, 1100).id, last.id);
        assert_queue(&session);
        if durable {
            assert_eq!(session.flush_pending(1200).unwrap(), 2);
            let captures = session.ledger.materialize().unwrap().captures;
            assert_eq!(captures.len(), 2);
            assert_ne!(captures[0].utt_id, captures[1].utt_id);
            assert_ne!(captures[0].audio_sha256, captures[1].audio_sha256);
            assert_eq!(captures[0].prompt_id, captures[1].prompt_id);
        }
        assert!(session.undo_latest(1300).unwrap());
        assert_eq!(session.top_prompt().unwrap().id, last.id);
        assert_eq!(session.current_read_number(), 2);
        assert_queue(&session);
        assert!(session.undo_latest(1400).unwrap());
        assert_eq!(session.top_prompt().unwrap().id, last.id);
        assert_eq!(session.current_read_number(), 1);
        assert_queue(&session);
        assert!(session.pending_saves().is_empty());
        assert!(session.ledger.materialize().unwrap().captures.is_empty());
    }
}

#[test]
fn cancellation_keeps_durable_first_read_and_restores_exact_second_read() {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let mut session = session(&root);
    let last = starter_boundary(&mut session);
    complete_read(&mut session, 0, 1000);
    assert_eq!(session.flush_pending(1100).unwrap(), 1);
    complete_read(&mut session, 1, 1200);
    assert_queue(&session);
    session.cancel_unsaved();
    assert_eq!(session.top_prompt().unwrap().id, last.id);
    assert_eq!(session.current_read_number(), 2);
    assert_queue(&session);
    assert!(session.pending_saves().is_empty());
    let captures = session.ledger.materialize().unwrap().captures;
    assert_eq!(captures.len(), 1);
    assert_eq!(captures[0].prompt_id, last.id);
    complete_read(&mut session, 2, 1300);
    assert_eq!(session.flush_pending(1400).unwrap(), 1);
    assert_eq!(session.ledger.materialize().unwrap().captures.len(), 2);
    assert_queue(&session);
}

#[test]
fn restart_keeps_generated_captures_and_skips_completed() {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let mut first = session(&root);
    skip_starters(&mut first);
    let mut excluded = BTreeSet::new();
    for pair in 0..3 {
        let prompt = complete_read(&mut first, pair * 2, 1000);
        complete_read(&mut first, pair * 2 + 1, 1100);
        assert_eq!(first.flush_pending(1200).unwrap(), 2);
        excluded.insert(prompt.id);
    }
    for _ in 0..3 {
        excluded.insert(first.top_prompt().unwrap().id.clone());
        first.skip_top(1300).unwrap();
    }
    let ledger_path = first.ledger.ledger_path().to_path_buf();
    let before = std::fs::read(&ledger_path).unwrap();
    drop(first);
    let mut restarted = session(&root);
    assert_eq!(std::fs::read(&ledger_path).unwrap(), before);
    let captures = restarted.ledger.materialize().unwrap().captures;
    assert_eq!(captures.len(), 6);
    let ids: BTreeSet<_> = captures.iter().map(|capture| &capture.utt_id).collect();
    assert_eq!(ids.len(), 6);
    for _ in 0..160 {
        assert_queue(&restarted);
        let prompt = restarted.top_prompt().unwrap();
        assert!(ordinal_from_id(&prompt.id).is_some());
        assert!(!excluded.contains(&prompt.id));
        assert_eq!(prompt.split, DataSplit::Train);
        restarted.skip_top(1400).unwrap();
    }
}

fn imported_with_split(text: &str, split: DataSplit) -> PromptItem {
    (0..1024)
        .map(|index| {
            PromptItem::new(
                crate::bank::PromptTier::PersonalDomain,
                "explicit-synthetic-import",
                text,
                text,
                Some(&format!("isolated-import-family-{index}")),
            )
        })
        .find(|prompt| prompt.split == split)
        .unwrap()
}

#[test]
fn replenishment_filters_imported_duplicates_and_held_out_six_grams() {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let generated = ContinuousPrompts::new(0).next_batch(3);
    let mut duplicate_builtin = builtin_starter_prompts()[0].clone();
    duplicate_builtin.id = "fixture_duplicate_builtin".into();
    let mut duplicate_generated = generated[0].clone();
    duplicate_generated.id = "fixture_duplicate_generated".into();
    duplicate_generated.source = "explicit-synthetic-import".into();
    let words = normalise_words(&generated[1].spoken_text);
    assert!(words.len() >= 6);
    let overlap = format!(
        "Please read these words {}.",
        words[words.len() - 6..].join(" ")
    );
    let held_out = imported_with_split(&overlap, DataSplit::Dev);
    let unrelated = imported_with_split(
        "Amber saxophones shimmer while velvet harmonies drift quietly.",
        DataSplit::Seal,
    );
    let imports = [
        duplicate_builtin,
        duplicate_generated.clone(),
        held_out.clone(),
        unrelated.clone(),
    ];
    let bytes = imports
        .iter()
        .map(|prompt| format!("{}\n", serde_json::to_string(prompt).unwrap()))
        .collect::<String>();
    let path = root.join("personal_bank.jsonl");
    std::fs::write(&path, &bytes).unwrap();
    let bank = load_bank(&root).unwrap();
    assert_eq!(bank.len(), 83);
    for original in builtin_starter_prompts() {
        assert!(bank.contains(&original));
    }
    assert!(bank.contains(&held_out));
    assert!(bank.contains(&unrelated));
    let mut curriculum = ContinuousCurriculum::new(&bank, &MaterializedDataset::default());
    let mut scheduler = PromptScheduler::new(bank.clone(), 42);
    scheduler.auto_refill_disabled = true;
    for prompt in &bank {
        scheduler.mark_completed(prompt);
    }
    assert!(curriculum.replenish(&mut scheduler));
    let held_out_grams = word_six_grams(&held_out.spoken_text);
    let mut count = 0;
    while let Some(prompt) = scheduler.next_prompt(&BTreeSet::new()) {
        assert_eq!(prompt.split, DataSplit::Train);
        assert_eq!(assign_split(&prompt.family_id), DataSplit::Train);
        assert!(ordinal_from_id(&prompt.id).is_some());
        assert_ne!(
            normalise_text(&prompt.spoken_text),
            normalise_text(&duplicate_generated.spoken_text)
        );
        assert!(word_six_grams(&prompt.spoken_text).is_disjoint(&held_out_grams));
        scheduler.mark_completed(&prompt);
        count += 1;
    }
    assert!(count > 0);
    assert_eq!(std::fs::read_to_string(path).unwrap(), bytes);
}

#[test]
fn filtered_empty_batch_stays_unarmed_and_retries_on_a_later_tick() {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let mut session = session(&root);
    let known = ContinuousPrompts::new(0).next_batch(128);
    session.curriculum = ContinuousCurriculum::new(&known, &MaterializedDataset::default());
    session.scheduler = PromptScheduler::new(Vec::new(), 42);
    session.scheduler.auto_refill_disabled = true;
    session.queue.clear();
    session.refill_queue();
    assert!(session.top_prompt().is_none());
    session.mark_presented();
    session.mark_source_ready(100);
    assert!(session.capture_context(100).is_none());
    assert!(session.tick_commits(0).unwrap().is_empty());
    assert_queue(&session);
    let old_texts: BTreeSet<_> = known
        .iter()
        .map(|prompt| normalise_text(&prompt.spoken_text))
        .collect();
    assert!(session.queue.iter().all(|prompt| {
        prompt.split == DataSplit::Train
            && !old_texts.contains(&normalise_text(&prompt.spoken_text))
    }));
    assert!(session.remaining_prompts() <= BATCH_SIZE);
}

#[test]
fn held_out_take_accepted_this_session_protects_the_legacy_fallback() {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let mut session = session(&root);
    let generated = ContinuousPrompts::new(0).next_batch(1).pop().unwrap();
    let held_out = imported_with_split(&generated.spoken_text, DataSplit::Dev);
    session.curriculum = ContinuousCurriculum::new(&[], &MaterializedDataset::default());
    session.scheduler = PromptScheduler::new(vec![held_out.clone()], 42);
    session.scheduler.use_legacy_fallback_fixture();
    session.queue = VecDeque::from([held_out.clone()]);
    complete_read(&mut session, 1, 1000);
    complete_read(&mut session, 2, 2000);
    let held_out_grams = word_six_grams(&held_out.spoken_text);
    assert!(session
        .queue
        .iter()
        .all(|prompt| word_six_grams(&prompt.spoken_text).is_disjoint(&held_out_grams)));
    assert_eq!(session.pending_saves().len(), 2);
    assert!(session
        .pending_saves()
        .iter()
        .all(|take| take.prompt.split == DataSplit::Dev));
}
