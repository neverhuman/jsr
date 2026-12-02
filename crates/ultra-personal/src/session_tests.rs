use super::*;

fn test_device() -> DeviceIdentity {
    DeviceIdentity {
        os: "linux".into(),
        backend: "pipe".into(),
        device_id: Some("hw:1,0".into()),
        device_name: "Test Studio Mic".into(),
        sample_rate_hz: 48_000,
        channels: 1,
        sample_format: "i16".into(),
        channel_policy: "mono".into(),
    }
}

fn synth_speech(ms: usize) -> Vec<i16> {
    (0..(ms * 16))
        .map(|i| {
            let t = i as f32 / 16_000.0;
            ((2.0 * std::f32::consts::PI * 300.0 * t).sin() * 9_000.0) as i16
        })
        .collect()
}

#[test]
fn rapid_read_session_auto_advances_grace_saves_and_undoes_back_to_top() {
    let tmp = tempfile::tempdir().unwrap();
    let store = ProfileStore::new(tmp.path().canonicalize().unwrap());
    let mut sess = TrainSession::open(
        store,
        "ben",
        test_device(),
        None,
        RateBucket::Normal,
        Some(4_000),
        1_000,
    )
    .unwrap();

    let p1 = sess.top_prompt().unwrap().clone();
    // First clean read stays on p1 for the second independent recording.
    sess.mark_presented();
    sess.mark_source_ready(1);
    let context = sess.capture_context(1).unwrap();
    sess.on_context_segment_complete(
        &context,
        1,
        40_001,
        1,
        false,
        false,
        &p1.spoken_text,
        synth_speech(2_500),
        2_000,
    )
    .unwrap();
    assert_eq!(sess.top_prompt().unwrap().id, p1.id);
    assert_eq!(sess.current_read_number(), 2);
    assert_eq!(sess.pending_saves().len(), 1);
    assert_eq!(sess.session_saved(), 0);

    // Undo within 4 seconds -> p1 cancelled (never saved) and pushed right back on top!
    assert!(sess.undo_latest(3_500).unwrap());
    assert_eq!(sess.top_prompt().unwrap().id, p1.id);
    assert_eq!(sess.pending_saves().len(), 0);

    // Read p1 again and let 4s grace window expire -> default saves to WAV + ledger!
    sess.mark_presented();
    sess.mark_source_ready(1);
    let context = sess.capture_context(1).unwrap();
    sess.on_context_segment_complete(
        &context,
        1,
        40_001,
        1,
        false,
        false,
        &p1.spoken_text,
        synth_speech(2_500),
        4_000,
    )
    .unwrap();
    assert!(sess.tick_commits(7_999).unwrap().is_empty());
    let saved = sess.tick_commits(8_000).unwrap();
    assert_eq!(saved.len(), 1);
    assert_eq!(sess.session_saved(), 1);

    // Undo after durable commit -> tombstones ledger & restores p1 to top!
    assert!(sess.undo_latest(9_000).unwrap());
    assert_eq!(sess.top_prompt().unwrap().id, p1.id);
    assert_eq!(sess.session_saved(), 0);
}

#[test]
fn same_bose_device_bandwidth_variation_accepts_and_undo_restores_exact_prompt() {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let store = ProfileStore::new(&root);
    let mut device = test_device();
    device.os = "macos".into();
    device.backend = "coreaudio".into();
    device.device_name = "Bose NC 700 HP".into();
    device.device_id = Some("isolated-bose-fixture-uid".into());
    device.sample_rate_hz = 16_000;
    device.sample_format = "f32".into();
    let mut profile = store
        .open_or_create_for_device("ben", device.clone(), 1)
        .unwrap();
    let mut reference = AcousticSignature::measure_pcm16k(&synth_speech(2300));
    reference.bw_rolloff_hz = 6_500.0;
    reference.sample_count = 5;
    profile.acoustic = Some(reference);
    store.save_profile(&profile).unwrap();
    let mut session = TrainSession::open(
        store.clone(),
        "ben",
        device.clone(),
        Some(&profile.profile_id),
        RateBucket::Normal,
        Some(4000),
        0,
    )
    .unwrap();
    let prompt = PromptItem::new(
        crate::bank::PromptTier::CorePhonetic,
        "fixture",
        "Check the quiet noise floor before starting calibration.",
        "Check the quiet noise floor before starting calibration.",
        None,
    );
    session.queue = VecDeque::from([prompt.clone()]);
    session.prefix_tracker.reset(&prompt);
    let hypothesis = "CHAPTER THE QUIET NOISE FLOOR BEFORE STARTING CELEBRATION";
    session.on_live_partial(hypothesis);
    assert!(session.live_similarity() > crate::matcher::AUTO_ACCEPT_MIN_SCORE);
    session.mark_presented();
    session.mark_source_ready(100);
    let context = session.capture_context(100).unwrap();
    let pcm = synth_speech(2300);
    let live = AcousticSignature::measure_pcm16k(&pcm);
    assert!(matches!(
        profile.verify_device_and_audio(&device, Some(&live)),
        ProfileMatchState::AcousticAdvisory { .. }
    ));
    session
        .on_context_segment_complete(
            &context, 100, 36_900, 0, false, false, hypothesis, pcm, 1000,
        )
        .unwrap();
    assert_eq!(session.pending_saves().len(), 1);
    assert_eq!(
        session.pending_saves().iter().next().unwrap().prompt,
        prompt
    );
    assert!(
        !session
            .pending_saves()
            .iter()
            .next()
            .unwrap()
            .acoustic_drift
    );
    assert!(!session.match_state().is_mismatch());
    session.mark_presented();
    session.mark_source_ready(40_000);
    assert_eq!(session.phase(), TrainingPhase::Read);
    assert!(session.capture_context(40_000).is_some());
    assert!(session.undo_latest(1100).unwrap());
    assert_eq!(session.top_prompt(), Some(&prompt));
    assert!(session.pending_saves().is_empty());
    assert!(session.ledger.materialize().unwrap().captures.is_empty());

    session.mark_presented();
    session.mark_source_ready(100);
    let context = session.capture_context(100).unwrap();
    session
        .on_context_segment_complete(
            &context,
            100,
            36_900,
            0,
            false,
            false,
            hypothesis,
            synth_speech(2300),
            1200,
        )
        .unwrap();
    assert_eq!(session.flush_pending(1201).unwrap(), 1);
    let snapshot = session
        .ledger
        .export_portable_snapshot("speech-variation", &root.join("snapshot"))
        .unwrap();
    assert_eq!(snapshot.total_captures, 1);
    let mut other_device = device;
    other_device.device_id = Some("different-hardware-uid".into());
    assert!(profile
        .verify_device_and_audio(&other_device, Some(&live))
        .is_mismatch());
}
