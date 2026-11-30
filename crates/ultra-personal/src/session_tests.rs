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
    let store = ProfileStore::new(tmp.path());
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
    // Speak p1 cleanly -> immediately advances to p2, p1 waits in 4s undo grace queue!
    sess.on_segment_complete(&p1.spoken_text, synth_speech(2_500), 2_000)
        .unwrap();
    assert_ne!(sess.top_prompt().unwrap().id, p1.id);
    assert_eq!(sess.pending_saves().len(), 1);
    assert_eq!(sess.session_saved(), 0);

    // Undo within 4 seconds -> p1 cancelled (never saved) and pushed right back on top!
    assert!(sess.undo_latest(3_500).unwrap());
    assert_eq!(sess.top_prompt().unwrap().id, p1.id);
    assert_eq!(sess.pending_saves().len(), 0);

    // Read p1 again and let 4s grace window expire -> default saves to WAV + ledger!
    sess.on_segment_complete(&p1.spoken_text, synth_speech(2_500), 4_000)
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
