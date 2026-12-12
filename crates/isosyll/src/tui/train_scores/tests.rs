use super::*;
use crate::audio::playback::{Command, OutputDevice};
use crossterm::event::{KeyModifiers, MouseButton, MouseEventKind};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use ultra_personal::{
    measure_rate, DataSplit, DeviceIdentity, PendingSave, ProfileLedger, ProfileStore, PromptItem,
    PromptTier, RateBucket,
};

pub(super) fn fixture() -> (tempfile::TempDir, PathBuf, TrainSession) {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().canonicalize().unwrap();
    let device = DeviceIdentity {
        os: "fixture".into(),
        backend: "fake".into(),
        device_id: Some("review-test".into()),
        device_name: "Owned fixture".into(),
        sample_rate_hz: 16000,
        channels: 1,
        sample_format: "i16".into(),
        channel_policy: "mono".into(),
    };
    let store = ProfileStore::new(&root);
    let profile = store
        .open_or_create_for_device("review-test", device.clone(), 1)
        .unwrap();
    let dir = store.profile_dir(&profile.profile_id).unwrap();
    let mut ledger = ProfileLedger::open(&dir).unwrap();
    for (index, split) in [
        DataSplit::Train,
        DataSplit::Train,
        DataSplit::Dev,
        DataSplit::Seal,
    ]
    .into_iter()
    .enumerate()
    {
        let text = format!("Synthetic review recording number {index} stays private.");
        let prompt = (0..256)
            .map(|family| {
                PromptItem::new(
                    PromptTier::CorePhonetic,
                    "review-fixture",
                    &text,
                    &text,
                    Some(&format!("review-{index}-{family}")),
                )
            })
            .find(|prompt| prompt.split == split)
            .unwrap();
        let pcm: Vec<i16> = (0..19201).map(|i| ((i % 100) as i16 - 50) * 100).collect();
        let pending = PendingSave {
            attempt_id: index as u64 + 1,
            prompt: prompt.clone(),
            live_hyp: text,
            final_hyp: None,
            rate: measure_rate(&prompt.spoken_text, &pcm),
            pcm_16k: pcm,
            word_sim: 1.0,
            char_sim: 1.0,
            target_rate: RateBucket::Normal,
            high_value_error: false,
            acoustic_drift: false,
            note: "owned fixture".into(),
            captured_at_ms: 1000,
            commit_deadline_ms: 5000,
        };
        ledger
            .commit_pending(
                &pending,
                "sess_review_fixture",
                &profile.profile_id,
                &profile.chain_revision_id,
                5000,
            )
            .unwrap();
    }
    drop(ledger);
    let session = TrainSession::open(
        store,
        "review-test",
        device,
        Some(&profile.profile_id),
        RateBucket::All,
        None,
        6000,
    )
    .unwrap();
    (tmp, dir, session)
}

pub(super) fn wait(state: &mut TrainScoresState, condition: impl Fn(&TrainScoresState) -> bool) {
    // Generous: shared CI runners can be ~100x slower than a workstation; success returns at once.
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        state.tick(None, 10);
        if condition(state) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "review worker did not acknowledge: {:?}",
            state.error
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}
pub(super) fn park(state: &mut TrainScoresState, session: TrainSession) -> u64 {
    state.open_view(&session, 10);
    let Some(ReviewRequest::Park { token }) = state.take_request() else {
        panic!("missing park request")
    };
    assert!(state.accept_parked(token, session).is_ok());
    wait(state, |state| state.parked);
    token
}
pub(super) fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

#[test]
fn playback_requires_owned_park_then_explicit_play_and_verified_train_pcm() {
    let (_tmp, dir, session) = fixture();
    let (player, commands, events) = ClipPlayer::fake();
    let mut state = TrainScoresState::with_player(player);
    state.open_view(&session, 10);
    state.key(key(KeyCode::Enter), 10);
    assert!(
        commands.try_recv().is_err(),
        "sound must not start during capture drain"
    );
    let Some(ReviewRequest::Park { token }) = state.take_request() else {
        panic!()
    };
    assert!(state.accept_parked(token, session).is_ok());
    wait(&mut state, |state| state.parked);
    assert_eq!(
        state.rows.len(),
        2,
        "dev and seal recordings cannot be review audio"
    );
    assert!(
        matches!(commands.recv_timeout(Duration::from_secs(1)).unwrap(), Command::Arm(t) if t == token)
    );
    assert!(
        commands.try_recv().is_err(),
        "parking and selection cannot autoplay"
    );
    assert!(
        ProfileLedger::open(&dir).is_err(),
        "worker retains the sole writer lease"
    );
    events
        .send(PlaybackEvent::Ready {
            token,
            device: OutputDevice {
                id: "fake".into(),
                label: "Fake output".into(),
            },
        })
        .unwrap();
    state.key(key(KeyCode::Enter), 20);
    match commands.recv_timeout(Duration::from_secs(1)).unwrap() {
        Command::Play {
            token: actual,
            utt_id,
            pcm,
            ..
        } => {
            assert_eq!(actual, token);
            assert_eq!(utt_id, state.rows[0].utt_id);
            assert_eq!(pcm.len(), 19201);
            assert_eq!(pcm[0], -5000);
        }
        _ => panic!("expected verified owned samples"),
    }
    // A changed retained WAV is diagnosed off the UI thread and never reaches output.
    let captures = ultra_personal::read_profile_catalog(&dir).unwrap();
    let clip = captures
        .clips
        .iter()
        .find(|clip| clip.capture.utt_id == state.rows[0].utt_id)
        .unwrap();
    std::fs::write(
        dir.join(&clip.capture.audio_relpath),
        b"tampered owned fixture",
    )
    .unwrap();
    state.key(key(KeyCode::Enter), 30);
    wait(&mut state, |state| state.error.is_some());
    assert!(
        commands.try_recv().is_err(),
        "unchecked PCM cannot be played"
    );
}

#[test]
fn closing_and_stale_drain_cannot_resume_input_or_release_the_writer() {
    let (_tmp, dir, session) = fixture();
    let (player, commands, events) = ClipPlayer::fake();
    let mut state = TrainScoresState::with_player(player);
    let token = park(&mut state, session);
    assert!(matches!(commands.recv().unwrap(), Command::Arm(_)));
    state.close_view(30, None);
    let Command::Stop {
        generation: close_generation,
        ..
    } = commands.recv().unwrap()
    else {
        panic!()
    };
    events
        .send(PlaybackEvent::Drained {
            token,
            generation: close_generation,
        })
        .unwrap();
    state.tick(None, 40);
    assert!(state.take_request().is_none());
    assert!(state.take_returned_session().is_none());
    assert!(ProfileLedger::open(&dir).is_err());
    state.request_resume(true);
    let Command::Stop { generation, .. } = commands.recv().unwrap() else {
        panic!()
    };
    state.request_resume(false);
    state.request_resume(true);
    assert!(
        commands.try_recv().is_err(),
        "mode changes retain the pending stop generation"
    );
    events
        .send(PlaybackEvent::Drained {
            token,
            generation: close_generation,
        })
        .unwrap();
    state.tick(None, 40);
    assert!(state.take_returned_session().is_none());
    events
        .send(PlaybackEvent::Drained { token, generation })
        .unwrap();
    wait(&mut state, |state| state.returned.is_some());
    assert_eq!(
        state.take_request(),
        Some(ReviewRequest::ResumeReady {
            token,
            record: true
        })
    );
    let session = state.take_returned_session().unwrap();
    assert!(
        state.is_holding_input(),
        "voice remains held until the fresh source epoch acknowledgment"
    );
    assert!(ProfileLedger::open(&dir).is_err());
    state.request_resume(false);
    assert!(
        state.take_request().is_none(),
        "an in-flight source reopen is idempotent"
    );
    state.park_failed(token, "synthetic input reopen failure");
    state.request_resume(false);
    assert_eq!(
        state.take_request(),
        Some(ReviewRequest::ResumeReady {
            token,
            record: false
        })
    );
    assert!(
        state.take_returned_session().is_none(),
        "retry reuses the session already returned to App"
    );
    assert!(
        commands.try_recv().is_err(),
        "retry cannot require a second output stop or worker return"
    );
    state.request_resume(false);
    assert!(state.take_request().is_none());
    assert!(state.is_holding_input());
    state.ack_source_resumed(token + 1);
    assert!(state.is_holding_input());
    state.ack_source_resumed(token);
    assert!(!state.is_holding_input());
    assert_eq!(session.active_captures().unwrap().len(), 4);
    drop(session);
    assert!(ProfileLedger::open(&dir).is_ok());
}

#[test]
fn row_click_selects_without_play_and_global_keys_escape_the_modal() {
    let (_tmp, _dir, session) = fixture();
    let (player, commands, _events) = ClipPlayer::fake();
    let mut state = TrainScoresState::with_player(player);
    park(&mut state, session);
    assert!(matches!(commands.recv().unwrap(), Command::Arm(_)));
    state
        .hitboxes
        .borrow_mut()
        .rows
        .push((1, Rect::new(1, 5, 60, 1)));
    state.mouse(
        MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: 5,
            row: 5,
            modifiers: KeyModifiers::NONE,
        },
        20,
    );
    assert_eq!(state.selected, 1);
    assert!(matches!(commands.recv().unwrap(), Command::Stop { .. }));
    assert!(commands.try_recv().is_err());
    for code in [KeyCode::Tab, KeyCode::BackTab, KeyCode::Char('R')] {
        assert!(!TrainScoresState::captures_key(key(code)));
    }
    assert!(TrainScoresState::captures_key(key(KeyCode::Char('r'))));
}

#[test]
fn parking_failure_and_undo_countdown_remain_visible_without_sound() {
    let (_tmp, _dir, session) = fixture();
    let (player, commands, _events) = ClipPlayer::fake();
    let mut state = TrainScoresState::with_player(player);
    state.open_view(&session, 10);
    state.update_parking(2, 3250);
    assert!(state.phase.contains("Undo 3.2s"));
    state.park_failed(state.token, "input release was not acknowledged");
    assert!(state.error.as_deref().unwrap().contains("not acknowledged"));
    state.key(key(KeyCode::Enter), 20);
    assert!(commands.try_recv().is_err());
    assert!(state.is_holding_input());
}

#[test]
fn rerecord_and_withdraw_acknowledge_durable_changes_and_retain_original_audio() {
    let (_tmp, dir, session) = fixture();
    let (player, commands, events) = ClipPlayer::fake();
    let mut state = TrainScoresState::with_player(player);
    let token = park(&mut state, session);
    let original = ultra_personal::read_profile_catalog(&dir).unwrap();
    let restored = state.rows[0].clone();
    state.key(key(KeyCode::Char('r')), 20);
    wait(&mut state, |state| state.rows.len() == 1);
    assert!(state.phase.contains("Prompt restored"));
    assert!(state.open && state.is_holding_input());
    assert!(
        state.take_request().is_none(),
        "re-read alone cannot resume input"
    );
    state.key(key(KeyCode::Char('x')), 30);
    wait(&mut state, |state| state.rows.is_empty());
    assert!(state.phase.contains("withdrawn"));
    assert!(original
        .clips
        .iter()
        .all(|clip| dir.join(&clip.capture.audio_relpath).is_file()));
    state.request_resume(true);
    let generation = commands
        .try_iter()
        .filter_map(|command| match command {
            Command::Stop { generation, .. } => Some(generation),
            _ => None,
        })
        .max()
        .unwrap();
    events
        .send(PlaybackEvent::Drained { token, generation })
        .unwrap();
    wait(&mut state, |state| state.returned.is_some());
    let session = state.take_returned_session().unwrap();
    assert_eq!(session.top_prompt().unwrap().id, restored.prompt_id);
    assert_eq!(
        session.active_captures().unwrap().len(),
        2,
        "held-out captures remain untouched"
    );
}

#[test]
fn reopened_review_cannot_replace_a_pending_output_drain_or_mutate_returned_session() {
    fn assert_transition_controls_blocked(
        state: &mut TrainScoresState,
        commands: &crossbeam_channel::Receiver<Command>,
    ) {
        state.open = true; // Reopening with s must not cancel the existing transition.
        for code in [
            KeyCode::Up,
            KeyCode::Down,
            KeyCode::PageUp,
            KeyCode::PageDown,
            KeyCode::Home,
            KeyCode::End,
            KeyCode::Enter,
            KeyCode::Char('r'),
            KeyCode::Char('x'),
            KeyCode::Char('f'),
            KeyCode::Char('o'),
        ] {
            state.key(key(code), 30);
        }
        let mut hitboxes = state.hitboxes.borrow_mut();
        hitboxes.rows = vec![(1, Rect::new(1, 1, 1, 1))];
        hitboxes.btn_preview = Rect::new(2, 1, 1, 1);
        hitboxes.btn_rerecord = Rect::new(3, 1, 1, 1);
        hitboxes.btn_withdraw = Rect::new(4, 1, 1, 1);
        hitboxes.btn_filter = Rect::new(5, 1, 1, 1);
        hitboxes.btn_close = Rect::new(6, 1, 1, 1);
        drop(hitboxes);
        for col in 1..=6 {
            state.mouse(
                MouseEvent {
                    kind: MouseEventKind::Down(MouseButton::Left),
                    column: col,
                    row: 1,
                    modifiers: KeyModifiers::NONE,
                },
                30,
            );
        }
        state.select_delta(1);
        state.key(key(KeyCode::Esc), 30);
        assert_eq!(state.selected, 0);
        assert_eq!(state.filter, ScoreFilter::AllIssuesFirst);
        assert!(
            commands.try_recv().is_err(),
            "transition cannot issue output commands"
        );
    }
    let (_tmp, dir, session) = fixture();
    let (player, commands, events) = ClipPlayer::fake();
    let mut state = TrainScoresState::with_player(player);
    let token = park(&mut state, session);
    assert!(matches!(commands.recv().unwrap(), Command::Arm(_)));
    state.request_resume(true);
    let Command::Stop { generation, .. } = commands.recv().unwrap() else {
        panic!("missing transition stop")
    };
    assert_transition_controls_blocked(&mut state, &commands);
    assert!(ProfileLedger::open(&dir).is_err());
    events
        .send(PlaybackEvent::Drained { token, generation })
        .unwrap();
    wait(&mut state, |state| state.returned.is_some());
    assert_transition_controls_blocked(&mut state, &commands);
    assert_eq!(
        state.take_request(),
        Some(ReviewRequest::ResumeReady {
            token,
            record: true
        })
    );
    let session = state.take_returned_session().unwrap();
    assert_eq!(session.active_captures().unwrap().len(), 4);
    assert!(ProfileLedger::open(&dir).is_err());
}
