//! Fake-control and synthetic-session lifecycle regressions.
use super::*;
use crate::audio::playback::{ClipPlayer, Command, PlaybackEvent};
use crate::tui::scheduler::PowerMode;
use crate::tui::train_scores::TrainScoresState;
use crate::tui::training::TrainingAction;
use crossbeam_channel::{bounded, Receiver};
use std::time::{Duration, Instant};
use ultra_personal::{DeviceIdentity, ProfileStore, RateBucket};

struct Fixture {
    _temporary: tempfile::TempDir,
    app: App,
    tap: TapControl,
    output: Receiver<Command>,
    events: Sender<PlaybackEvent>,
}

fn fixture(pending: bool) -> Fixture {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().canonicalize().unwrap();
    let mut app = App::new(
        "fixture".into(),
        "fixture".into(),
        "fixture".into(),
        "fixture".into(),
        PowerMode::Auto,
        true,
    );
    let (player, output, events) = ClipPlayer::fake();
    app.train_scores = TrainScoresState::with_player(player);
    app.train_cfg.personal_dir = Some(root.clone());
    let mut session = TrainSession::open(
        ProfileStore::new(root),
        "runtime-fixture",
        DeviceIdentity {
            os: "fixture".into(),
            backend: "fake".into(),
            device_id: Some("runtime-fixture".into()),
            device_name: "Owned runtime fixture".into(),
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
    .unwrap();
    if pending {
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
                pcm,
                100,
            )
            .unwrap();
        assert_eq!(session.pending_saves().len(), 1);
    }
    app.train = Some(session);
    app.train_requested = true;
    app.view = ViewMode::Train;
    Fixture {
        _temporary: temporary,
        app,
        tap: TapControl::new(0, 1),
        output,
        events,
    }
}

fn open(fixture: &mut Fixture) {
    fixture
        .app
        .train_scores
        .open_view(fixture.app.train.as_ref().unwrap(), 100);
}

fn park(
    fixture: &mut Fixture,
    runtime: &mut ReviewCoordinator,
    controls: &Sender<Control>,
    received: &Receiver<Control>,
) -> u64 {
    open(fixture);
    runtime
        .tick(&mut fixture.app, &fixture.tap, controls, true, false, 100)
        .unwrap();
    let Control::Park(token) = received.recv().unwrap() else {
        panic!("missing Park")
    };
    runtime.parked(token);
    runtime
        .tick(&mut fixture.app, &fixture.tap, controls, true, false, 101)
        .unwrap();
    assert!(runtime.session_owned_elsewhere());
    // Generous: shared CI runners can be ~100x slower than a workstation; success returns at once.
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        runtime
            .tick(&mut fixture.app, &fixture.tap, controls, true, false, 102)
            .unwrap();
        if fixture
            .output
            .try_iter()
            .any(|command| matches!(command, Command::Arm(seen) if seen == token))
        {
            return token;
        }
        assert!(
            Instant::now() < deadline,
            "worker did not acknowledge parked ownership"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn return_session(
    fixture: &mut Fixture,
    runtime: &mut ReviewCoordinator,
    controls: &Sender<Control>,
    record: bool,
    quitting: bool,
) {
    fixture.app.train_scores.request_resume(record);
    // Generous: shared CI runners can be ~100x slower than a workstation; success returns at once.
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        runtime
            .tick(
                &mut fixture.app,
                &fixture.tap,
                controls,
                true,
                quitting,
                5000,
            )
            .unwrap();
        for command in fixture.output.try_iter() {
            if let Command::Stop { token, generation } = command {
                fixture
                    .events
                    .send(PlaybackEvent::Drained { token, generation })
                    .unwrap();
            }
        }
        if fixture.app.train.is_some() {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "worker did not return parked recording state"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn bounded_control_queue_retries_park_and_stale_ack_cannot_transfer_ownership() {
    let mut fixture = fixture(false);
    let mut runtime = ReviewCoordinator::default();
    let (controls, received) = bounded(1);
    controls.send(Control::Pause(false)).unwrap();
    fixture.tap.train_active.store(true, Ordering::Release);
    fixture.tap.voice_armed.store(true, Ordering::Release);
    open(&mut fixture);
    runtime
        .tick(&mut fixture.app, &fixture.tap, &controls, true, false, 100)
        .unwrap();
    assert!(!fixture.tap.train_active.load(Ordering::Acquire));
    assert!(!fixture.tap.voice_armed.load(Ordering::Acquire));
    assert!(fixture.app.train.is_some());
    assert!(matches!(received.recv().unwrap(), Control::Pause(false)));
    runtime
        .tick(&mut fixture.app, &fixture.tap, &controls, true, false, 101)
        .unwrap();
    let Control::Park(token) = received.recv().unwrap() else {
        panic!("Park was lost on full queue")
    };
    runtime.parked(token + 1);
    runtime
        .tick(&mut fixture.app, &fixture.tap, &controls, true, false, 102)
        .unwrap();
    assert!(fixture.app.train.is_some());
    assert!(!runtime.session_owned_elsewhere());
    runtime.parked(token);
    runtime
        .tick(&mut fixture.app, &fixture.tap, &controls, true, false, 103)
        .unwrap();
    assert!(fixture.app.train.is_none());
    assert!(runtime.session_owned_elsewhere());
    assert!(fixture
        .output
        .try_iter()
        .all(|command| !matches!(command, Command::Play { .. })));
}

#[test]
fn capture_undo_receipt_precedes_grace_commit_and_writer_handoff() {
    let mut fixture = fixture(true);
    let mut runtime = ReviewCoordinator::default();
    let (controls, received) = bounded(2);
    open(&mut fixture);
    runtime
        .tick(&mut fixture.app, &fixture.tap, &controls, true, false, 100)
        .unwrap();
    let Control::Park(token) = received.recv().unwrap() else {
        panic!("missing Park")
    };
    runtime.parked(token);
    runtime
        .tick(&mut fixture.app, &fixture.tap, &controls, true, false, 3000)
        .unwrap();
    assert!(
        fixture.app.train.is_some(),
        "grace window still belongs to recording Undo"
    );
    runtime
        .tick(
            &mut fixture.app,
            &fixture.tap,
            &controls,
            false,
            false,
            5000,
        )
        .unwrap();
    assert_eq!(fixture.app.train.as_ref().unwrap().pending_saves().len(), 1);
    fixture.app.now_ms = 3001; // Original receipt timestamp, before the deadline.
    fixture.app.training_action(TrainingAction::Undo);
    assert!(fixture
        .app
        .train
        .as_ref()
        .unwrap()
        .pending_saves()
        .is_empty());
    assert_eq!(fixture.app.train.as_ref().unwrap().retained_recordings(), 0);
    runtime
        .tick(&mut fixture.app, &fixture.tap, &controls, true, false, 5001)
        .unwrap();
    assert!(fixture.app.train.is_none());
    assert!(runtime.session_owned_elsewhere());
}

#[test]
fn failed_resume_retains_returned_session_and_only_matching_retry_ack_releases_hold() {
    let mut fixture = fixture(false);
    let profile = fixture
        .app
        .train
        .as_ref()
        .unwrap()
        .profile()
        .profile_id
        .clone();
    let mut runtime = ReviewCoordinator::default();
    let (controls, received) = bounded(2);
    let token = park(&mut fixture, &mut runtime, &controls, &received);
    return_session(&mut fixture, &mut runtime, &controls, false, false);
    assert!(matches!(received.recv().unwrap(), Control::Resume(seen) if seen == token));
    runtime.resume_failed(&mut fixture.app, token, "synthetic input reopen failure");
    assert!(fixture.app.train_scores.is_holding_input());
    assert_eq!(
        fixture.app.train.as_ref().unwrap().profile().profile_id,
        profile
    );
    fixture.app.train_scores.request_resume(false);
    runtime
        .tick(&mut fixture.app, &fixture.tap, &controls, true, false, 5001)
        .unwrap();
    assert!(matches!(received.recv().unwrap(), Control::Resume(seen) if seen == token));
    assert!(!runtime.resumed(&mut fixture.app, token + 1));
    assert!(fixture.app.train_scores.is_holding_input());
    assert!(runtime.resumed(&mut fixture.app, token));
    assert!(!fixture.app.train_scores.is_holding_input());
    assert_eq!(fixture.app.view, ViewMode::Cockpit);
    assert!(!fixture.app.train_requested);
    assert!(
        fixture.app.train.is_some(),
        "dictation view change must not drop returned ownership"
    );
}

#[test]
fn storage_error_blocks_record_but_explicit_dictation_keeps_unsaved_state() {
    let mut fixture = fixture(true);
    fixture.app.train_error = Some("synthetic unresolved storage error".into());
    let mut runtime = ReviewCoordinator::default();
    let (controls, received) = bounded(2);
    let token = park(&mut fixture, &mut runtime, &controls, &received);
    return_session(&mut fixture, &mut runtime, &controls, true, false);
    assert!(
        received.try_recv().is_err(),
        "Record cannot reopen after a storage error"
    );
    assert_eq!(fixture.app.train.as_ref().unwrap().pending_saves().len(), 1);
    fixture.app.train_scores.request_resume(false);
    runtime
        .tick(&mut fixture.app, &fixture.tap, &controls, true, false, 5001)
        .unwrap();
    assert!(matches!(received.recv().unwrap(), Control::Resume(seen) if seen == token));
    assert!(runtime.resumed(&mut fixture.app, token));
    assert_eq!(fixture.app.train.as_ref().unwrap().pending_saves().len(), 1);
    assert!(fixture.app.train_error.is_some());
    assert!(!fixture.app.train_requested);
}

#[test]
fn quit_returns_writer_after_output_drain_without_reopening_input() {
    let mut fixture = fixture(false);
    let mut runtime = ReviewCoordinator::default();
    let (controls, received) = bounded(2);
    let token = park(&mut fixture, &mut runtime, &controls, &received);
    // Simulate a c request immediately followed by q. The fake output has a
    // 350ms tail: every new Stop would restart it, just like the real worker.
    fixture.app.train_scores.request_resume(true);
    let mut pending_tail = None;
    let mut stops = 0;
    for elapsed in (0..=1200).step_by(120) {
        runtime
            .tick(
                &mut fixture.app,
                &fixture.tap,
                &controls,
                true,
                true,
                5000 + elapsed,
            )
            .unwrap();
        for command in fixture.output.try_iter() {
            match command {
                Command::Stop {
                    token: seen,
                    generation,
                } => {
                    assert_eq!(seen, token);
                    stops += 1;
                    pending_tail = Some((elapsed + 350, generation));
                }
                _ => panic!("quitting cannot start audio or change outputs"),
            }
        }
        if let Some((_, generation)) = pending_tail.filter(|(deadline, _)| elapsed >= *deadline) {
            fixture
                .events
                .send(PlaybackEvent::Drained { token, generation })
                .unwrap();
            pending_tail = None;
        }
        // The ledger-owning review worker remains asynchronous; no native
        // devices or model inference participate in this synthetic timeline.
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(
        stops, 1,
        "repeated quitting ticks must not postpone output drain"
    );
    // Generous: shared CI runners can be ~100x slower than a workstation; success returns at once.
    let deadline = Instant::now() + Duration::from_secs(60);
    while fixture.app.train.is_none() {
        runtime
            .tick(&mut fixture.app, &fixture.tap, &controls, true, true, 6201)
            .unwrap();
        assert!(
            Instant::now() < deadline,
            "drained output must release the parked session"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(
        received.try_recv().is_err(),
        "quitting must never send Resume"
    );
    assert!(fixture.app.train.is_some());
    assert!(!runtime.session_owned_elsewhere());
    assert!(fixture.app.train_scores.is_holding_input());
}
