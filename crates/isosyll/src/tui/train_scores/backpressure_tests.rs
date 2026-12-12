use super::tests::{fixture, key, wait};
use super::*;
use crate::audio::playback::Command;
use std::time::{Duration, Instant};
use ultra_personal::ProfileLedger;

fn until(mut condition: impl FnMut() -> bool) {
    // Generous: shared CI runners can be ~100x slower than a workstation; success returns at once.
    let deadline = Instant::now() + Duration::from_secs(60);
    while !condition() {
        assert!(
            Instant::now() < deadline,
            "controlled worker did not progress"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn full_handoff_stop_and_return_queues_retain_custody_and_retry_without_early_resume() {
    let (_temporary, dir, session) = fixture();
    let (player, output, events) = ClipPlayer::fake_with_capacity(1);
    let mut state = TrainScoresState::with_player(player);
    let (worker, advance) = ReviewWorker::controlled(state.player.handle());
    state.worker = worker;
    state.worker.priority.try_send(Work::Refresh(0)).unwrap();
    state.open_view(&session, 10);
    let Some(ReviewRequest::Park { token }) = state.take_request() else {
        panic!()
    };
    let before = Instant::now();
    let session = state.accept_parked(token, session).unwrap_err();
    assert!(
        before.elapsed() < Duration::from_millis(200),
        "full queue cannot block UI"
    );
    assert_eq!(session.profile_dir(), dir);
    assert!(
        ProfileLedger::open(&dir).is_err(),
        "caller retains the sole writer on failed admission"
    );
    advance.try_send(()).unwrap();
    until(|| state.worker.priority.is_empty());
    assert!(state.accept_parked(token, *session).is_ok());
    advance.try_send(()).unwrap();
    wait(&mut state, |state| state.parked);
    // Arm fills this bounded fake output queue. No Stop was accepted yet.
    state.request_resume(true);
    assert!(state.pending_resume.is_none());
    assert!(state.resume_when_parked.is_some());
    assert!(state.take_request().is_none());
    assert!(matches!(output.recv().unwrap(), Command::Arm(seen) if seen == token));
    state.request_resume(false);
    let Command::Stop { generation, .. } = output.recv().unwrap() else {
        panic!()
    };
    assert_eq!(generation, 1, "failed Stop cannot advance generation");
    state.worker.priority.try_send(Work::Refresh(0)).unwrap();
    events
        .send(PlaybackEvent::Drained { token, generation })
        .unwrap();
    for _ in 0..5 {
        state.tick(None, 10);
    }
    assert!(state.output_drained && !state.returning);
    assert!(state.returned.is_none());
    assert!(state.take_request().is_none());
    assert!(
        output.try_recv().is_err(),
        "Return retries cannot issue another Stop"
    );
    assert!(ProfileLedger::open(&dir).is_err());
    advance.try_send(()).unwrap();
    until(|| state.worker.priority.is_empty());
    state.tick(None, 10);
    assert!(state.returning);
    advance.try_send(()).unwrap();
    wait(&mut state, |state| state.returned.is_some());
    assert_eq!(
        state.take_request(),
        Some(ReviewRequest::ResumeReady {
            token,
            record: false
        })
    );
    let returned = state.take_returned_session().unwrap();
    assert_eq!(returned.profile_dir(), dir);
    assert!(state.is_holding_input());
    assert!(ProfileLedger::open(&dir).is_err());
    drop(returned);
    assert!(ProfileLedger::open(&dir).is_ok());
}

#[test]
fn accepted_mutation_finishes_durably_before_priority_return_even_when_queues_are_full() {
    for rerecord in [false, true] {
        let (_temporary, dir, session) = fixture();
        let (player, output, events) = ClipPlayer::fake();
        let mut state = TrainScoresState::with_player(player);
        let (worker, advance) = ReviewWorker::controlled(state.player.handle());
        state.worker = worker;
        state.open_view(&session, 10);
        let Some(ReviewRequest::Park { token }) = state.take_request() else {
            panic!()
        };
        assert!(state.accept_parked(token, session).is_ok());
        advance.try_send(()).unwrap();
        wait(&mut state, |state| state.parked);
        assert!(matches!(output.recv().unwrap(), Command::Arm(_)));
        let selected = state.rows[0].clone();
        let action = key(KeyCode::Char(if rerecord { 'r' } else { 'x' }));
        state.key(action, 20);
        assert!(state.mutation_pending);
        state.key(action, 21); // Duplicate action cannot consume another queue slot.
        assert_eq!(state.worker.send.len(), 1);
        state.request_resume(true);
        state.request_resume(false); // q overrides c while retaining the same stop.
        let generation = output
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
        state.tick(None, 22);
        assert!(state.output_drained && state.mutation_pending);
        assert!(
            state.worker.priority.is_empty(),
            "Return cannot overtake accepted mutation"
        );
        assert!(state.take_request().is_none());
        advance.try_send(()).unwrap(); // Execute the accepted mutation; event queue has capacity one.
        until(|| !state.worker.events.is_empty());
        state.worker.priority.try_send(Work::Refresh(0)).unwrap();
        state.tick(None, 23);
        assert!(!state.mutation_pending);
        assert!(
            !state.returning,
            "full Return queue keeps drained state for retry"
        );
        let catalog = ultra_personal::read_profile_catalog(&dir).unwrap();
        let changed = catalog
            .clips
            .iter()
            .find(|clip| clip.capture.utt_id == selected.utt_id)
            .unwrap();
        assert!(
            changed.withdrawn,
            "mutation acknowledgement follows durable withdrawal"
        );
        assert!(dir.join(&changed.capture.audio_relpath).is_file());
        advance.try_send(()).unwrap();
        until(|| state.worker.priority.is_empty());
        state.tick(None, 24);
        advance.try_send(()).unwrap();
        wait(&mut state, |state| state.returned.is_some());
        let session = state.take_returned_session().unwrap();
        assert_eq!(session.active_captures().unwrap().len(), 3);
        if rerecord {
            assert_eq!(session.top_prompt().unwrap().id, selected.prompt_id);
        }
        assert_eq!(
            state.take_request(),
            Some(ReviewRequest::ResumeReady {
                token,
                record: false
            })
        );
        assert!(state.is_holding_input());
        assert!(
            output.try_recv().is_err(),
            "queue retries must not restart playback or output drain"
        );
    }
}
