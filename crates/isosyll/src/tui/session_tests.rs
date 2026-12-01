//! Worker lifecycle, queue-bound, and final-text ordering witnesses.

use super::*;
use crate::tui::output::create;
use std::time::Duration;

fn snapshot() -> CommitSnapshot {
    CommitSnapshot {
        provisional: String::new(),
        pcm: vec![0],
        pcm_truncated: false,
        start_sample: 0,
        end_sample: 1,
        forced_advances: 0,
    }
}

#[test]
fn delayed_refinement_accepts_two_then_reports_overload_and_orders_empty_finals() {
    let (events_tx, events) = bounded(16);
    let (release_tx, release) = bounded(2);
    let (queue, handle) = final_worker(
        events_tx,
        Arc::new(AtomicBool::new(false)),
        Arc::new(TapControl::new(0, 0)),
        move |_| {
            release.recv().expect("release");
            Ok(RefineOutput {
                text: String::new(),
                wall_ms: 1.0,
                trace: None,
                words: Vec::new(),
            })
        },
    );
    queue.submit(0, snapshot()).expect("first");
    queue.submit(1, snapshot()).expect("second");
    assert!(queue
        .submit(2, snapshot())
        .expect_err("overload")
        .contains("overloaded"));
    release_tx.send(()).expect("release0");
    release_tx.send(()).expect("release1");
    drop(queue);
    let mut ids = Vec::new();
    while let Ok(message) = events.recv_timeout(Duration::from_secs(2)) {
        match message {
            Wire::Ui(UiEvent::Final { id, text, .. }) => {
                assert!(text.is_empty());
                ids.push(id);
            }
            Wire::RefinerDone => break,
            _ => {}
        }
    }
    handle.join().expect("worker");
    assert_eq!(ids, [0, 1]);
}

#[test]
fn errors_and_cancel_close_each_accepted_job_once() {
    for cancelled in [false, true] {
        let (tx, rx) = bounded(16);
        let (queue, handle) = final_worker(
            tx,
            Arc::new(AtomicBool::new(cancelled)),
            Arc::new(TapControl::new(0, 0)),
            |_| Err("fake delayed error".into()),
        );
        queue.submit(0, snapshot()).expect("accepted");
        drop(queue);
        handle.join().expect("worker");
        assert_eq!(
            rx.try_iter()
                .filter(|event| matches!(event, Wire::Ui(UiEvent::Incomplete { id: 0, .. })))
                .count(),
            1
        );
    }
}

#[test]
fn ordered_output_skips_empty_and_incomplete_without_losing_later_finals() {
    let directory = tempfile::tempdir().expect("tempdir");
    let path = directory.path().join("transcript.txt");
    let mut output = create(Some(&path)).expect("output");
    let mut ordered = OrderedFinals::default();
    ordered
        .complete(2, Some("LAST".into()), &mut output)
        .expect("later");
    ordered
        .complete(0, Some(String::new()), &mut output)
        .expect("empty");
    ordered.complete(1, None, &mut output).expect("incomplete");
    ordered
        .complete(2, Some("DUPLICATE".into()), &mut output)
        .expect("duplicate");
    assert_eq!(std::fs::read_to_string(path).expect("read"), "LAST\n");
    assert_eq!(ordered.next, 3);
}

#[test]
fn cancellation_during_refinement_cannot_publish_late_text() {
    let (tx, rx) = bounded(16);
    let (started_tx, started) = bounded(1);
    let (release_tx, release) = bounded(1);
    let cancel = Arc::new(AtomicBool::new(false));
    let (queue, handle) = final_worker(
        tx,
        Arc::clone(&cancel),
        Arc::new(TapControl::new(0, 0)),
        move |_| {
            started_tx.send(()).expect("started");
            release.recv().expect("release");
            Ok(RefineOutput {
                text: "LATE".into(),
                wall_ms: 1.0,
                trace: None,
                words: Vec::new(),
            })
        },
    );
    queue.submit(0, snapshot()).expect("accepted");
    started.recv().expect("running");
    cancel.store(true, Ordering::Release);
    release_tx.send(()).expect("release");
    drop(queue);
    handle.join().expect("worker");
    let messages: Vec<_> = rx.try_iter().collect();
    assert!(!messages
        .iter()
        .any(|m| matches!(m, Wire::Ui(UiEvent::Final { .. }))));
    assert_eq!(
        messages
            .iter()
            .filter(|m| matches!(m, Wire::Ui(UiEvent::Incomplete { id: 0, .. })))
            .count(),
        1
    );
}

#[test]
fn panicked_refiner_closes_accepted_jobs_instead_of_hanging() {
    let (tx, rx) = bounded(16);
    let (queue, handle) = final_worker(
        tx,
        Arc::new(AtomicBool::new(false)),
        Arc::new(TapControl::new(0, 0)),
        |_| panic!("fake refiner panic"),
    );
    queue.submit(0, snapshot()).expect("first");
    queue.submit(1, snapshot()).expect("second");
    drop(queue);
    handle.join().expect("caught panic");
    let messages: Vec<_> = rx.try_iter().collect();
    assert_eq!(
        messages
            .iter()
            .filter(|m| matches!(m, Wire::Ui(UiEvent::Incomplete { .. })))
            .count(),
        2
    );
    assert!(messages.iter().any(|m| matches!(m, Wire::RefinerDone)));
}

#[test]
fn delayed_training_result_keeps_frozen_context_and_dictation_final_independent() {
    let (tx, rx) = bounded(16);
    let (started_tx, started) = bounded(1);
    let (release_tx, release) = bounded(1);
    let tap = Arc::new(TapControl::new(0, 0));
    tap.train_active.store(true, Ordering::Release);
    let (queue, handle) = final_worker(
        tx,
        Arc::new(AtomicBool::new(false)),
        Arc::clone(&tap),
        move |_| {
            started_tx.send(()).unwrap();
            release.recv().unwrap();
            Ok(RefineOutput {
                text: "DICTATION FINAL".into(),
                wall_ms: 1.0,
                trace: None,
                words: Vec::new(),
            })
        },
    );
    let context = ultra_personal::TrainingContext {
        session_id: "frozen-session".into(),
        generation: 4,
        attempt_id: 7,
        prompts: ultra_personal::builtin_starter_prompts()
            .into_iter()
            .take(3)
            .collect(),
        target_rate: ultra_personal::RateBucket::Fast,
        chain_revision_id: "frozen-mic".into(),
        presented_attempt_id: 7,
        source_fence: 1,
    };
    let take = TrainingTake::freeze(context.clone(), &snapshot(), false);
    queue.submit_training(0, snapshot(), Some(take)).unwrap();
    started.recv().unwrap();
    // Leaving Train after submission must not change the worker's data association.
    // UI validates/discards this original context; ordinary dictation still completes.
    tap.train_active.store(false, Ordering::Release);
    release_tx.send(()).unwrap();
    drop(queue);
    handle.join().unwrap();
    let messages: Vec<_> = rx.try_iter().collect();
    assert!(messages.iter().any(|event| matches!(event,
        Wire::TrainSegment { take, text, .. }
            if take.context == context && text == "DICTATION FINAL"
    )));
    assert!(messages.iter().any(|event| matches!(event,
        Wire::Ui(UiEvent::Final { id: 0, text, .. }) if text == "DICTATION FINAL"
    )));
}

#[test]
fn entering_train_during_dictation_refinement_cannot_relabel_its_audio() {
    let (tx, rx) = bounded(16);
    let tap = Arc::new(TapControl::new(0, 0));
    let (queue, handle) = final_worker(
        tx,
        Arc::new(AtomicBool::new(false)),
        Arc::clone(&tap),
        |_| {
            Ok(RefineOutput {
                text: "ORDINARY".into(),
                wall_ms: 1.0,
                trace: None,
                words: Vec::new(),
            })
        },
    );
    queue.submit(0, snapshot()).unwrap();
    tap.train_active.store(true, Ordering::Release);
    drop(queue);
    handle.join().unwrap();
    let messages: Vec<_> = rx.try_iter().collect();
    assert!(!messages
        .iter()
        .any(|event| matches!(event, Wire::TrainSegment { .. })));
    assert!(messages
        .iter()
        .any(|event| matches!(event, Wire::Ui(UiEvent::Final { .. }))));
}
