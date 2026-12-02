//! Delayed refinement preserves the capture's origin across later UI mode changes.
use super::*;
use std::time::Duration;

#[test]
fn passive_origin_is_job_owned_and_training_never_becomes_passive() {
    for passive in [false, true] {
        let (tx, rx) = bounded(16);
        let (entered_tx, entered) = bounded(1);
        let (release_tx, release) = bounded(1);
        let tap = Arc::new(TapControl::new(0, 0));
        let (queue, handle) = final_worker(
            tx,
            Arc::new(AtomicBool::new(false)),
            Arc::clone(&tap),
            move |_| {
                entered_tx.send(()).unwrap();
                release.recv_timeout(Duration::from_secs(2)).unwrap();
                Ok(RefineOutput {
                    text: "synthetic final".into(),
                    wall_ms: 0.0,
                    trace: None,
                    words: Vec::new(),
                })
            },
        );
        let snapshot = CommitSnapshot {
            provisional: String::new(),
            pcm: vec![42; 4800],
            pcm_truncated: false,
            start_sample: 90,
            end_sample: 4890,
            forced_advances: 0,
        };
        queue.submit_origin(0, snapshot, None, passive).unwrap();
        entered.recv_timeout(Duration::from_secs(2)).unwrap();
        tap.live_learn_active.store(!passive, Ordering::Release);
        tap.train_active.store(!passive, Ordering::Release);
        release_tx.send(()).unwrap();
        drop(queue);
        handle.join().unwrap();
        let messages: Vec<_> = rx.try_iter().collect();
        assert_eq!(
            messages
                .iter()
                .filter(|event| matches!(event, Wire::LiveLearnClip { .. }))
                .count(),
            usize::from(passive)
        );
        assert!(messages
            .iter()
            .any(|event| matches!(event, Wire::Ui(UiEvent::Final { id: 0, .. }))));
    }
}
