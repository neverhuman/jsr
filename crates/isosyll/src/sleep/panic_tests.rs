//! Detector unwinds must preserve all pending/future PCM without a global hook change.

use std::sync::atomic::{AtomicBool, AtomicUsize};

use super::*;

struct FallibleClassifier {
    panic_now: Arc<AtomicBool>,
    calls: Arc<AtomicUsize>,
    score: f32,
}

impl Classifier for FallibleClassifier {
    fn predict(&mut self, _: &[i16; EARSHOT_FRAME]) -> f32 {
        self.calls.fetch_add(1, Ordering::Relaxed);
        assert!(
            !self.panic_now.load(Ordering::Relaxed),
            "injected classifier failure"
        );
        self.score
    }
}

fn fallible_route(score: f32) -> (Route, Arc<AtomicBool>, Arc<AtomicUsize>) {
    let panic_now = Arc::new(AtomicBool::new(false));
    let calls = Arc::new(AtomicUsize::new(0));
    let mut route = Route::new(true);
    route.detectors = Detectors::new(Box::new(FallibleClassifier {
        panic_now: Arc::clone(&panic_now),
        calls: Arc::clone(&calls),
        score,
    }));
    (route, panic_now, calls)
}

#[test]
fn classifier_panic_replays_every_pending_sample_then_all_future_pcm() {
    let (mut route, panic_now, calls) = fallible_route(0.0);
    route
        .ingest(&[0; 30_000])
        .expect("detector-classified quiet");
    assert_eq!(route.stats().state, ModelState::Sleeping);
    let before_failure = calls.load(Ordering::Relaxed);
    panic_now.store(true, Ordering::Relaxed);
    route.ingest(&[0; 320]).expect("recoverable detector panic");
    let pending_start = route.cursor;
    assert_eq!(pending_start, 30_208 - REPLAY_SAMPLES - 1);
    assert!(
        !detector_panic_is_recoverable(),
        "scope leaked after unwinding"
    );
    assert!(route.stats().detector_failed);
    assert!(route
        .stats()
        .warning
        .expect("warning")
        .contains("classifier panicked"));
    assert_eq!(
        route.stats().last_wake_reason,
        Some(WakeReason::DetectorFailure)
    );
    assert_eq!(calls.load(Ordering::Relaxed), before_failure + 1);

    let mut actual: Vec<i16> = drain(&mut route, false, false)
        .iter()
        .flat_map(|chunk| chunk.pcm.iter().copied())
        .collect();
    let future: Vec<i16> = (0..41_037)
        .map(|index| (index % 1_771) as i16 - 800)
        .collect();
    for packet in future.chunks(137) {
        route.ingest(packet).expect("continuous fallback input");
        actual.extend(
            drain(&mut route, false, false)
                .iter()
                .flat_map(|chunk| chunk.pcm.iter().copied()),
        );
        conservation(&route);
        assert_eq!(route.stats().state, ModelState::Active);
    }
    route.finish_input().expect("fallback EOF");
    actual.extend(
        drain(&mut route, false, false)
            .iter()
            .flat_map(|chunk| chunk.pcm.iter().copied()),
    );
    let mut expected = vec![0; 30_320];
    expected.extend_from_slice(&future);
    assert_eq!(actual, expected[pending_start as usize..]);
    assert_eq!(
        calls.load(Ordering::Relaxed),
        before_failure + 1,
        "broken detector was called again"
    );
    let stats = route.stats();
    assert_eq!(stats.captured_samples, expected.len() as u64);
    assert_eq!(stats.skipped_samples, pending_start);
    assert_eq!(
        stats.forwarded_samples,
        expected.len() as u64 - pending_start
    );
    assert_eq!(stats.pending_samples, 0);
    assert!(route.is_done());
    conservation(&route);
}

#[test]
fn active_classifier_panic_keeps_the_current_epoch_and_contiguous_pcm() {
    let (mut route, panic_now, calls) = fallible_route(0.9);
    route.ingest(&[0; 320]).expect("classifier wake");
    let first = drain(&mut route, false, false);
    assert!(first[0].begin_epoch);
    panic_now.store(true, Ordering::Relaxed);
    route.ingest(&[17; 640]).expect("active detector panic");
    let next = drain(&mut route, false, false);
    assert_eq!(next[0].start_sample, 320);
    assert!(next.iter().all(|chunk| !chunk.begin_epoch));
    assert_eq!(route.stats().wake_count, 1);
    assert!(route.stats().detector_failed);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    conservation(&route);
}

#[test]
fn detector_panic_during_eof_padding_forwards_only_real_pending_audio() {
    let (mut route, panic_now, calls) = fallible_route(0.0);
    route.ingest(&[0; 17]).expect("real short tail");
    panic_now.store(true, Ordering::Relaxed);
    route
        .finish_input()
        .expect("recoverable padded detector evaluation");
    let chunks = drain(&mut route, false, false);
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].pcm, [0; 17]);
    assert_eq!(chunks[0].start_sample, 0);
    assert_eq!(route.stats().captured_samples, 17);
    assert_eq!(route.stats().forwarded_samples, 17);
    assert_eq!(route.stats().padded_earshot_samples, 239);
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert!(!detector_panic_is_recoverable());
    conservation(&route);
}
