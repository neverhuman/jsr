use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use super::detectors::{Classifier, Detectors, EARSHOT_FRAME};
use super::*;

struct Score(Arc<AtomicU32>);

impl Classifier for Score {
    fn predict(&mut self, _: &[i16; EARSHOT_FRAME]) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }
}

fn controlled(enabled: bool, score: f32) -> (Route, Arc<AtomicU32>) {
    let value = Arc::new(AtomicU32::new(score.to_bits()));
    let mut route = Route::new(enabled);
    route.detectors = Detectors::new(Box::new(Score(Arc::clone(&value))));
    (route, value)
}

fn conservation(route: &Route) {
    let stats = route.stats();
    assert_eq!(
        stats.captured_samples,
        stats.forwarded_samples + stats.skipped_samples + stats.pending_samples
    );
    assert!(stats.journal_samples <= JOURNAL_SAMPLES);
}

fn drain(route: &mut Route, armed: bool, activity: bool) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    while let Some(chunk) = route.next_chunk().expect("take chunk") {
        route
            .complete_chunk(chunk.end_sample(), armed, activity)
            .expect("complete chunk");
        chunks.push(chunk);
        conservation(route);
    }
    chunks
}

#[test]
fn digital_silence_never_forwards_or_notifies_inference() {
    let mut route = Route::new(true);
    for _ in 0..3_100 {
        route.ingest(&[0; 320]).expect("capture silence");
        assert!(!route.has_work());
        assert!(route.next_chunk().expect("sleeping").is_none());
        conservation(&route);
    }
    route.finish_input().expect("EOF");
    assert!(route.next_chunk().expect("no silence decode").is_none());
    assert!(route.is_done());
    let stats = route.stats();
    assert_eq!(stats.captured_samples, 992_000);
    assert_eq!(stats.forwarded_samples, 0);
    assert_eq!(stats.skipped_samples, 992_000);
    assert_eq!(stats.pending_samples, 0);
    assert_eq!(stats.wake_count, 0);
    assert_eq!(stats.journal_high_water, JOURNAL_SAMPLES);
}

#[test]
fn continuous_mode_preserves_every_sample_with_arbitrary_packets() {
    let input: Vec<i16> = (0..97_213).map(|i| (i % 64_000) as i16).collect();
    let mut route = Route::new(false);
    let mut output = Vec::new();
    let mut position = 0;
    let mut random = 73_u32;
    while position < input.len() {
        random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let size = ((random as usize % 1_337) + 1).min(input.len() - position);
        route
            .ingest(&input[position..position + size])
            .expect("capture");
        position += size;
        for chunk in drain(&mut route, false, false) {
            assert_eq!(chunk.start_sample, output.len() as u64);
            assert!(!chunk.begin_epoch);
            assert_eq!(chunk.pcm.len(), CHUNK_SAMPLES);
            output.extend_from_slice(&chunk.pcm);
        }
    }
    route.finish_input().expect("EOF");
    for chunk in drain(&mut route, false, false) {
        assert_eq!(chunk.start_sample, output.len() as u64);
        output.extend_from_slice(&chunk.pcm);
    }
    assert_eq!(output, input);
    assert_eq!(route.stats().skipped_samples, 0);
    assert_eq!(route.stats().earshot_frames, 0);
    assert!(route.is_done());
}

#[test]
fn classifier_threshold_wakes_even_when_acoustic_gate_is_cold() {
    let (mut route, _) = controlled(true, 0.5);
    route.ingest(&[0; 320]).expect("capture");
    assert_eq!(route.stats().last_wake_reason, Some(WakeReason::Earshot));
    let chunks = drain(&mut route, false, false);
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].start_sample, 0);
    assert!(chunks[0].begin_epoch);
}

#[test]
fn sentinel_wakes_even_when_classifier_rejects_a_fricative_onset() {
    let (mut route, _) = controlled(true, 0.0);
    route.ingest(&[0; 32_000]).expect("noise calibration");
    let onset: Vec<i16> = (0..1_600)
        .map(|i| if i % 2 == 0 { 180 } else { -180 })
        .collect();
    route.ingest(&onset).expect("fricative onset");
    assert_eq!(route.stats().wake_count, 1);
    assert_eq!(route.stats().last_wake_reason, Some(WakeReason::Sentinel));
    let chunks = drain(&mut route, true, true);
    assert!(chunks[0].start_sample < 32_000);
    assert!(chunks.iter().flat_map(|c| c.pcm.iter()).any(|s| *s != 0));
}

#[test]
fn one_second_wake_replay_is_absolute_and_never_duplicates_old_forwarding() {
    let (mut route, score) = controlled(true, 0.0);
    route.ingest(&[0; 48_000]).expect("silence");
    score.store(0.8_f32.to_bits(), Ordering::Relaxed);
    route.ingest(&[0; 320]).expect("wake");
    let chunks = drain(&mut route, false, false);
    let first_start = chunks[0].start_sample;
    assert_eq!(first_start, 48_128 - REPLAY_SAMPLES);
    assert!(chunks[0].begin_epoch);
    for pair in chunks.windows(2) {
        assert_eq!(pair[0].end_sample(), pair[1].start_sample);
        assert!(!pair[1].begin_epoch);
    }
    let old_end = chunks.last().expect("forwarded").end_sample();
    score.store(0.0_f32.to_bits(), Ordering::Relaxed);
    for _ in 0..110 {
        route.ingest(&[0; 320]).expect("quiet");
        drain(&mut route, false, false);
    }
    assert_eq!(route.stats().state, ModelState::Sleeping);
    route.ingest(&[0; 160]).expect("short quiet");
    score.store(1.0_f32.to_bits(), Ordering::Relaxed);
    route.ingest(&[0; 320]).expect("second wake");
    let chunks = drain(&mut route, false, false);
    assert!(!chunks.is_empty());
    assert!(chunks[0].start_sample >= old_end);
    conservation(&route);
}

#[test]
fn armed_segment_and_model_activity_prevent_sleep() {
    let (mut route, score) = controlled(true, 1.0);
    route.ingest(&[0; 320]).expect("wake");
    drain(&mut route, true, true);
    score.store(0.0_f32.to_bits(), Ordering::Relaxed);
    for _ in 0..130 {
        route.ingest(&[0; 320]).expect("quiet");
        drain(&mut route, true, false);
    }
    assert_eq!(route.stats().state, ModelState::Active);
    for _ in 0..110 {
        route.ingest(&[0; 320]).expect("model activity");
        drain(&mut route, false, true);
    }
    assert_eq!(route.stats().state, ModelState::Active);
    for _ in 0..101 {
        route.ingest(&[0; 320]).expect("quiet");
        drain(&mut route, false, false);
    }
    assert_eq!(route.stats().state, ModelState::Sleeping);
}

#[test]
fn delayed_consumer_never_sleeps_across_required_backlog() {
    let (mut route, score) = controlled(true, 1.0);
    route.ingest(&[0; 320]).expect("wake");
    score.store(0.0_f32.to_bits(), Ordering::Relaxed);
    route.ingest(&[0; 96_000]).expect("lagged audio");
    let first = route.next_chunk().expect("chunk").expect("required");
    route
        .complete_chunk(first.end_sample(), false, false)
        .expect("feedback");
    assert_eq!(route.stats().state, ModelState::Active);
    assert!(route.stats().pending_samples > QUIET_SAMPLES);
    let chunks = drain(&mut route, false, false);
    assert_eq!(chunks.last().expect("last").end_sample(), 96_320);
    assert_eq!(route.stats().forwarded_samples, 96_320);
    assert_eq!(route.stats().state, ModelState::Sleeping);
    conservation(&route);
}

#[test]
fn saturation_stops_before_required_unread_audio_is_overwritten() {
    let mut route = Route::new(false);
    route
        .ingest(&vec![11; JOURNAL_SAMPLES])
        .expect("full required journal");
    assert!(route
        .ingest(&[12])
        .expect_err("explicit stop")
        .contains("would be overwritten"));
    assert_eq!(route.journal.base(), 0);
    assert_eq!(route.stats().captured_samples, JOURNAL_SAMPLES as u64);
    assert_eq!(route.stats().state, ModelState::Failed);
    assert!(route.next_chunk().is_err());
    conservation(&route);
}

#[test]
fn detector_failure_replays_pending_then_stays_continuous() {
    let (mut route, score) = controlled(true, 0.0);
    route.ingest(&[0; 30_000]).expect("silence");
    let pending_start = route.cursor;
    score.store(f32::NAN.to_bits(), Ordering::Relaxed);
    route
        .ingest(&[0; 320])
        .expect("detector fallback is nonfatal");
    // Before the failing full frame, newly classified silence can still expire.
    // At frame end 30208, every one of the then-pending 16001 samples is retained.
    let pending_at_failure = route.cursor;
    assert_eq!(pending_at_failure, 30_208 - REPLAY_SAMPLES - 1);
    assert!(pending_at_failure >= pending_start);
    assert!(route.stats().detector_failed);
    assert!(route
        .stats()
        .warning
        .expect("visible warning")
        .contains("continuous ASR"));
    let chunks = drain(&mut route, false, false);
    assert_eq!(chunks[0].start_sample, pending_at_failure);
    assert_eq!(
        route.stats().last_wake_reason,
        Some(WakeReason::DetectorFailure)
    );
    for _ in 0..120 {
        route.ingest(&[0; 320]).expect("continuous after failure");
        drain(&mut route, false, false);
    }
    assert_eq!(route.stats().state, ModelState::Active);
    conservation(&route);
}

#[test]
fn short_startup_and_eof_audible_tails_forward_real_samples_only() {
    for length in [1, 17, 159, 255, 960] {
        let (mut route, _) = controlled(true, 0.0);
        let pcm: Vec<i16> = (0..length)
            .map(|i| if i % 2 == 0 { 64 } else { -64 })
            .collect();
        route.ingest(&pcm).expect("short input");
        route.finish_input().expect("padded detector EOF");
        let chunks = drain(&mut route, false, false);
        let forwarded: Vec<i16> = chunks.iter().flat_map(|c| c.pcm.iter().copied()).collect();
        assert_eq!(forwarded, pcm, "short startup length {length}");
        assert_eq!(route.stats().captured_samples, length as u64);
        assert_eq!(route.stats().forwarded_samples, length as u64);
        assert_eq!(route.stats().pending_samples, 0);
        assert!(route.is_done());
        assert_eq!(route.stats().earshot_frames, (length as u64).div_ceil(256));
        conservation(&route);
    }
}

#[test]
fn late_short_eof_onset_survives_without_padding_capture_timeline() {
    let (mut route, _) = controlled(true, 0.0);
    route.ingest(&[0; 64_000]).expect("silence");
    route.ingest(&[200; 37]).expect("short audible EOF");
    route.finish_input().expect("EOF");
    // The padded detector hop may itself protect this real onset; the audible
    // guard is needed only when both detectors reject the short tail.
    assert!(matches!(
        route.stats().last_wake_reason,
        Some(WakeReason::Sentinel | WakeReason::EofAudible)
    ));
    let chunks = drain(&mut route, false, false);
    assert_eq!(chunks.last().expect("tail").end_sample(), 64_037);
    let tail: Vec<i16> = chunks.iter().flat_map(|c| c.pcm.iter().copied()).collect();
    assert_eq!(&tail[tail.len() - 37..], &[200; 37]);
    assert_eq!(route.stats().forwarded_samples, REPLAY_SAMPLES);
    conservation(&route);
}

#[test]
fn one_in_flight_chunk_and_exact_completion_are_enforced() {
    let mut route = Route::new(false);
    route.ingest(&[0; 640]).expect("capture");
    let first = route.next_chunk().expect("take").expect("chunk");
    assert!(route.next_chunk().is_err());
    assert!(route
        .complete_chunk(first.end_sample() - 1, false, false)
        .is_err());
    route
        .complete_chunk(first.end_sample(), false, false)
        .expect("matching completion");
    assert_eq!(
        route
            .next_chunk()
            .expect("take next")
            .expect("chunk")
            .start_sample,
        320
    );
}

#[test]
fn capture_discontinuity_never_enters_detector_fallback() {
    let mut route = Route::new(true);
    route.ingest(&[0; 320]).expect("capture");
    route.fail("capture gap at input frame 960".into());
    assert!(route.ingest(&[0; 320]).is_err());
    assert!(route.next_chunk().is_err());
    assert_eq!(route.stats().state, ModelState::Failed);
    assert!(!route.stats().detector_failed);
    conservation(&route);
}

#[test]
fn completed_snapshots_stop_accumulating_model_duty_time() {
    let mut route = Route::new(false);
    route.finish_input().expect("empty EOF");
    let before = route.stats();
    assert!(before.measured_at.is_none());
    assert_eq!(
        before.refreshed().state_durations_ms,
        before.state_durations_ms
    );
    assert!(route.is_done());
    assert!(route.ingest(&[0]).is_err());
}

#[test]
fn wake_latency_records_are_bounded_and_do_not_change_audio_ranges() {
    let (mut route, score) = controlled(true, 0.0);
    let mut previous_end = 0;
    for _ in 0..270 {
        score.store(1.0_f32.to_bits(), Ordering::Relaxed);
        route.ingest(&[0; 320]).expect("wake");
        let chunks = drain(&mut route, false, false);
        assert!(chunks[0].start_sample >= previous_end);
        previous_end = chunks.last().expect("first chunk").end_sample();
        score.store(0.0_f32.to_bits(), Ordering::Relaxed);
        for _ in 0..101 {
            route.ingest(&[0; 320]).expect("quiet");
            let chunks = drain(&mut route, false, false);
            if let Some(last) = chunks.last() {
                previous_end = last.end_sample();
            }
        }
        assert_eq!(route.stats().state, ModelState::Sleeping);
    }
    let stats = route.stats();
    assert_eq!(stats.wake_count, 270);
    assert_eq!(stats.wake_records.len(), 256);
    assert!(stats
        .wake_records
        .iter()
        .all(|r| r.detector_to_first_forward_ms.is_finite()
            && r.detector_to_first_forward_ms >= 0.0
            && r.capture_samples_at_first_forward >= r.source_sample));
    conservation(&route);
}

#[path = "detector_tests.rs"]
mod detector_tests;

#[path = "panic_tests.rs"]
mod panic_tests;
