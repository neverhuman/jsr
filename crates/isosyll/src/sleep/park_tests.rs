use super::*;

fn consume(route: &mut Route) -> Vec<i16> {
    let mut pcm = Vec::new();
    while let Some(chunk) = route.next_chunk().unwrap() {
        let end = chunk.end_sample();
        pcm.extend(chunk.pcm);
        route.complete_chunk(end, false, false).unwrap();
    }
    pcm
}

#[test]
fn park_waits_for_inflight_chunk_and_short_tail_without_becoming_permanent_eof() {
    let mut route = Route::new(false);
    route.ingest(&[71; 777]).unwrap();
    let first = route.next_chunk().unwrap().unwrap();
    route.park_input(9).unwrap();
    assert!(route.take_park_boundary().is_none());
    assert!(route.can_resume(9).is_err());
    route
        .complete_chunk(first.end_sample(), false, false)
        .unwrap();
    assert_eq!(consume(&mut route).len(), 457);
    assert!(!route.is_done());
    assert_eq!(route.take_park_boundary(), Some(9));
    assert_eq!(route.take_park_boundary(), None);
    assert!(route.resume_input(10).is_err());
    assert!(route.ingest(&[2]).is_err());
    route.resume_input(9).unwrap();
    assert_eq!(route.stats().captured_samples, 777);
    assert_eq!(route.journal.base(), 777);
    assert_eq!(route.journal.len(), 0);
    assert_eq!(route.next_wake_start(), 777);
    route.ingest(&[23; 320]).unwrap();
    let next = route.next_chunk().unwrap().unwrap();
    assert_eq!(next.start_sample, 777);
    assert!(next.begin_epoch);
    assert_eq!(next.pcm, vec![23; 320]);
}

#[test]
fn repeated_epochs_never_replay_old_preroll_and_stop_while_parked_finishes() {
    let mut route = Route::new(false);
    let mut end = 0;
    for token in 1..=5 {
        let pcm = vec![token as i16; 641];
        route.ingest(&pcm).unwrap();
        route.park_input(token).unwrap();
        assert_eq!(consume(&mut route), pcm);
        end += 641;
        assert_eq!(route.stats().captured_samples, end);
        assert_eq!(route.take_park_boundary(), Some(token));
        route.resume_input(token).unwrap();
        assert_eq!(route.next_wake_start(), end);
        assert_eq!(route.detector_epoch_start, end);
    }
    route.park_input(6).unwrap();
    assert_eq!(route.take_park_boundary(), Some(6));
    route.finish_parked_input().unwrap();
    assert!(route.is_done());
    assert!(route.resume_input(6).is_err());
}

#[test]
fn sleeping_epoch_does_not_retain_previous_microphone_audio_on_resume() {
    let mut route = Route::new(true);
    route.ingest(&[0; 5000]).unwrap();
    route.park_input(1).unwrap();
    consume(&mut route);
    assert_eq!(route.take_park_boundary(), Some(1));
    route.resume_input(1).unwrap();
    assert_eq!(route.state, ModelState::Sleeping);
    assert_eq!(route.next_wake_start(), 5000);
    assert!(!route.journal.audible_tail(1280));
    assert!(route.journal.copy(4999, &mut [0]).is_err());
}

#[test]
fn disconnect_boundary_drains_accepted_prefix_and_reconnects_monotonically() {
    let mut route = Route::new(false);
    route.ingest(&[41; 700]).unwrap();
    let first = route.next_chunk().unwrap().unwrap();
    route.disconnect_input("mic disconnected".into()).unwrap();
    assert!(!route.is_done());
    assert!(route.take_disconnect_boundary().is_none());
    assert!(!route.can_reconnect());

    route
        .complete_chunk(first.end_sample(), true, true)
        .unwrap();
    assert_eq!(consume(&mut route).len(), 380);
    assert!(!route.is_done());
    assert_eq!(
        route.take_disconnect_boundary().as_deref(),
        Some("mic disconnected")
    );
    assert_eq!(route.take_disconnect_boundary(), None);
    assert!(route.can_reconnect());
    assert!(route.ingest(&[9]).is_err());

    route.reconnect_input().unwrap();
    assert_eq!(route.stats().captured_samples, 700);
    assert_eq!(route.journal.base(), 700);
    assert_eq!(route.journal.len(), 0);
    route.ingest(&[19; 320]).unwrap();
    let next = route.next_chunk().unwrap().unwrap();
    assert_eq!(next.start_sample, 700);
    assert!(next.begin_epoch);
    assert_eq!(next.pcm, vec![19; 320]);
}

#[test]
fn disconnect_allows_clean_stop_and_park_transition() {
    let mut route = Route::new(true);
    route.ingest(&[0; 2000]).unwrap();
    route.disconnect_input("route changed".into()).unwrap();
    assert_eq!(
        route.take_disconnect_boundary().as_deref(),
        Some("route changed")
    );
    assert!(!route.is_done());
    route.finish_disconnected_input().unwrap();
    assert!(route.is_done());

    let mut parked_route = Route::new(true);
    parked_route.ingest(&[0; 2000]).unwrap();
    parked_route
        .disconnect_input("route changed".into())
        .unwrap();
    assert_eq!(
        parked_route.take_disconnect_boundary().as_deref(),
        Some("route changed")
    );
    parked_route.park_disconnected_input(7).unwrap();
    assert_eq!(parked_route.take_park_boundary(), Some(7));
    parked_route.resume_input(7).unwrap();
    assert_eq!(parked_route.state, ModelState::Sleeping);
}
