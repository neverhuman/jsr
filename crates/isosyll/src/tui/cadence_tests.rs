use super::*;

fn ms(value: u64) -> Duration {
    Duration::from_millis(value)
}

#[test]
fn fifty_ms_deadlines_are_independent_of_twenty_ms_packet_boundaries() {
    let mut clock = VisualClock::default();
    clock.configure(true, 20, ms(0));
    let mut sampled = Vec::new();
    for now in 0..=200 {
        // Packets publish at 0/20/40/60/...; UI deadlines still fire at 50/100/150/200.
        if now % 20 == 0 {
            clock.configure(true, 20, ms(now));
        }
        if clock.take_due(ms(now)).is_some() {
            sampled.push(now);
        }
    }
    assert_eq!(sampled, [50, 100, 150, 200]);
}

#[test]
fn pause_freeze_and_eof_have_no_timer_and_resume_resets_phase() {
    for stopped_at in [70, 150, 230] {
        let mut clock = VisualClock::default();
        clock.configure(true, 20, ms(0));
        assert!(clock.configure(false, 20, ms(stopped_at)));
        assert_eq!(clock.wait(ms(10_000)), None);
        assert!(clock.take_due(ms(10_000)).is_none());
        clock.configure(true, 20, ms(10_000));
        assert_eq!(clock.wait(ms(10_000)), Some(ms(50)));
        assert!(clock.take_due(ms(10_049)).is_none());
        assert!(clock.take_due(ms(10_050)).is_some());
    }
}

#[test]
fn missed_ticks_coalesce_without_catch_up_and_input_draws_do_not_move_phase() {
    let mut clock = VisualClock::default();
    clock.configure(true, 20, ms(0));
    let tick = clock.take_due(ms(181)).expect("one late sample");
    assert_eq!(tick.missed, 2);
    assert_eq!(tick.lateness, ms(131));
    assert!(clock.take_due(ms(181)).is_none());
    assert_eq!(clock.wait(ms(181)), Some(ms(19)));
    // An input draw between ticks has no API that can reset this phase.
    assert_eq!(clock.wait(ms(193)), Some(ms(7)));
    assert!(clock.take_due(ms(200)).is_some());
}

#[test]
fn timing_window_is_bounded_and_paused_time_is_excluded() {
    let mut timings = UiTimings::new();
    for index in 0..1_000 {
        timings.drawn(ms(index * 50), ms(index * 50 + 2), true);
    }
    assert_eq!(timings.frame_intervals.len(), TIMING_WINDOW);
    assert_eq!(timings.renders.len(), TIMING_WINDOW);
    timings.reset_phase();
    timings.drawn(ms(100_000), ms(100_003), true);
    timings.drawn(ms(100_007), ms(100_008), false);
    timings.drawn(ms(100_050), ms(100_052), true);
    let snapshot = timings.snapshot();
    assert_eq!(snapshot.frame_p50_ms, Some(50.0));
    assert_eq!(snapshot.frame_max_ms, Some(50.0));
    assert!(snapshot.render_p95_ms.is_some());
}
