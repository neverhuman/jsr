use super::*;

#[test]
fn visual_tiers_parse_and_step_monotonically() {
    assert_eq!(
        "studio".parse::<VisualTier>().unwrap(),
        VisualTier::V2Studio
    );
    assert_eq!("0".parse::<VisualTier>().unwrap(), VisualTier::V0Stealth);
    assert_eq!(
        "cinema".parse::<VisualTier>().unwrap(),
        VisualTier::V5Cinema
    );
    assert!("bogus".parse::<VisualTier>().is_err());
    assert_eq!(VisualTier::V0Stealth.step_down(), VisualTier::V0Stealth);
    assert_eq!(VisualTier::V5Cinema.step_up(), VisualTier::V5Cinema);
    assert!(!VisualTier::V0Stealth.wants_waveform());
    assert!(VisualTier::V1Crisp.wants_waveform());
    assert!(!VisualTier::V1Crisp.wants_mel());
    assert!(VisualTier::V2Studio.wants_mel());
    assert!(VisualTier::V3XRay.wants_layers());
    assert!(VisualTier::V4Lens.wants_attention());
    assert!(VisualTier::V5Cinema.wants_fx());
}

#[test]
fn governor_obeys_hysteresis_and_backlog_guard() {
    let mut g = Governor::new(VisualTier::V5Cinema, false);
    assert!(!g.force_sweep());
    assert!(g.fx_allowed(false));
    assert_eq!(g.fps_cap(false), 2);

    // Sustained 2 s TTY overrun forces Sweep first.
    assert!(!g.observe(GovernorSample {
        now_ms: 0,
        tty_kibs: 2_000.0,
        ..Default::default()
    }));
    assert!(g.observe(GovernorSample {
        now_ms: 2_000,
        tty_kibs: 2_000.0,
        ..Default::default()
    }));
    assert!(g.force_sweep());
    assert_eq!(g.reason(), "TTY cap");

    // Emergency audio backlog drops immediately by 2 steps.
    assert!(g.observe(GovernorSample {
        now_ms: 2_500,
        audio_backlog_ms: 800.0,
        ..Default::default()
    }));
    assert!(!g.fx_allowed(false));
    assert_eq!(g.reason(), "audio backlog");

    // Must hold 5 s + 10 s comfortable before stepping back up.
    assert!(!g.observe(GovernorSample {
        now_ms: 8_000,
        ..Default::default()
    }));
    assert!(!g.observe(GovernorSample {
        now_ms: 17_000,
        ..Default::default()
    }));
    assert!(g.observe(GovernorSample {
        now_ms: 18_500,
        ..Default::default()
    }));
}
