use super::*;
use ultra_personal::{builtin_starter_prompts, DeviceIdentity, RateBucket, TrainingPhase};

pub(super) fn context(attempt_id: u64) -> TrainingContext {
    TrainingContext {
        session_id: "fixture-session".into(),
        generation: 2,
        attempt_id,
        prompts: builtin_starter_prompts().into_iter().take(3).collect(),
        target_rate: RateBucket::Normal,
        chain_revision_id: "fixture-chain".into(),
        presented_attempt_id: attempt_id,
        source_fence: 0,
    }
}

fn device() -> DeviceIdentity {
    DeviceIdentity {
        os: "macos".into(),
        backend: "fixture".into(),
        device_id: Some("isolated-training-fixture".into()),
        device_name: "fixture".into(),
        sample_rate_hz: 48_000,
        channels: 1,
        sample_format: "i16".into(),
        channel_policy: "mono".into(),
    }
}

fn app() -> crate::tui::app::App {
    crate::tui::app::App::new(
        "fixture".into(),
        "16000 Hz mono".into(),
        "fixture".into(),
        "fixture".into(),
        crate::tui::scheduler::PowerMode::Auto,
        true,
    )
}

#[test]
fn render_request_waits_for_actual_retained_pcm_instead_of_a_fixed_two_seconds() {
    let mut bridge = TrainingBridge::default();
    bridge.fence(100);
    assert!(bridge.ready(100_000, false).is_none());
    bridge.request(Some(context(1)));
    bridge.fence(4_000);
    assert!(bridge.ready(3_999, false).is_none());
    assert!(bridge.active().is_none());
    bridge.fence(90_000); // Fence freezes on the first source observation.
    assert!(bridge.ready(4_000, true).is_none()); // Pre-existing speech never gets relabelled.
    let ready = bridge
        .ready(4_000, false)
        .expect("actual retained boundary reached");
    assert_eq!(ready.source_fence, 4_000);
    bridge.activate(ready.clone());
    assert_eq!(bridge.active(), Some(ready));
    assert!(bridge.ready(100_000, false).is_none());
}

#[test]
fn fresh_endpoint_rearms_immediately_but_old_wake_preroll_stays_blocked() {
    let mut bridge = TrainingBridge::default();
    bridge.request(Some(context(2)));
    bridge.fence(48_000);
    // Empty retained PCM after an endpoint needs no arbitrary additional padding.
    assert!(bridge.ready(48_000, false).is_some());
    // A wake whose earliest PCM still precedes the presentation remains ineligible.
    let captured = 63_999_u64;
    assert!(bridge
        .ready(captured.saturating_sub(MAX_PRE_ROLL), false)
        .is_none());
    assert!(bridge.ready(64_000 - MAX_PRE_ROLL, false).is_some());
}

#[test]
fn sleeping_entry_reaches_read_during_silence_without_decoding() {
    let mut route = crate::sleep::Route::new(true);
    let mut bridge = TrainingBridge::default();
    bridge.request(Some(context(1)));
    bridge.fence(8_000);
    for _ in 0..74 {
        route.ingest(&[0; 320]).unwrap();
    }
    assert_eq!(route.stats().state, crate::sleep::ModelState::Sleeping);
    assert_eq!(route.next_wake_start(), 7_680);
    assert!(bridge.ready(route.next_wake_start(), false).is_none());
    route.ingest(&[0; 320]).unwrap();
    assert_eq!(route.next_wake_start(), 8_000);
    let ready = bridge
        .ready(route.next_wake_start(), false)
        .expect("READ during silence");
    bridge.activate(ready);
    assert!(bridge.active().is_some());
    assert_eq!(route.stats().forwarded_samples, 0);
    assert!(route.next_chunk().unwrap().is_none());
}

#[test]
fn rate_skip_undo_or_exit_cannot_reactivate_an_obsolete_source_ack() {
    let mut bridge = TrainingBridge::default();
    bridge.request(Some(context(1)));
    bridge.fence(1_000);
    let stale = bridge.ready(40_000, false).unwrap();
    bridge.request(Some(context(2)));
    bridge.activate(stale);
    assert!(bridge.active().is_none());
    bridge.fence(50_000);
    let fresh = bridge.ready(100_000, false).unwrap();
    bridge.request(None);
    bridge.activate(fresh);
    assert!(bridge.active().is_none());
}

#[test]
fn idle_trim_uses_retained_pcm_start_instead_of_logical_segment_origin() {
    let snapshot = CommitSnapshot {
        provisional: "idle tail".into(),
        pcm: vec![0; 320],
        pcm_truncated: false,
        start_sample: 0,
        end_sample: 160_000,
        forced_advances: 0,
    };
    let take = TrainingTake::freeze(context(1), &snapshot, false);
    assert_eq!(take.logical_start, 0);
    assert_eq!(take.retained_start, 159_680);
    assert_eq!(take.end_sample, 160_000);
}

#[test]
fn preview_and_pre_ready_activation_create_no_profile() {
    let tmp = tempfile::tempdir().unwrap();
    let absent = tmp.path().join("no-personal-data");
    let mut app = app();
    app.train_cfg.personal_dir = Some(absent.clone());
    app.set_view(crate::tui::tiers::ViewMode::Train);
    assert!(app.train.is_none());
    assert!(!app.train_requested);
    assert!(!absent.exists());
    app.ensure_train_session(1);
    assert!(app.train_requested);
    assert!(app.train.is_none());
    assert!(!absent.exists());
    let mut missing_identity = device();
    missing_identity.device_id = None;
    app.train_device = Some(missing_identity);
    app.ensure_train_session(2);
    assert!(app.train.is_none());
    assert!(!absent.exists());
}

#[test]
fn every_train_exit_cancels_pending_without_durable_capture() {
    use crate::tui::tiers::ViewMode;
    for view in ViewMode::ALL
        .into_iter()
        .filter(|view| *view != ViewMode::Train)
    {
        let tmp = tempfile::tempdir().unwrap();
        let mut app = app();
        let root = tmp.path().canonicalize().unwrap();
        app.train_cfg.personal_dir = Some(root.clone());
        app.train_device = Some(device());
        app.ensure_train_session(0);
        assert!(
            app.train.is_some(),
            "{}",
            app.active_toast().unwrap_or("no notice")
        );
        app.set_view(ViewMode::Train);
        let train = app.train.as_mut().unwrap();
        assert_eq!(train.phase(), TrainingPhase::Arming);
        train.mark_presented();
        assert_eq!(train.phase(), TrainingPhase::Arming);
        train.mark_source_ready(1);
        assert_eq!(train.phase(), TrainingPhase::Read);
        let context = train.capture_context(1).unwrap();
        let text = context.prompts[0].spoken_text.clone();
        let pcm: Vec<_> = (0..40_000)
            .map(|i| ((i as f64 * 0.1).sin() * 5_000.0) as i16)
            .collect();
        train
            .on_context_segment_complete(&context, 1, 40_001, 0, false, false, &text, pcm, 10)
            .unwrap();
        assert_eq!(train.pending_saves().len(), 1);
        let ledger = root
            .join("profiles")
            .join(&train.profile().profile_id)
            .join("ledger.jsonl");
        app.set_view(view);
        assert!(app.train.is_none());
        assert!(!app.train_requested);
        let materialized = ultra_personal::ProfileLedger::open(ledger.parent().unwrap())
            .unwrap()
            .materialize()
            .unwrap();
        assert!(materialized.captures.is_empty());
    }
}

#[test]
fn graceful_drain_keeps_captured_association_but_never_arms_another_presentation() {
    let mut bridge = TrainingBridge::default();
    bridge.request(Some(context(1)));
    bridge.fence(1_000);
    let ready = bridge.ready(40_000, false).unwrap();
    bridge.activate(ready.clone());
    bridge.begin_drain();
    assert_eq!(bridge.active(), Some(ready));
    bridge.fence(100_000);
    assert!(bridge.ready(200_000, false).is_none());
    bridge.request(None); // Interrupt/fatal cancellation clears even captured eligibility.
                          // Explicit request(None) after drain must clear an old active association.
    assert!(bridge.active().is_none());
}
