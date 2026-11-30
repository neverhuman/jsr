//! Unit tests for the real-time Voice Pilot command router.
use super::*;

#[test]
fn single_breath_chained_commands_fire_once_each_on_live_partials() {
    let mut r = VoiceRouter::new(VoiceMode::Pilot);
    let e1 = r.on_partial(1, "cinema", 1_000);
    assert_eq!(e1.len(), 1);
    assert_eq!(e1[0].action, VoiceAction::SetTier(VisualTier::V5Cinema));

    // Repeated partial with same text must not re-fire.
    assert!(r.on_partial(1, "cinema", 1_120).is_empty());

    // User chains more commands without pausing!
    let e2 = r.on_partial(1, "cinema ember x ray slow mo", 1_400);
    let actions: Vec<VoiceAction> = e2.into_iter().map(|e| e.action).collect();
    assert_eq!(
        actions,
        vec![
            VoiceAction::SetTheme(ThemeKind::Ember),
            VoiceAction::SetView(ViewMode::XRay),
            VoiceAction::TriggerSlowMo,
        ]
    );
}

#[test]
fn spoken_layer_head_and_prefix_hold_work_cleanly() {
    let mut r = VoiceRouter::new(VoiceMode::Pilot);
    assert_eq!(r.on_partial(2, "attention layer", 2_000).len(), 1);
    assert!(r.has_pending_prefix());

    let e = r.on_partial(2, "attention layer twelve head three", 2_180);
    let actions: Vec<VoiceAction> = e.into_iter().map(|ev| ev.action).collect();
    assert_eq!(
        actions,
        vec![VoiceAction::SetAttnLayer(11), VoiceAction::ZoomAttnHead(2)]
    );

    // "next" at tail waits 220 ms then fires NextView via on_tick.
    assert!(r.on_partial(3, "next", 3_000).is_empty());
    assert!(r.on_tick(3_150).is_none());
    let settled = r.on_tick(3_250).expect("prefix should settle");
    assert_eq!(settled.action, VoiceAction::NextView);
}

#[test]
fn wake_mode_ignores_plain_dictation_and_fires_wake_prefixed_commands() {
    let mut r = VoiceRouter::new(VoiceMode::Wake);
    // Plain prose containing command words must NOT trigger in Wake mode.
    assert!(r
        .on_partial(1, "the ocean cinema volcano matrix at night", 1_000)
        .is_empty());
    assert!(r
        .on_endpoint(1, "the ocean cinema volcano matrix at night", 1_500)
        .is_empty());

    // Wake prefix triggers commands and can re-enter Pilot mode hands-free!
    let e = r.on_partial(2, "isosyll x ray", 2_000);
    assert_eq!(e.len(), 1);
    assert_eq!(e[0].action, VoiceAction::SetView(ViewMode::XRay));

    let e2 = r.on_partial(3, "isosyll pilot", 3_000);
    assert_eq!(e2.len(), 1);
    assert_eq!(e2[0].action, VoiceAction::SetVoiceMode(VoiceMode::Pilot));
}

#[test]
fn train_mode_auto_enforces_wake_prefix_and_supports_handsfree_train_commands() {
    let mut r = VoiceRouter::new(VoiceMode::Pilot);
    r.held_in_train = true;
    // Reading prompts aloud with command words must never misfire.
    assert!(r
        .on_partial(1, "cinema xray ocean snapshot night", 1_000)
        .is_empty());
    assert!(r
        .on_endpoint(1, "cinema xray ocean snapshot night", 1_500)
        .is_empty());

    // Explicit wake commands still work hands-free inside Train!
    let e = r.on_partial(2, "isosyll skip", 2_000);
    assert_eq!(e.len(), 1);
    assert_eq!(e[0].action, VoiceAction::TrainSkip);

    let e2 = r.on_partial(3, "iso sill cockpit", 3_000);
    assert_eq!(e2.len(), 1);
    assert_eq!(e2[0].action, VoiceAction::SetView(ViewMode::Cockpit));
}

#[test]
fn bounded_one_edit_fuzzy_matching_handles_asr_spelling_drift_safely() {
    let mut r = VoiceRouter::new(VoiceMode::Pilot);
    let e = r.on_partial(1, "phospher veridis spotliht bookmrk", 1_000);
    let actions: Vec<VoiceAction> = e.into_iter().map(|ev| ev.action).collect();
    assert_eq!(
        actions,
        vec![
            VoiceAction::SetTheme(ThemeKind::Phosphor),
            VoiceAction::SetColormap(ColormapKind::Viridis),
            VoiceAction::ToggleSpotlight,
            VoiceAction::AddBookmark,
        ]
    );
    // Short arbitrary prose words never fuzzy-match.
    assert!(r.on_endpoint(2, "hello world cats dogs", 2_000).is_empty());
}

#[test]
fn voice_mode_parsing_and_cycling() {
    assert_eq!("off".parse::<VoiceMode>().unwrap(), VoiceMode::Off);
    assert_eq!("pilot".parse::<VoiceMode>().unwrap(), VoiceMode::Pilot);
    assert_eq!("wake".parse::<VoiceMode>().unwrap(), VoiceMode::Wake);
    assert!("bogus".parse::<VoiceMode>().is_err());

    let m = VoiceMode::Off;
    assert_eq!(m.cycle(), VoiceMode::Pilot);
    assert_eq!(m.cycle().cycle(), VoiceMode::Wake);
    assert_eq!(m.cycle().cycle().cycle(), VoiceMode::Off);
}

#[test]
fn off_mode_never_intercepts_commands_wake_words_or_custom_macros() {
    let mut r = VoiceRouter::default();
    assert_eq!(r.mode, VoiceMode::Off);
    assert!(!r.is_enabled());
    r.macros = super::VoiceMacroBank::parse_toml(crate::tui::voice_macros::STARTER_TEMPLATE)
        .expect("starter");
    for phrase in [
        "overdrive xray spotlight tour",
        "isosyll pilot",
        "pilot overdrive",
        "iso sill skip",
        "heatmap confidence",
        "pitch warp keynote",
    ] {
        assert!(
            r.on_partial(1, phrase, 1_000).is_empty(),
            "Off fired on {phrase}"
        );
        assert!(
            r.on_endpoint(1, phrase, 1_500).is_empty(),
            "Off endpoint fired on {phrase}"
        );
        assert!(r.on_tick(2_000).is_none());
    }
}

#[test]
fn train_wake_mode_supports_rate_hangover_and_mic_info() {
    let mut r = VoiceRouter::new(VoiceMode::Pilot);
    r.held_in_train = true;
    // Plain rapid-read prompt speech never fires even if it contains rate/hangover words.
    assert!(r
        .on_partial(1, "rate turbo hangover faster mic info", 1_000)
        .is_empty());

    let e1 = r.on_partial(2, "isosyll rate turbo", 2_000);
    assert_eq!(e1.len(), 1);
    assert_eq!(
        e1[0].action,
        VoiceAction::TrainSetRate(ultra_personal::RateBucket::Turbo)
    );

    let e2 = r.on_partial(3, "isosyll hangover faster", 3_000);
    assert_eq!(e2.len(), 1);
    assert_eq!(e2[0].action, VoiceAction::TrainAdjustHangover(-50));

    let e3 = r.on_partial(4, "isosyll mic info", 4_000);
    assert_eq!(e3.len(), 1);
    assert_eq!(e3[0].action, VoiceAction::TrainToggleMicInfo);
}

#[test]
fn custom_voice_macros_aliases_paths_and_tours_fire_only_when_armed() {
    let mut r = VoiceRouter::new(VoiceMode::Pilot);
    r.macros = super::VoiceMacroBank::parse_toml(crate::tui::voice_macros::STARTER_TEMPLATE)
        .expect("starter");
    let evs = r.on_partial(1, "warp pitch keynote heatmap", 1_000);
    let actions: Vec<VoiceAction> = evs.into_iter().map(|e| e.action).collect();
    assert_eq!(
        actions,
        vec![
            VoiceAction::ApplyScene(VoiceScene::Overdrive),
            VoiceAction::RunPathMacro(0),
            VoiceAction::StartCustomTour(0),
            VoiceAction::CycleHeatMap,
        ]
    );
}
