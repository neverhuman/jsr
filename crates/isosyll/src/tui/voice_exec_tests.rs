use super::*;
use crate::tui::scheduler::PowerMode;
use crate::tui::voice::VoiceScene;

fn test_app() -> App {
    let mut app = App::new(
        "Mic".into(),
        "48kHz".into(),
        "v4.2.0".into(),
        "test".into(),
        PowerMode::Auto,
        false,
    );
    app.arch.n_blocks = 16;
    app.arch.heads = 6;
    app
}

#[test]
fn preset_scenes_undo_and_tour_choreography_drive_app_cleanly() {
    let mut app = test_app();
    let mut schedule = Scheduler::new(PowerMode::Auto, 0);
    let snap = VoiceUndoState::capture(&app);
    app.push_voice_undo(snap);

    apply_scene(&mut app, VoiceScene::Matrix);
    assert_eq!(app.view, ViewMode::XRay);
    assert_eq!(app.theme, ThemeKind::Phosphor);
    assert_eq!(app.governor.requested, VisualTier::V5Cinema);

    // Undo restores exact prior multi-attribute state!
    app.pop_voice_undo()
        .expect("undo snapshot")
        .restore(&mut app, &mut schedule);
    assert_eq!(app.view, ViewMode::Cockpit);
    assert_eq!(app.theme, ThemeKind::Obsidian);
    assert_eq!(app.governor.requested, VisualTier::V2Studio);

    apply_scene(&mut app, VoiceScene::Overdrive);
    assert_eq!(app.waterfall_mode, WaterfallMode::Sweep);
    apply_scene(&mut app, VoiceScene::Daylight);
    assert_eq!(app.theme, ThemeKind::Paper);

    // Start tour and advance through all 5 beats + restore.
    app.voice_choreo = Choreography::ShowcaseTour {
        started_ms: 0,
        step: 0,
        saved_theme: ThemeKind::Obsidian,
        saved_colormap: ColormapKind::Inferno,
        saved_tier: VisualTier::V2Studio,
    };
    apply_tour_step(&mut app, 0);
    assert_eq!(app.view, ViewMode::Cockpit);
    assert!(tick_choreography(&mut app, TOUR_BEAT_MS));
    assert_eq!(app.view, ViewMode::XRay);
    assert!(tick_choreography(&mut app, TOUR_BEAT_MS * 2));
    assert_eq!(app.view, ViewMode::Lens);
    assert!(tick_choreography(&mut app, TOUR_BEAT_MS * 3));
    assert_eq!(app.attn_zoom_head, Some(0));
    assert!(tick_choreography(&mut app, TOUR_BEAT_MS * 4));
    assert_eq!(app.view, ViewMode::Beam);
    assert!(tick_choreography(&mut app, TOUR_BEAT_MS * 5));
    assert!(!app.voice_choreo.is_active());
    assert_eq!(app.view, ViewMode::Cockpit);
}
