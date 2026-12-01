//! Real filesystem-failure containment; only owned fixtures are mutated.
use super::*;
use crate::tui::app::{SourceState, UiEvent};
use crate::tui::scheduler::PowerMode;
use crate::tui::tiers::ViewMode;
use ultra_personal::DeviceIdentity;

fn session() -> (tempfile::TempDir, App, std::path::PathBuf) {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().canonicalize().unwrap();
    let mut app = App::new(
        "fixture".into(),
        "16000 Hz mono".into(),
        "fixture".into(),
        "fixture".into(),
        PowerMode::Auto,
        true,
    );
    app.train_cfg.personal_dir = Some(root.clone());
    app.train_device = Some(DeviceIdentity {
        os: "macos".into(),
        backend: "fixture".into(),
        device_id: Some("failure-fixture".into()),
        device_name: "fixture".into(),
        sample_rate_hz: 16_000,
        channels: 1,
        sample_format: "i16".into(),
        channel_policy: "mono".into(),
    });
    app.ensure_train_session(0);
    app.set_view(ViewMode::Train);
    let profile_dir = root
        .join("profiles")
        .join(&app.train.as_ref().unwrap().profile().profile_id);
    (directory, app, profile_dir)
}

fn take(app: &mut App) -> (TrainingTake, String, Vec<i16>) {
    let train = app.train.as_mut().unwrap();
    train.mark_presented();
    train.mark_source_ready(1);
    let context = train.capture_context(1).unwrap();
    let text = context.prompts[0].spoken_text.clone();
    let pcm: Vec<i16> = (0..40_000)
        .map(|i| ((i as f64 * 0.1).sin() * 5_000.0) as i16)
        .collect();
    (
        TrainingTake {
            context,
            logical_start: 0,
            retained_start: 1,
            end_sample: 40_001,
            truncated: false,
            discontinuous: false,
        },
        text,
        pcm,
    )
}

fn assert_dictation_continues(app: &mut App) {
    assert_eq!(app.state, SourceState::Listening);
    assert!(app.apply(UiEvent::Final {
        id: 0,
        text: "ordinary dictation survives".into(),
        wall_ms: 1.0
    }));
    assert!(app
        .latest_transcript_text()
        .contains("ordinary dictation survives"));
    assert!(!app.training_enabled());
    assert!(app.train_error.is_some());
    let mut terminal = ratatui::Terminal::new(ratatui::backend::TestBackend::new(120, 32)).unwrap();
    let mut renderer = crate::tui::render::Renderer::default();
    terminal.draw(|frame| renderer.draw(frame, app)).unwrap();
    let text: String = terminal
        .backend()
        .buffer()
        .content()
        .iter()
        .map(|cell| cell.symbol())
        .collect();
    assert!(text.contains("TRAINING PAUSED"));
    assert!(text.contains("ordinary dictation continues"));
    assert!(!renderer.train_prompt_drawn);
}

#[test]
fn corrupt_training_ledger_pauses_initialization_without_mutating_it_or_dictation() {
    let (_directory, mut app, profile_dir) = session();
    app.train.as_mut().unwrap().skip_top(1).unwrap();
    app.cancel_training();
    let ledger = profile_dir.join("ledger.jsonl");
    let mut row: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&ledger).unwrap()).unwrap();
    row["entry_sha256"] = serde_json::Value::String("0".repeat(64));
    let mut corrupt = serde_json::to_vec(&row).unwrap();
    corrupt.push(b'\n');
    std::fs::write(&ledger, &corrupt).unwrap();
    app.ensure_train_session(2);
    assert!(app.train.is_none());
    assert!(app.train_error.as_ref().unwrap().contains("hash"));
    assert_eq!(std::fs::read(&ledger).unwrap(), corrupt);
    assert_dictation_continues(&mut app);
    assert!(app.finish_training(10).unwrap_err().contains("unverified"));
    app.ensure_train_session(3); // No implicit reconciliation/retry after failure.
    assert_eq!(std::fs::read(&ledger).unwrap(), corrupt);
}

#[test]
fn failed_expired_save_retains_pending_pcm_and_q_reports_failure() {
    let (_directory, mut app, profile_dir) = session();
    let (take, text, pcm) = take(&mut app);
    app.receive_training_take(take, text, pcm.clone(), 10);
    assert_eq!(app.training_pending_count(), 1);
    let audio = profile_dir.join("audio/pcm16k");
    std::fs::remove_dir(&audio).unwrap();
    std::fs::write(&audio, b"owned write-failure fixture").unwrap();
    assert!(app.tick_training_commits(100_000));
    assert_eq!(
        app.train
            .as_ref()
            .unwrap()
            .pending_saves()
            .iter()
            .next()
            .unwrap()
            .pcm_16k,
        pcm
    );
    assert_dictation_continues(&mut app);
    assert!(!app.tick_training_commits(200_000));
    app.set_view(ViewMode::Cockpit);
    assert_eq!(app.training_pending_count(), 1);
    assert!(app.finish_training(200_000).is_err());
    assert_eq!(
        std::fs::read(&audio).unwrap(),
        b"owned write-failure fixture"
    );
}

#[test]
fn undo_keep_and_skip_write_errors_are_contained_instead_of_exiting_the_app() {
    for action in [
        TrainingAction::Undo,
        TrainingAction::Keep,
        TrainingAction::Skip,
    ] {
        let (_directory, mut app, profile_dir) = session();
        let (take, text, pcm) = take(&mut app);
        app.receive_training_take(take, text, pcm, 10);
        if matches!(action, TrainingAction::Undo | TrainingAction::Keep) {
            let audio = profile_dir.join("audio/pcm16k");
            std::fs::remove_dir(&audio).unwrap();
            std::fs::write(audio, b"owned write-failure fixture").unwrap();
        } else {
            // A directory cannot be opened as the append-only ledger file.
            std::fs::create_dir(profile_dir.join("ledger.jsonl")).unwrap();
        }
        app.now_ms = 100_000;
        app.training_action(action);
        assert_eq!(app.training_pending_count(), 1);
        assert_dictation_continues(&mut app);
        assert!(app.finish_training(100_000).is_err());
    }
}

#[test]
fn graceful_q_reports_a_new_final_flush_failure_and_retains_pending_take() {
    let (_directory, mut app, profile_dir) = session();
    let (take, text, pcm) = take(&mut app);
    app.receive_training_take(take, text, pcm, 10);
    let audio = profile_dir.join("audio/pcm16k");
    std::fs::remove_dir(&audio).unwrap();
    std::fs::write(&audio, b"owned final-save failure").unwrap();
    assert!(app
        .finish_training(11)
        .unwrap_err()
        .contains("final save failed"));
    assert_eq!(app.training_pending_count(), 1);
    assert_dictation_continues(&mut app);
    assert_eq!(std::fs::read(audio).unwrap(), b"owned final-save failure");
}

#[test]
fn failed_profile_save_preserves_frozen_take_and_audio_for_explicit_recovery() {
    let (_directory, mut app, profile_dir) = session();
    let (take, text, pcm) = take(&mut app);
    let context = take.context.clone();
    let profile_path = profile_dir.join("profile.json");
    std::fs::rename(&profile_path, profile_dir.join("profile.retained.json")).unwrap();
    std::fs::create_dir(&profile_path).unwrap();
    app.receive_training_take(take, text.clone(), pcm.clone(), 10);
    let retained = app.train_recovery.as_ref().unwrap();
    assert_eq!(retained.take.context, context);
    assert_eq!(retained.text, text);
    assert_eq!(retained.pcm_16k, pcm);
    assert_dictation_continues(&mut app);
    assert!(app.finish_training(100).is_err());
    assert!(profile_dir.join("profile.retained.json").is_file());
}
