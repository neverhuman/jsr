use super::*;
use crate::audio::playback::OutputDevice;
use crate::tui::scheduler::PowerMode;
use ratatui::{backend::TestBackend, Terminal};
use ultra_personal::RateBucket;

fn row() -> RecordingReviewRow {
    RecordingReviewRow {
        utt_id: "u_owned_fixture".into(),
        prompt_id: "p_owned_fixture".into(),
        audio_relpath: "audio/pcm16k/u_owned_fixture.wav".into(),
        audio_sha256: "0".repeat(64),
        display_text: "The synthetic prompt stays private.".into(),
        spoken_text: "The synthetic prompt stays private.".into(),
        isosyll_hyp: "The synthetic prompt stays private.".into(),
        rate_bucket: RateBucket::Normal,
        wpm: 150.0,
        total_sec: 2.0,
        committed_at_ms: 1,
        is_scored: false,
        verdict: SanityVerdict::Unscored,
        max_wer_vs_prompt: None,
        worst_min_prob: None,
        mean_prob: None,
        inter_teacher_wer: None,
        checks: Vec::new(),
    }
}

#[test]
fn compact_and_large_reviews_show_actual_park_output_error_and_explicit_controls() {
    for (width, height) in [(80, 24), (120, 32), (160, 48)] {
        for no_color in [false, true] {
            let mut app = App::new(
                "fixture".into(),
                "16000 Hz mono".into(),
                "fixture".into(),
                "fixture".into(),
                PowerMode::Auto,
                no_color,
            );
            app.train_scores.open = true;
            app.train_scores.phase = "Finishing 2 recording(s) · Undo 3.2s · u undo".into();
            app.train_scores.error = Some("Output disconnected; input remains parked".into());
            app.train_scores.player.device = Some(OutputDevice {
                id: "fake-device".into(),
                label: "Fixture output".into(),
            });
            app.train_scores.rows = vec![row()];
            let p = Palette::for_app(&app);
            let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
            terminal
                .draw(|frame| draw_train_scores_view(frame, frame.area(), &app, p))
                .unwrap();
            let buffer = terminal.backend().buffer();
            let text: String = buffer.content().iter().map(|cell| cell.symbol()).collect();
            for required in [
                "Undo 3.2s",
                "Fixture output",
                "fake-device",
                "Output disconnected",
                "click to select",
                "Space",
                "Re-read",
                "Withdraw",
                "c Record",
                "p Dictation",
                "o Output",
            ] {
                assert!(
                    text.contains(required),
                    "{width}x{height}: missing {required}: {text}"
                );
            }
            assert!(!text.contains("click any row to preview"));
            assert!(
                !text.contains("MIC PAUSED"),
                "parking must report its actual phase"
            );
            let hitboxes = app.train_scores.hitboxes.borrow();
            assert_eq!(hitboxes.rows.len(), 1);
            for rect in [
                hitboxes.btn_preview,
                hitboxes.btn_rerecord,
                hitboxes.btn_withdraw,
                hitboxes.btn_filter,
                hitboxes.btn_close,
            ] {
                assert!(
                    rect.x + rect.width <= width,
                    "action hitbox exceeds rendered area"
                );
            }
        }
    }
}

#[test]
fn teacher_agreement_is_labelled_as_intended_prompt_not_verbatim_truth() {
    let mut app = App::new(
        "fixture".into(),
        "fixture".into(),
        "fixture".into(),
        "fixture".into(),
        PowerMode::Auto,
        true,
    );
    app.train_scores.open = true;
    let p = Palette::for_app(&app);
    let mut terminal = Terminal::new(TestBackend::new(120, 32)).unwrap();
    terminal
        .draw(|frame| draw_train_scores_view(frame, frame.area(), &app, p))
        .unwrap();
    let text: String = terminal
        .backend()
        .buffer()
        .content()
        .iter()
        .map(|cell| cell.symbol())
        .collect();
    assert!(text.contains("intended-prompt agreement"));
    assert!(text.contains("not verified verbatim"));
    assert!(text.contains("TOKEN PROBABILITY"));
}
