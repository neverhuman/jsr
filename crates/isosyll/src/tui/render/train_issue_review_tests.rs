use super::*;

#[test]
fn train_scores_view_ranks_issues_first_shows_unscored_and_rerecords_to_top() {
    use crate::audio::playback::{ClipPlayer, Command, PlaybackEvent};
    use crate::tui::train_scores::{ReviewRequest, TrainScoresState};
    use crossterm::event::{
        KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
    };
    use ultra_personal::{TeacherCheckCache, TeacherCheckRecord};

    let (_tmp, mut app) = fixture(false);
    let base_text = plain(&snapshot(&app, 140, 32));
    assert!(base_text.contains("[s] Review"), "missing [s] Review hint");

    // Capture 2 clips and commit them to the profile ledger.
    for i in 0..2u64 {
        accept_top(&mut app, 10_000 + i * 10_000);
        assert_eq!(
            app.train
                .as_mut()
                .unwrap()
                .flush_pending(16_000 + i * 10_000)
                .unwrap(),
            1
        );
    }

    // Score only clip #2 with a severe misread; leave clip #1 unscored (in queue).
    let (dir, active) = {
        let train = app.train.as_ref().unwrap();
        (
            train.profile_dir().to_path_buf(),
            train.active_captures().unwrap(),
        )
    };
    assert!(active.len() >= 2);
    let bad = active.last().unwrap().clone();
    let mut cache = TeacherCheckCache::open(&dir).unwrap();
    cache
        .append(TeacherCheckRecord::from_inference(
            bad.utt_id.clone(),
            bad.audio_sha256.clone(),
            "thewhisper-large-v3-turbo",
            "rev1",
            "exact",
            bad.spoken_text.clone(),
            "completely wrong words spoken here",
            false,
            0.91,
            0.80,
            -0.09,
            Some(0.02),
            1.0,
            Vec::new(),
            45,
            9_000,
        ))
        .unwrap();

    // Open `[s]` Review and verify worst issue ranks #0, unscored ranks #1.
    let (player, commands, events) = ClipPlayer::fake();
    app.train_scores = TrainScoresState::with_player(player);
    let train = app.train.as_mut().unwrap();
    train.begin_drain();
    assert!(train.pending_saves().is_empty());
    let _ = app.train_scores.open_view(train, 30_000);
    let Some(ReviewRequest::Park { token }) = app.train_scores.take_request() else {
        panic!()
    };
    assert!(app
        .train_scores
        .accept_parked(token, app.train.take().unwrap())
        .is_ok());
    wait_review(&mut app, |app| app.train_scores.rows.len() == active.len());
    assert!(app.train_scores.open);
    assert_eq!(app.train_scores.rows[0].utt_id, bad.utt_id);
    assert!(app.train_scores.rows[0].verdict.needs_spot_check());
    assert!(!app.train_scores.rows[1].is_scored);

    let buf = snapshot(&app, 140, 32);
    let rendered = plain(&buf);
    assert!(rendered.contains("RECORDINGS & TEACHER SCORES"));
    assert!(rendered.contains("MISREAD/CORR"));
    assert!(rendered.contains("UNSCORED (Q)"));

    // Mouse-click row #1 hitbox selects row #1 cleanly.
    let row1_rect = app
        .train_scores
        .hitboxes
        .borrow()
        .rows
        .iter()
        .find(|(idx, _)| *idx == 1)
        .unwrap()
        .1;
    let click = MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: row1_rect.x + 2,
        row: row1_rect.y,
        modifiers: KeyModifiers::NONE,
    };
    let _ = crate::tui::train_scores::dispatch_mouse(&mut app, click);
    assert_eq!(app.train_scores.selected, 1);

    // Re-read restores the exact prompt while input remains parked until an explicit c action.
    app.train_scores.selected = 0;
    let bad_prompt = bad.display_text.clone();
    crate::tui::train_scores::dispatch_key(
        &mut app,
        KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE),
    );
    wait_review(&mut app, |app| {
        app.train_scores.rows.len() == active.len() - 1
    });
    assert!(app.train_scores.open);
    assert!(app.train.is_none());
    assert!(app.train_scores.is_holding_input());
    assert!(
        dir.join(&bad.audio_relpath).is_file(),
        "re-read retains original audio"
    );
    app.train_scores.request_resume(true);
    let generation = commands
        .try_iter()
        .filter_map(|command| match command {
            Command::Stop { generation, .. } => Some(generation),
            _ => None,
        })
        .max()
        .unwrap();
    events
        .send(PlaybackEvent::Drained { token, generation })
        .unwrap();
    wait_review(&mut app, |app| {
        app.train_scores.phase.contains("fresh input")
    });
    assert_eq!(
        app.train_scores.take_request(),
        Some(ReviewRequest::ResumeReady {
            token,
            record: true
        })
    );
    app.train = app.train_scores.take_returned_session();
    assert_eq!(
        app.train
            .as_ref()
            .unwrap()
            .top_prompt()
            .unwrap()
            .display_text,
        bad_prompt
    );
}

fn wait_review(app: &mut App, condition: impl Fn(&App) -> bool) {
    // Generous: shared CI runners can be ~100x slower than a workstation; success returns at once.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        app.train_scores.tick(None, 30_000);
        if condition(app) {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "review did not acknowledge: {:?}",
            app.train_scores.error
        );
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}
