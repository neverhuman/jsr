//! Coordinate passive snippet playback with the existing physical source park barrier.
use super::app::App;
use super::session::{Control, TapControl};
use super::tiers::ViewMode;
use crossbeam_channel::Sender;
use std::sync::atomic::Ordering;

pub(super) fn tick(
    app: &mut App,
    tap: &TapControl,
    controls: &Sender<Control>,
    inputs_empty: bool,
    quitting: bool,
) -> Result<bool, String> {
    if !app.live_learn.is_holding_input() {
        return Ok(false);
    }
    tap.train_active.store(false, Ordering::Release);
    tap.live_learn_active.store(false, Ordering::Release);
    tap.voice_armed.store(false, Ordering::Release);
    tap.training
        .lock()
        .map_err(|_| "training bridge poisoned")?
        .begin_drain();
    if let Some(train) = app.train.as_mut() {
        train.begin_drain();
    }
    app.voice.fence_input_epoch();
    app.voice.held_in_train = true;
    let ready = inputs_empty
        && (app.train_error.is_some()
            || app
                .train
                .as_ref()
                .is_none_or(|train| train.pending_saves().is_empty()));
    let notice =
        app.live_learn
            .playback
            .tick(&mut app.live_learn.player, controls, ready, quitting)?;
    if let Some(notice) = notice {
        app.set_toast(notice);
    }
    Ok(true)
}

pub(super) fn resumed(app: &mut App, token: u64) -> bool {
    if !app.live_learn.playback.resumed(token) {
        return false;
    }
    if app.train_error.is_none() {
        if let Some(train) = app.train.as_mut() {
            train.resume_recording();
        }
    }
    app.train_requested = false;
    app.set_view(ViewMode::Cockpit);
    app.voice.fence_input_epoch();
    app.voice.held_in_train = false;
    true
}

pub(super) fn held_key(
    key: crossterm::event::KeyEvent,
    app: &mut App,
) -> Option<super::input::KeyOutcome> {
    use super::input::KeyOutcome;
    use crossterm::event::KeyCode;
    if app.live_learn.is_holding_input() {
        match key.code {
            KeyCode::Char('p') if !app.live_learn.editing && !app.live_learn.hf_token_prompt => {
                app.live_learn.playback.resume();
                app.set_toast(
                    "Stopping output; dictation resumes after drain and fresh input acknowledgment",
                );
                return Some(KeyOutcome::Continue);
            }
            KeyCode::Char('q') if !app.live_learn.editing && !app.live_learn.hf_token_prompt => {
                app.live_learn.playback.stop();
                return Some(KeyOutcome::Stop);
            }
            KeyCode::Char('t')
                if !app.live_learn.drawer_open && !app.live_learn.models_overlay_open =>
            {
                app.set_toast("Snippet input parked · p resumes dictation before Record");
                return Some(KeyOutcome::Continue);
            }
            KeyCode::F(1..=9) => {
                app.set_toast("Snippet input parked · p resumes dictation before changing views");
                return Some(KeyOutcome::Continue);
            }
            _ => {}
        }
    }
    None
}

pub(super) fn tick_reviews(
    app: &mut App,
    review: &mut super::review_runtime::ReviewCoordinator,
    workers: &super::workers::Workers,
    quitting: bool,
    now: u64,
) -> Result<bool, String> {
    if app.live_learn.is_holding_input() && app.train_scores.is_holding_input() {
        return Err("Input has two unfinished review transitions; capture stopped".into());
    }
    let inputs_empty = workers.pending_inputs.load(Ordering::Acquire) == 0;
    let review_dirty = review.tick(
        app,
        &workers.tap_ctrl,
        &workers.control_tx,
        inputs_empty,
        quitting,
        now,
    )?;
    let passive_dirty = tick(
        app,
        &workers.tap_ctrl,
        &workers.control_tx,
        inputs_empty,
        quitting,
    )?;
    Ok(review_dirty || passive_dirty)
}

/// Explicit file learning gets its own file-content identity, never a microphone UID.
pub(super) fn source_identity(
    args: &crate::args::TuiArgs,
    format: &crate::audio::AudioFormat,
) -> Result<ultra_personal::DeviceIdentity, String> {
    let mut device = format.device_identity();
    if !format.is_microphone && args.learn {
        let path = args
            .file
            .as_ref()
            .ok_or("Explicit file learning requires a source file")?;
        let digest = crate::model::sha256_file(path).map_err(|e| e.to_string())?;
        device.device_id = Some(format!("file:{digest}"));
    }
    Ok(device)
}

#[cfg(test)]
#[path = "live_learn_startup_tests.rs"]
mod tests;
