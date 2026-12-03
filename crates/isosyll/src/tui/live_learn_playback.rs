//! Passive snippets use the same physical source barrier and native output acknowledgments.
use super::{LiveLearnOutcome, LiveLearnState};
use crate::audio::playback::{ClipPlayer, PlaybackEvent};
use crate::tui::session::Control;
use crossbeam_channel::{bounded, Receiver, Sender, TrySendError};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use ultra_personal::LiveInboxStore;

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1 << 63);
type Load = (u64, PathBuf, String);
type Loaded = (u64, String, Result<Vec<i16>, String>);

struct Loader {
    requests: Sender<Load>,
    results: Receiver<Loaded>,
}
impl Loader {
    fn new() -> Self {
        let (requests, jobs) = bounded::<Load>(1);
        let (ack, results) = bounded(1);
        std::thread::spawn(move || {
            for (token, dir, id) in jobs {
                let pcm = LiveInboxStore::open(&dir)
                    .map_err(|e| e.to_string())
                    .and_then(|inbox| inbox.verified_clip_pcm(&id));
                if ack.send((token, id, pcm)).is_err() {
                    break;
                }
            }
        });
        Self { requests, results }
    }
}

#[derive(Default)]
pub(in crate::tui) struct Playback {
    token: Option<u64>,
    park_sent: bool,
    parked: bool,
    armed: bool,
    output_ready: bool,
    request: Option<(PathBuf, String)>,
    loading: bool,
    pcm: Option<Vec<i16>>,
    play_generation: Option<u64>,
    stop_generation: Option<u64>,
    stop_needed: bool,
    drained: bool,
    resume_requested: bool,
    resume_sent: bool,
    loader: Option<Loader>,
}

impl Playback {
    pub(in crate::tui) fn holding(&self) -> bool {
        self.token.is_some()
    }
    pub(in crate::tui) fn shutdown_pending(&self) -> bool {
        self.holding() && self.armed && !self.drained
    }
    pub(in crate::tui) fn request(&mut self, dir: PathBuf, id: String) {
        if self.token.is_none() {
            *self = Self {
                token: Some(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)),
                ..Self::default()
            };
        }
        self.request = Some((dir, id));
        self.loading = false;
        self.pcm = None;
        self.resume_requested = false;
        if self.play_generation.is_some() && !self.drained {
            self.stop_needed = true;
        }
    }
    pub(in crate::tui) fn stop(&mut self) {
        self.request = None;
        self.pcm = None;
        if self.holding() && !self.drained && self.stop_generation.is_none() {
            self.stop_needed = true;
        }
    }
    pub(in crate::tui) fn resume(&mut self) {
        self.stop();
        self.resume_requested = true;
    }
    pub(in crate::tui) fn parked(&mut self, token: u64) -> bool {
        if self.token == Some(token) && self.park_sent {
            self.parked = true;
            true
        } else {
            false
        }
    }
    pub(in crate::tui) fn resumed(&mut self, token: u64) -> bool {
        if self.token == Some(token) && self.resume_sent {
            *self = Self::default();
            true
        } else {
            false
        }
    }
    pub(in crate::tui) fn resume_failed(&mut self, token: u64) -> bool {
        if self.token == Some(token) {
            self.resume_sent = false;
            self.resume_requested = false;
            true
        } else {
            false
        }
    }
    fn controls(
        &mut self,
        controls: &Sender<Control>,
        token: u64,
        ready: bool,
        quitting: bool,
    ) -> Result<(), String> {
        if !self.park_sent {
            match controls.try_send(Control::Park(token)) {
                Ok(()) => self.park_sent = true,
                Err(TrySendError::Full(_)) => {}
                Err(TrySendError::Disconnected(_)) => {
                    return Err("Input worker unavailable; snippet playback disabled".into())
                }
            }
        }
        if self.parked
            && ready
            && self.drained
            && self.resume_requested
            && !self.resume_sent
            && !quitting
        {
            match controls.try_send(Control::Resume(token)) {
                Ok(()) => self.resume_sent = true,
                Err(TrySendError::Full(_)) => {}
                Err(TrySendError::Disconnected(_)) => {
                    return Err("Input remains parked; resume worker unavailable".into())
                }
            }
        }
        Ok(())
    }
    pub(in crate::tui) fn tick(
        &mut self,
        player: &mut ClipPlayer,
        controls: &Sender<Control>,
        ready: bool,
        quitting: bool,
    ) -> Result<Option<String>, String> {
        let Some(token) = self.token else {
            return Ok(None);
        };
        let mut notice = None;
        if quitting {
            self.stop();
        }
        self.controls(controls, token, ready, quitting)?;
        while let Some(event) = player.poll_event() {
            match event {
                PlaybackEvent::Ready { token: t, .. } if t == token => self.output_ready = true,
                PlaybackEvent::Drained {
                    token: t,
                    generation,
                } if t == token
                    && (Some(generation) == self.stop_generation
                        || Some(generation) == self.play_generation) =>
                {
                    self.drained = true;
                    self.stop_generation = None;
                    self.play_generation = None;
                    notice = Some("Output drained · input parked · p resumes dictation".into());
                }
                PlaybackEvent::Failed { token: t, message } if t == token => {
                    self.request = None;
                    self.stop_needed = true;
                    notice = Some(message);
                }
                _ => {}
            }
        }
        // Hardware may only be armed after the closed-source/refinement barrier,
        // capture Undo grace, and every previously received keyboard input are drained.
        if self.parked && ready && !self.armed && player.arm(token).is_ok() {
            self.armed = true;
        }
        if self.parked && self.armed && self.stop_needed && self.stop_generation.is_none() {
            match player.stop() {
                Ok(generation) => {
                    self.stop_generation = Some(generation);
                    self.stop_needed = false;
                    self.drained = false;
                }
                Err(error) => notice = Some(error),
            }
        }
        if !quitting
            && !self.resume_requested
            && self.parked
            && ready
            && self.output_ready
            && !self.stop_needed
            && self.stop_generation.is_none()
        {
            if let Some((dir, id)) = &self.request {
                if !self.loading && self.pcm.is_none() {
                    let loader = self.loader.get_or_insert_with(Loader::new);
                    if loader
                        .requests
                        .try_send((token, dir.clone(), id.clone()))
                        .is_ok()
                    {
                        self.loading = true;
                    }
                }
            }
            if let Some(loader) = &self.loader {
                while let Ok((t, id, result)) = loader.results.try_recv() {
                    if t == token
                        && self
                            .request
                            .as_ref()
                            .is_some_and(|(_, current)| current == &id)
                    {
                        self.loading = false;
                        match result {
                            Ok(pcm) => self.pcm = Some(pcm),
                            Err(error) => {
                                self.request = None;
                                notice = Some(error);
                            }
                        }
                    }
                }
            }
            if let (Some((_, id)), Some(pcm)) = (&self.request, &self.pcm) {
                let generation = *self
                    .play_generation
                    .get_or_insert_with(|| player.next_generation());
                match player
                    .handle()
                    .play(token, generation, id.clone(), pcm.clone())
                {
                    Ok(()) => {
                        self.pcm = None;
                        self.request = None;
                        self.drained = false;
                        notice = Some("Playing verified snippet · input parked".into());
                    }
                    Err(error) => notice = Some(error),
                }
            }
        }
        Ok(notice)
    }
}

impl LiveLearnState {
    pub(in crate::tui) fn replay_selected(&mut self) -> LiveLearnOutcome {
        let toast = if let (Some(dir), Some(item)) = (&self.profile_dir, self.selected_snippet()) {
            let (dir, id) = (dir.clone(), item.capture.clip_id.clone());
            self.playback.request(dir, id);
            "Replaying verified snippet · input parked"
        } else {
            "Snippet audio unavailable"
        };
        LiveLearnOutcome {
            dirty: true,
            toast: Some(toast.into()),
            pause_mic: None,
        }
    }

    pub(in crate::tui) fn toggle_play_selected(&mut self) -> LiveLearnOutcome {
        let toast = if self.player.is_playing() {
            self.playback.stop();
            "Stopping snippet · input remains parked"
        } else if let (Some(dir), Some(item)) = (&self.profile_dir, self.selected_snippet()) {
            let (dir, id) = (dir.clone(), item.capture.clip_id.clone());
            self.playback.request(dir, id);
            "Parking microphone before verified snippet playback"
        } else {
            "Snippet audio unavailable"
        };
        LiveLearnOutcome {
            dirty: true,
            toast: Some(toast.into()),
            pause_mic: None,
        }
    }
}

#[cfg(test)]
#[path = "live_learn_playback_tests.rs"]
mod tests;
