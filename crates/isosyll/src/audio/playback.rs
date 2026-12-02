//! Asynchronous output control. Only a parked recording session may authorize sound.
#![forbid(unsafe_code)]
use crossbeam_channel::{bounded, Receiver, Sender, TrySendError};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
#[cfg(target_os = "macos")]
mod native;
mod worker;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputDevice {
    pub id: String,
    pub label: String,
}
#[derive(Debug, Clone)]
pub enum PlaybackEvent {
    Ready {
        token: u64,
        device: OutputDevice,
    },
    Started {
        token: u64,
        generation: u64,
        utt_id: String,
    },
    Drained {
        token: u64,
        generation: u64,
    },
    Failed {
        token: u64,
        message: String,
    },
}
pub(crate) enum Command {
    Arm(u64),
    Play {
        token: u64,
        generation: u64,
        utt_id: String,
        pcm: Arc<[i16]>,
    },
    Stop {
        token: u64,
        generation: u64,
    },
    NextDevice(u64),
    Shutdown,
}
#[derive(Clone)]
pub struct PlaybackHandle {
    commands: Sender<Command>,
    controls: Sender<Command>,
    shutdown: Arc<AtomicBool>,
}
impl PlaybackHandle {
    pub fn play(
        &self,
        token: u64,
        generation: u64,
        utt_id: String,
        pcm: Vec<i16>,
    ) -> Result<(), String> {
        self.commands
            .try_send(Command::Play {
                token,
                generation,
                utt_id,
                pcm: pcm.into(),
            })
            .map_err(send_error)
    }
    pub fn stop(&self, token: u64, generation: u64) -> Result<(), String> {
        self.controls
            .try_send(Command::Stop { token, generation })
            .map_err(send_error)
    }
}
pub struct ClipPlayer {
    handle: PlaybackHandle,
    events: Receiver<PlaybackEvent>,
    token: u64,
    generation: u64,
    playing: Option<String>,
    pub device: Option<OutputDevice>,
}
impl Default for ClipPlayer {
    fn default() -> Self {
        let (send, commands) = bounded(8);
        let (controls, priority) = bounded(4);
        let (events, receive) = bounded(16);
        let shutdown = Arc::new(AtomicBool::new(false));
        let halted = Arc::clone(&shutdown);
        std::thread::spawn(move || worker::run(commands, priority, events, halted));
        Self {
            handle: PlaybackHandle {
                commands: send,
                controls,
                shutdown,
            },
            events: receive,
            token: 0,
            generation: 0,
            playing: None,
            device: None,
        }
    }
}
fn send_error<T>(error: TrySendError<T>) -> String {
    match error {
        TrySendError::Full(_) => {
            "Playback queue busy; input remains parked; retrying stop or choose the action again"
                .into()
        }
        TrySendError::Disconnected(_) => "Playback worker unavailable; input remains parked".into(),
    }
}
impl ClipPlayer {
    #[cfg(test)]
    pub(crate) fn fake() -> (Self, Receiver<Command>, Sender<PlaybackEvent>) {
        Self::fake_with_capacity(64)
    }
    #[cfg(test)]
    pub(crate) fn fake_with_capacity(
        capacity: usize,
    ) -> (Self, Receiver<Command>, Sender<PlaybackEvent>) {
        let (send, commands) = bounded(capacity);
        let (events, receive) = bounded(64);
        (
            Self {
                handle: PlaybackHandle {
                    commands: send.clone(),
                    controls: send,
                    shutdown: Arc::new(AtomicBool::new(false)),
                },
                events: receive,
                token: 0,
                generation: 0,
                playing: None,
                device: None,
            },
            commands,
            events,
        )
    }
    pub fn handle(&self) -> PlaybackHandle {
        self.handle.clone()
    }
    pub fn is_playing(&self) -> bool {
        self.playing.is_some()
    }
    pub fn playing_utt_id(&self) -> Option<&str> {
        self.playing.as_deref()
    }
    pub fn armed_for(&self, token: u64) -> bool {
        self.token == token
    }
    pub fn arm(&mut self, token: u64) -> Result<(), String> {
        self.handle
            .controls
            .try_send(Command::Arm(token))
            .map_err(send_error)?;
        self.token = token;
        self.playing = None;
        self.device = None;
        Ok(())
    }
    pub fn next_generation(&mut self) -> u64 {
        self.generation = self
            .generation
            .checked_add(1)
            .expect("playback generation exhausted");
        self.generation
    }
    /// Device stop, callback quiescence and tail waiting happen off the UI thread.
    pub fn stop(&mut self) -> Result<u64, String> {
        let generation = self
            .generation
            .checked_add(1)
            .expect("playback generation exhausted");
        self.handle.stop(self.token, generation)?;
        self.generation = generation;
        self.playing = None;
        Ok(generation)
    }
    pub fn next_device(&mut self) -> Result<(), String> {
        self.stop()?;
        self.handle
            .commands
            .try_send(Command::NextDevice(self.token))
            .map_err(send_error)
    }
    pub fn poll_event(&mut self) -> Option<PlaybackEvent> {
        let event = self.events.try_recv().ok()?;
        match &event {
            PlaybackEvent::Ready { token, device } if *token == self.token => {
                self.device = Some(device.clone())
            }
            PlaybackEvent::Started {
                token,
                generation,
                utt_id,
            } if *token == self.token && *generation == self.generation => {
                self.playing = Some(utt_id.clone())
            }
            PlaybackEvent::Drained { token, generation }
                if *token == self.token && *generation == self.generation =>
            {
                self.playing = None
            }
            PlaybackEvent::Failed { token, .. } if *token == self.token => self.playing = None,
            _ => {}
        }
        Some(event)
    }
}
impl Drop for ClipPlayer {
    fn drop(&mut self) {
        self.handle.shutdown.store(true, Ordering::Release);
        let _ = self.handle.controls.try_send(Command::Shutdown);
    }
}
