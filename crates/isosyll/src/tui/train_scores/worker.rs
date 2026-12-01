//! Owns the parked TrainSession and its exclusive ledger lease throughout review.
use super::*;
use crate::audio::playback::PlaybackHandle;
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Duration;
use ultra_personal::{
    load_verified_pcm, read_profile_catalog, CatalogClip, DataSplit, ProfileCatalog,
};

pub(super) enum Work {
    Park {
        token: u64,
        session: Box<TrainSession>,
    },
    Refresh(u64),
    Play {
        token: u64,
        generation: u64,
        utt_id: String,
        audio_sha256: String,
    },
    Mutate {
        token: u64,
        utt_id: String,
        rerecord: bool,
        now_ms: u64,
    },
    Return(u64),
    Shutdown,
}
pub(super) enum Update {
    Parked {
        token: u64,
        result: Result<(Vec<RecordingReviewRow>, Option<TeacherWorkerStatus>), String>,
    },
    Rows {
        token: u64,
        result: Result<(Vec<RecordingReviewRow>, Option<TeacherWorkerStatus>), String>,
    },
    Notice {
        token: u64,
        message: String,
        failed: bool,
    },
    MutationDone {
        token: u64,
        message: String,
        failed: bool,
    },
    Returned {
        token: u64,
        session: Box<TrainSession>,
    },
}
pub(super) struct ReviewWorker {
    pub send: crossbeam_channel::Sender<Work>,
    pub events: crossbeam_channel::Receiver<Update>,
    pub priority: crossbeam_channel::Sender<Work>,
    shutdown: Arc<AtomicBool>,
}
impl ReviewWorker {
    pub fn new(playback: PlaybackHandle) -> Self {
        let (send, commands) = crossbeam_channel::bounded(8);
        let (priority, critical) = crossbeam_channel::bounded(1);
        let (events, receive) = crossbeam_channel::bounded(16);
        let shutdown = Arc::new(AtomicBool::new(false));
        let halted = Arc::clone(&shutdown);
        std::thread::spawn(move || run(commands, critical, events, playback, halted, || true));
        Self {
            send,
            events: receive,
            priority,
            shutdown,
        }
    }
    #[cfg(test)]
    pub fn controlled(playback: PlaybackHandle) -> (Self, crossbeam_channel::Sender<()>) {
        let (send, commands) = crossbeam_channel::bounded(1);
        let (priority, critical) = crossbeam_channel::bounded(1);
        let (events, receive) = crossbeam_channel::bounded(1);
        let (advance, steps) = crossbeam_channel::bounded(1);
        let shutdown = Arc::new(AtomicBool::new(false));
        let halted = Arc::clone(&shutdown);
        let stopping = Arc::clone(&shutdown);
        std::thread::spawn(move || {
            run(commands, critical, events, playback, halted, move || loop {
                if stopping.load(Ordering::Acquire) {
                    return false;
                }
                match steps.recv_timeout(Duration::from_millis(25)) {
                    Ok(()) => return true,
                    Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
                    Err(crossbeam_channel::RecvTimeoutError::Disconnected) => return false,
                }
            })
        });
        (
            Self {
                send,
                priority,
                events: receive,
                shutdown,
            },
            advance,
        )
    }
}
impl Drop for ReviewWorker {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        let _ = self.priority.try_send(Work::Shutdown);
    }
}
fn load(
    root: &std::path::Path,
    catalog: &mut Option<ProfileCatalog>,
) -> Result<(Vec<RecordingReviewRow>, Option<TeacherWorkerStatus>), String> {
    // This worker owns the only ledger writer. Reuse its verified immutable view
    // while polling the independent teacher cache; mutations invalidate it below.
    if catalog.is_none() {
        *catalog = Some(read_profile_catalog(root).map_err(|error| error.to_string())?);
    }
    let view = catalog.as_ref().expect("verified catalog");
    let captures = view
        .clips
        .iter()
        .filter(|clip| !clip.withdrawn && clip.capture.split == DataSplit::Train)
        .map(|clip| clip.capture.clone())
        .collect::<Vec<_>>();
    let cache = TeacherCheckCache::open(root)
        .map_err(|error| format!("Teacher cache unavailable: {error}"))?;
    let rows = cache.ranked_recordings(&captures);
    let status = TeacherWorkerStatus::load(root);
    Ok((rows, status))
}
fn selected(catalog: &Option<ProfileCatalog>, id: &str, hash: &str) -> Result<CatalogClip, String> {
    catalog
        .as_ref()
        .and_then(|view| {
            view.clips.iter().find(|clip| {
                clip.capture.utt_id == id
                    && clip.capture.audio_sha256 == hash
                    && !clip.withdrawn
                    && clip.capture.split == DataSplit::Train
            })
        })
        .cloned()
        .ok_or_else(|| "Selected recording is stale or unavailable".into())
}
fn run(
    commands: crossbeam_channel::Receiver<Work>,
    critical: crossbeam_channel::Receiver<Work>,
    events: crossbeam_channel::Sender<Update>,
    playback: PlaybackHandle,
    shutdown: Arc<AtomicBool>,
    mut before_receive: impl FnMut() -> bool,
) {
    macro_rules! emit {
        ($event:expr) => {
            if !send_event(&events, &shutdown, $event) {
                return;
            }
        };
    }
    let mut parked: Option<(u64, Box<TrainSession>, PathBuf)> = None;
    let mut catalog = None;
    loop {
        if shutdown.load(Ordering::Acquire) || !before_receive() {
            return;
        }
        let command = crossbeam_channel::select_biased! {
            recv(critical) -> message => message,
            recv(commands) -> message => message,
            default(Duration::from_millis(25)) => continue,
        };
        let Ok(command) = command else {
            return;
        };
        match command {
            Work::Shutdown => break,
            Work::Park { token, session } => {
                let root = session.profile_dir().to_path_buf();
                catalog = None;
                let result = load(&root, &mut catalog);
                parked = Some((token, session, root));
                emit!(Update::Parked { token, result });
            }
            Work::Refresh(token) if parked.as_ref().is_some_and(|(old, _, _)| *old == token) => {
                let root = &parked.as_ref().expect("parked session").2;
                let result = load(root, &mut catalog);
                emit!(Update::Rows { token, result });
            }
            Work::Play {
                token,
                generation,
                utt_id,
                audio_sha256,
            } if parked.as_ref().is_some_and(|(old, _, _)| *old == token) => {
                let root = &parked.as_ref().expect("parked session").2;
                let result = selected(&catalog, &utt_id, &audio_sha256)
                    .and_then(|clip| {
                        load_verified_pcm(root, &clip).map_err(|error| error.to_string())
                    })
                    .and_then(|pcm| playback.play(token, generation, utt_id, pcm));
                if let Err(message) = result {
                    emit!(Update::Notice {
                        token,
                        message,
                        failed: true,
                    });
                }
            }
            Work::Mutate {
                token,
                utt_id,
                rerecord,
                now_ms,
            } if parked.as_ref().is_some_and(|(old, _, _)| *old == token) => {
                let (_, session, root) = parked.as_mut().expect("parked session");
                let result = if rerecord {
                    session.rerecord_capture(&utt_id, now_ms).map(|changed| {
                        if changed {
                            "Prompt restored. Press c to record."
                        } else {
                            "Recording already withdrawn."
                        }
                    })
                } else {
                    session
                        .withdraw_capture(&utt_id, "tui_score_review_withdraw", now_ms)
                        .map(|_| "Recording withdrawn; WAV retained.")
                };
                let failed = result.is_err();
                let message = result
                    .map(str::to_owned)
                    .unwrap_or_else(|error| format!("Change was not saved: {error}"));
                emit!(Update::MutationDone {
                    token,
                    message,
                    failed,
                });
                catalog = None;
                let result = load(root, &mut catalog);
                emit!(Update::Rows { token, result });
            }
            Work::Return(token) if parked.as_ref().is_some_and(|(old, _, _)| *old == token) => {
                let (_, session, _) = parked.take().expect("parked session");
                catalog = None;
                emit!(Update::Returned { token, session });
            }
            _ => {}
        }
    }
}

fn send_event(
    events: &crossbeam_channel::Sender<Update>,
    shutdown: &AtomicBool,
    mut event: Update,
) -> bool {
    loop {
        if shutdown.load(Ordering::Acquire) {
            return false;
        }
        match events.send_timeout(event, Duration::from_millis(25)) {
            Ok(()) => return true,
            Err(crossbeam_channel::SendTimeoutError::Timeout(pending)) => event = pending,
            Err(crossbeam_channel::SendTimeoutError::Disconnected(_)) => return false,
        }
    }
}
