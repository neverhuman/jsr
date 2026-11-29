//! Bounded acquisition/refinement workers and reliable ordered final-text delivery.

use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, Receiver, Sender};
use ultra_engine::commit::CommitSnapshot;

use super::app::{SourceState, UiEvent};
use crate::args::TuiArgs;
use crate::audio::{AudioFormat, AudioPoll, AudioSource, NativeLevels};
use crate::stream::{SegAction, Segmenter};

pub(super) enum Wire {
    Ui(UiEvent),
    Ready(AudioFormat),
    InputDone,
    RefinerDone,
    Failure(String),
}

#[derive(Clone, Copy)]
pub(super) enum Control {
    Pause(bool),
    Stop,
    Cancel,
}

#[derive(Clone, Default)]
pub(super) struct Visual {
    pub(super) samples: Vec<f32>,
    pub(super) native: NativeLevels,
    pub(super) backlog: usize,
    pub(super) max_backlog: usize,
    pub(super) endpoint_ms: Option<u64>,
    pub(super) chunk_ms: VecDeque<f64>,
    pub(super) packets: u64,
    pub(super) live_decode_calls: u64,
    pub(super) samples_16k: u64,
    pub(super) input_frames: u64,
    pub(super) meaningful: bool,
    pub(super) current_id: u64,
    pub(super) range: (u64, u64),
}

/// At most two accepted unresolved endpoints, independent of channel scheduling races.
pub(super) struct Refinements {
    pub(super) sender: Sender<(u64, CommitSnapshot)>,
    pub(super) outstanding: Arc<AtomicUsize>,
}

impl Refinements {
    fn submit(&self, id: u64, snapshot: CommitSnapshot) -> Result<(), String> {
        self.outstanding
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < 2).then_some(n + 1)
            })
            .map_err(|_| {
                "refinement overloaded (one running and one queued); input stopped".to_owned()
            })?;
        if self.sender.try_send((id, snapshot)).is_err() {
            self.outstanding.fetch_sub(1, Ordering::AcqRel);
            return Err("refinement worker unavailable; input stopped".into());
        }
        Ok(())
    }
}

pub(super) fn final_worker(
    events: Sender<Wire>,
    cancel: Arc<AtomicBool>,
    mut refine: impl FnMut(&CommitSnapshot) -> Result<(String, f64), String> + Send + 'static,
) -> (Refinements, thread::JoinHandle<()>) {
    let (sender, jobs) = bounded::<(u64, CommitSnapshot)>(2);
    let outstanding = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&outstanding);
    let handle = thread::spawn(move || {
        let mut poisoned = false;
        for (id, snapshot) in jobs {
            let mut result = if cancel.load(Ordering::Acquire) || poisoned {
                Err("refinement cancelled or worker failed".to_owned())
            } else {
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| refine(&snapshot))) {
                    Ok(result) => result,
                    Err(_) => {
                        poisoned = true;
                        Err("refinement worker panicked".into())
                    }
                }
            };
            if cancel.load(Ordering::Acquire) {
                result = Err("refinement cancelled".into());
            }
            let event = match result {
                Ok((text, wall_ms)) => UiEvent::Final {
                    id,
                    text: text.trim().to_owned(),
                    wall_ms,
                },
                Err(reason) => {
                    let _ = events.send(Wire::Failure(reason.clone()));
                    UiEvent::Incomplete { id, reason }
                }
            };
            let sent = events.send(Wire::Ui(event)).is_ok();
            count.fetch_sub(1, Ordering::AcqRel);
            if !sent {
                return;
            }
        }
        let _ = events.send(Wire::RefinerDone);
    });
    (
        Refinements {
            sender,
            outstanding,
        },
        handle,
    )
}

fn actions(
    actions: Vec<SegAction>,
    finals: &Refinements,
    events: &Sender<Wire>,
) -> Result<(), String> {
    for action in actions {
        match action {
            SegAction::Partial { id, text } => {
                events
                    .send(Wire::Ui(UiEvent::Partial { id, text }))
                    .map_err(|_| "UI closed")?;
            }
            SegAction::Endpoint { id, snapshot } => {
                let truncated = snapshot.pcm_truncated;
                events
                    .send(Wire::Ui(UiEvent::Endpoint {
                        id,
                        start_sample: snapshot.start_sample,
                        end_sample: snapshot.end_sample,
                        provisional: snapshot.provisional.clone(),
                        truncated,
                    }))
                    .map_err(|_| "UI closed")?;
                let reason = if truncated {
                    Some("PCM window truncated; required final text unavailable".to_owned())
                } else {
                    finals.submit(id, snapshot).err()
                };
                if let Some(reason) = reason {
                    let _ = events.send(Wire::Ui(UiEvent::Incomplete {
                        id,
                        reason: reason.clone(),
                    }));
                    return Err(reason);
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn source_worker(
    args: TuiArgs,
    mut segmenter: Segmenter,
    finals: Refinements,
    controls: Receiver<Control>,
    events: Sender<Wire>,
    visual: Arc<Mutex<Visual>>,
    notice: Sender<()>,
    cancel: Arc<AtomicBool>,
    frozen: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
) {
    let result = (|| -> Result<(), String> {
        let mut source = AudioSource::open(args.file.as_deref(), args.device.as_deref())?;
        events
            .send(Wire::Ready(source.format().clone()))
            .map_err(|_| "UI closed")?;
        let mut control = None;
        let mut stopping = false;
        let mut last_meaningful = Instant::now();
        let mut last_notice = None::<Instant>;
        loop {
            if cancel.load(Ordering::Acquire) {
                return Err("session cancelled".into());
            }
            if stop.swap(false, Ordering::AcqRel) && !stopping {
                source.stop().map_err(|e| e.to_string())?;
                stopping = true;
                events
                    .send(Wire::Ui(UiEvent::State(SourceState::Draining)))
                    .map_err(|_| "UI closed")?;
            }
            if let Some(command) = control.take().or_else(|| controls.try_recv().ok()) {
                match command {
                    Control::Pause(paused) => {
                        if stopping {
                            continue;
                        }
                        source.set_paused(paused).map_err(|e| e.to_string())?;
                        events
                            .send(Wire::Ui(UiEvent::State(if paused {
                                SourceState::Paused
                            } else {
                                SourceState::Listening
                            })))
                            .map_err(|_| "UI closed")?;
                    }
                    Control::Stop => {
                        source.stop().map_err(|e| e.to_string())?;
                        stopping = true;
                        events
                            .send(Wire::Ui(UiEvent::State(SourceState::Draining)))
                            .map_err(|_| "UI closed")?;
                    }
                    Control::Cancel => return Err("session cancelled".into()),
                }
            }
            match source.poll().map_err(|e| {
                if let Ok(mut v) = visual.lock() {
                    v.input_frames = source.input_frames();
                    v.backlog = source.backlog_frames();
                    v.max_backlog = v.max_backlog.max(v.backlog);
                }
                e.to_string()
            })? {
                AudioPoll::Packet(packet) => {
                    let meaningful = packet.native.rms > 0.005 || packet.native.peak > 0.02;
                    if meaningful {
                        last_meaningful = Instant::now();
                    }
                    let t0 = Instant::now();
                    actions(segmenter.push_actions(&packet.pcm)?, &finals, &events)?;
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if let Ok(mut v) = visual.lock() {
                        v.samples.clear();
                        v.samples
                            .extend(packet.pcm.iter().map(|&s| f32::from(s) / 32768.0));
                        v.native = packet.native;
                        v.backlog = source.backlog_frames();
                        v.max_backlog = v.max_backlog.max(v.backlog);
                        v.endpoint_ms = segmenter.endpoint_remaining_ms();
                        if segmenter.last_push_steps() > 0 {
                            if v.chunk_ms.len() == 256 {
                                v.chunk_ms.pop_front();
                            }
                            v.chunk_ms.push_back(ms);
                            v.live_decode_calls += 1;
                        }
                        v.packets += 1;
                        v.samples_16k += packet.pcm.len() as u64;
                        v.input_frames = packet.input_frames;
                        v.meaningful = meaningful;
                        v.current_id = segmenter.current_id();
                        v.range = segmenter.open_range();
                    }
                    let fps = if last_meaningful.elapsed() >= Duration::from_secs(2) {
                        args.power.quiet_fps()
                    } else {
                        args.power.active_fps()
                    };
                    if !frozen.load(Ordering::Relaxed)
                        && last_notice.is_none_or(|last| {
                            last.elapsed() >= Duration::from_millis(1000_u64.div_ceil(fps))
                        })
                    {
                        let _ = notice.try_send(());
                        last_notice = Some(Instant::now());
                    }
                }
                AudioPoll::Wait(wait) => match controls.recv_timeout(wait) {
                    Ok(c) => control = Some(c),
                    Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                        return Err("session controls closed".into())
                    }
                    Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
                },
                AudioPoll::Paused => {
                    control = Some(controls.recv().map_err(|_| "session controls closed")?)
                }
                AudioPoll::Eof => {
                    actions(segmenter.finish_actions()?, &finals, &events)?;
                    break;
                }
            }
        }
        Ok(())
    })();
    if let Err(reason) = result {
        // The open interval is incomplete; never refine or publish provisional text after a gap.
        let (s0, s1) = segmenter.open_range();
        if s1 > s0 {
            let _ = events.send(Wire::Ui(UiEvent::Incomplete {
                id: segmenter.current_id(),
                reason: reason.clone(),
            }));
        }
        let _ = events.send(Wire::Failure(reason));
    }
    drop(finals);
    let _ = events.send(Wire::InputDone);
}

#[derive(Default)]
pub(super) struct OrderedFinals {
    pub(super) next: u64,
    pub(super) waiting: BTreeMap<u64, Option<String>>,
    pub(super) segments: u64,
    pub(super) bytes: u64,
}

impl OrderedFinals {
    pub(super) fn complete(
        &mut self,
        id: u64,
        text: Option<String>,
        output: &mut Option<File>,
    ) -> Result<(), String> {
        if id < self.next || self.waiting.contains_key(&id) {
            return Ok(());
        }
        if self.waiting.len() >= 3 {
            return Err("final-result ordering bound exceeded".into());
        }
        self.waiting.insert(id, text);
        while let Some(text) = self.waiting.remove(&self.next) {
            self.next += 1;
            if let Some(text) = text.filter(|t| !t.is_empty()) {
                self.segments += 1;
                self.bytes += text.len() as u64 + 1;
                if let Some(file) = output {
                    writeln!(file, "{text}")
                        .and_then(|()| file.flush())
                        .map_err(|e| e.to_string())?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "session_tests.rs"]
mod tests;
