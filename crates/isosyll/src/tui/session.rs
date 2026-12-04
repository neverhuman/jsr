//! Bounded acquisition/refinement workers and reliable ordered final-text delivery.

use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use crossbeam_channel::{bounded, Receiver, Sender};
use ultra_engine::commit::{CommitSnapshot, SessionLexicalMemory};
use ultra_engine::telemetry::{
    ArchSummary, AttentionSnapshot, BeamSnapshot, CommitTrace, KvOccupancy, LayerStat, PhaseProfile,
};
use ultra_engine::WordConfidence;
use ultra_personal::TrainingContext;

mod source;
pub(super) use source::source_worker;

use super::app::{SourceState, UiEvent};
use super::training::{TrainingBridge, TrainingTake};
use crate::audio::{AudioFormat, NativeLevels};
use crate::sleep::SleepStats;
use crate::stream::SegAction;

pub(super) enum Wire {
    Ui(UiEvent),
    Ready(AudioFormat, Instant),
    ModelPartial {
        id: u64,
        source_end_sample: u64,
        observed_at: Instant,
    },
    TrainSegment {
        take: TrainingTake,
        text: String,
        pcm_16k: Vec<i16>,
    },
    TrainReady(TrainingContext),
    TrainProcessing(TrainingContext),
    TrainEarlySpeech,
    Parked(u64),
    Resumed {
        token: u64,
        format: AudioFormat,
        opened_at: Instant,
    },
    ResumeFailed {
        token: u64,
        reason: String,
    },
    InputDisconnected {
        reason: String,
    },
    InputReconnected {
        format: AudioFormat,
        opened_at: Instant,
        identity_changed: bool,
        paused: bool,
    },
    LiveLearnClip {
        segment_id: u64,
        start_sample: u64,
        end_sample: u64,
        text: String,
        words: Vec<WordConfidence>,
        pcm_16k: Vec<i16>,
    },
    InputDone,
    RefinerDone,
    Failure(String),
}

#[derive(Clone, Copy)]
pub(super) enum Control {
    Pause(bool),
    Park(u64),
    Resume(u64),
    ReconnectNow,
    Stop,
    Cancel,
}

/// Lock-free UI-to-inference visual, self-training & opt-in voice controls (zero cost when off).
pub(super) struct TapControl {
    pub(super) tier: AtomicU8,
    pub(super) layer_stride: AtomicU8,
    #[allow(dead_code)]
    pub(super) attn_layer: AtomicU8,
    pub(super) hangover_ms: AtomicU32,
    pub(super) train_active: AtomicBool,
    pub(super) train_view: AtomicBool,
    pub(super) live_learn_active: AtomicBool,
    pub(super) phonemes_enabled: AtomicBool,
    pub(super) token_confidence: AtomicBool,
    pub(super) voice_armed: AtomicBool,
    pub(super) voice_lex_epoch: AtomicU64,
    pub(super) voice_lexicon: Mutex<Option<SessionLexicalMemory>>,
    pub(super) training: Mutex<TrainingBridge>,
}

impl TapControl {
    pub(super) fn new(tier: u8, layer_stride: u8) -> Self {
        Self {
            tier: AtomicU8::new(tier),
            layer_stride: AtomicU8::new(layer_stride),
            attn_layer: AtomicU8::new(0),
            hangover_ms: AtomicU32::new(600),
            train_active: AtomicBool::new(false),
            train_view: AtomicBool::new(false),
            live_learn_active: AtomicBool::new(false),
            phonemes_enabled: AtomicBool::new(false),
            token_confidence: AtomicBool::new(false),
            voice_armed: AtomicBool::new(false),
            voice_lex_epoch: AtomicU64::new(0),
            voice_lexicon: Mutex::new(None),
            training: Mutex::new(TrainingBridge::default()),
        }
    }

    pub(super) fn with_phonemes(self, on: bool) -> Self {
        self.phonemes_enabled.store(on, Ordering::Relaxed);
        self
    }
}

#[derive(Clone, Default)]
pub(super) struct Visual {
    pub(super) samples: Vec<f32>,
    pub(super) timeline: super::timeline::TimelineBatch,
    pub(super) published_at: Option<Instant>,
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
    pub(super) sleep: SleepStats,
    pub(super) arch: ArchSummary,
    pub(super) kv: KvOccupancy,
    pub(super) beam: BeamSnapshot,
    pub(super) mel_rows: VecDeque<Vec<f32>>,
    pub(super) layer_stats: Vec<LayerStat>,
    pub(super) phase_delta: PhaseProfile,
    pub(super) attention: Option<AttentionSnapshot>,
}

/// At most two accepted unresolved endpoints, independent of channel scheduling races.
pub(super) enum RefineJob {
    Segment(u64, CommitSnapshot, Option<Box<TrainingTake>>, bool),
    ParkFence(u64),
}

pub(super) struct Refinements {
    pub(super) sender: Sender<RefineJob>,
    pub(super) outstanding: Arc<AtomicUsize>,
}

impl Refinements {
    #[cfg(test)]
    fn submit(&self, id: u64, snapshot: CommitSnapshot) -> Result<(), String> {
        self.submit_training(id, snapshot, None)
    }

    pub(super) fn park_fence(&self, token: u64) -> Result<(), String> {
        self.sender
            .send(RefineJob::ParkFence(token))
            .map_err(|_| "refinement barrier unavailable".to_owned())
    }

    #[cfg(test)]
    fn submit_training(
        &self,
        id: u64,
        snapshot: CommitSnapshot,
        training: Option<TrainingTake>,
    ) -> Result<(), String> {
        self.submit_origin(id, snapshot, training, false)
    }

    fn submit_origin(
        &self,
        id: u64,
        snapshot: CommitSnapshot,
        training: Option<TrainingTake>,
        passive: bool,
    ) -> Result<(), String> {
        self.outstanding
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < 2).then_some(n + 1)
            })
            .map_err(|_| {
                "refinement overloaded (one running and one queued); input stopped".to_owned()
            })?;
        if self
            .sender
            .try_send(RefineJob::Segment(
                id,
                snapshot,
                training.map(Box::new),
                passive,
            ))
            .is_err()
        {
            self.outstanding.fetch_sub(1, Ordering::AcqRel);
            return Err("refinement worker unavailable; input stopped".into());
        }
        Ok(())
    }
}

pub(super) struct RefineOutput {
    pub(super) text: String,
    pub(super) wall_ms: f64,
    pub(super) trace: Option<CommitTrace>,
    pub(super) words: Vec<WordConfidence>,
}

pub(super) fn refine_snapshot(
    engine: &ultra_engine::Engine,
    cfg: ultra_engine::commit::CommitConfig,
    snapshot: &CommitSnapshot,
    ws: &mut ultra_engine::Workspace,
) -> Result<RefineOutput, String> {
    let (text, trace, words) = ultra_engine::commit::run_commit_pcm_traced_words(
        engine,
        cfg,
        &snapshot.provisional,
        &snapshot.pcm,
        ws,
        true,
    )
    .map_err(|e| e.to_string())?;
    Ok(RefineOutput {
        wall_ms: trace.wall_ms,
        text,
        trace: Some(trace),
        words,
    })
}

pub(super) fn final_worker(
    events: Sender<Wire>,
    cancel: Arc<AtomicBool>,
    _tap_ctrl: Arc<TapControl>,
    mut refine: impl FnMut(&CommitSnapshot) -> Result<RefineOutput, String> + Send + 'static,
) -> (Refinements, thread::JoinHandle<()>) {
    let (sender, jobs) = bounded::<RefineJob>(2);
    let outstanding = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&outstanding);
    let handle = thread::spawn(move || {
        let mut poisoned = false;
        for job in jobs {
            let (id, snapshot, training, passive) = match job {
                RefineJob::ParkFence(token) => {
                    if events.send(Wire::Parked(token)).is_err() {
                        return;
                    }
                    continue;
                }
                RefineJob::Segment(id, snapshot, training, passive) => {
                    (id, snapshot, training.map(|take| *take), passive)
                }
            };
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
            let (event, trace, words, train_seg) = match result {
                Ok(out) => {
                    let trimmed = out.text.trim().to_owned();
                    let train_seg = match training {
                        Some(take) => Some(Wire::TrainSegment {
                            take,
                            text: trimmed.clone(),
                            pcm_16k: snapshot.pcm,
                        }),
                        None if passive => Some(Wire::LiveLearnClip {
                            segment_id: id,
                            start_sample: snapshot.start_sample,
                            end_sample: snapshot.end_sample,
                            text: trimmed.clone(),
                            words: out.words.clone(),
                            pcm_16k: snapshot.pcm,
                        }),
                        None => None,
                    };
                    (
                        UiEvent::Final {
                            id,
                            text: trimmed,
                            wall_ms: out.wall_ms,
                        },
                        out.trace,
                        out.words,
                        train_seg,
                    )
                }
                Err(reason) => {
                    let _ = events.send(Wire::Failure(reason.clone()));
                    (UiEvent::Incomplete { id, reason }, None, Vec::new(), None)
                }
            };
            if let Some(trace) = trace {
                let _ = events.send(Wire::Ui(UiEvent::CommitTrace(trace)));
            }
            if !words.is_empty() {
                let _ = events.send(Wire::Ui(UiEvent::WordConfidences { id, words }));
            }
            if let Some(seg) = train_seg {
                let _ = events.send(seg);
            }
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
    training: &mut Option<TrainingContext>,
    discontinuous: bool,
    passive: bool,
) -> Result<(), String> {
    for action in actions {
        match action {
            SegAction::Partial {
                id,
                text,
                words,
                phones,
            } => {
                if !words.is_empty() {
                    events
                        .send(Wire::Ui(UiEvent::WordConfidences { id, words }))
                        .map_err(|_| "UI closed")?;
                }
                if !phones.is_empty() {
                    events
                        .send(Wire::Ui(UiEvent::Phones { id, phones }))
                        .map_err(|_| "UI closed")?;
                }
                events
                    .send(Wire::Ui(UiEvent::Partial { id, text }))
                    .map_err(|_| "UI closed")?;
            }
            SegAction::Phones { id, phones } => {
                if !phones.is_empty() {
                    events
                        .send(Wire::Ui(UiEvent::Phones { id, phones }))
                        .map_err(|_| "UI closed")?;
                }
            }
            SegAction::Endpoint { id, snapshot } => {
                let take = training
                    .take()
                    .map(|context| TrainingTake::freeze(context, &snapshot, discontinuous));
                if let Some(take) = &take {
                    let _ = events.send(Wire::TrainProcessing(take.context.clone()));
                }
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
                    finals.submit_origin(id, snapshot, take, passive).err()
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
#[path = "session_origin_tests.rs"]
mod origin_tests;
#[cfg(test)]
#[path = "session_tests.rs"]
mod tests;
