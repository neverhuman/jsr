//! Real-model harness; selected PCM and transcript text remain in memory.

use std::collections::BTreeSet;
use std::path::PathBuf;

use sha2::{Digest, Sha256};

use crate::model::ModelDir;
use crate::sleep::{ModelState, Route, SleepStats};
use crate::stream::{SegAction, Segmenter};
use ultra_engine::commit::{run_commit_pcm, CommitConfig};
use ultra_engine::{Engine, Workspace};

pub(super) fn inputs() -> (ModelDir, Vec<i16>) {
    let model = std::env::var_os("ISOSYLL_MODEL")
        .map(PathBuf::from)
        .expect("set ISOSYLL_MODEL to the verified released model directory");
    let fixture = std::env::var_os("ISOSYLL_SLEEP_FIXTURE")
        .map(PathBuf::from)
        .expect("set ISOSYLL_SLEEP_FIXTURE to permitted local 16kHz s16le PCM");
    let bytes = std::fs::read(fixture).expect("read explicitly permitted fixture");
    assert_eq!(bytes.len() % 2, 0, "PCM must contain whole int16 samples");
    let pcm = bytes
        .chunks_exact(2)
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
        .collect();
    let dir = crate::model::resolve(Some(&model), &crate::model::ResolveEnv::default())
        .expect("released model directory");
    (dir, pcm)
}

pub(super) fn pcm_hash(pcm: &[i16]) -> String {
    let mut hash = Sha256::new();
    for sample in pcm {
        hash.update(sample.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

fn text_hash(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Signature {
    Partial {
        id: u64,
        text: String,
    },
    Endpoint {
        id: u64,
        start: u64,
        end: u64,
        pcm: String,
        pcm_samples: usize,
        provisional: String,
        final_text: String,
        forced_advances: u64,
    },
}

pub(super) struct Epoch {
    pub(super) origin: u64,
    pub(super) id_base: u64,
    pub(super) chunks: Vec<Vec<i16>>,
    pub(super) signatures: Vec<Signature>,
    pub(super) flush_at_eof: bool,
}

pub(super) struct Final {
    pub(super) id: u64,
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) pcm_start: u64,
    pub(super) first_word: Option<String>,
}

pub(super) struct Run {
    pub(super) epochs: Vec<Epoch>,
    pub(super) finals: Vec<Final>,
    pub(super) stats: SleepStats,
    pub(super) live_decode_calls: u64,
    pub(super) armed_reset_refused: bool,
}

struct Recorder {
    engine: Engine,
    cfg: CommitConfig,
    workspace: Workspace,
    finals: Vec<Final>,
    ids: BTreeSet<u64>,
}

impl Recorder {
    fn new(segmenter: &Segmenter) -> Self {
        let (engine, cfg) = segmenter.refiner(1);
        Self {
            engine,
            cfg,
            workspace: Workspace::default(),
            finals: Vec::new(),
            ids: BTreeSet::new(),
        }
    }

    fn record(
        &mut self,
        actions: Vec<SegAction>,
        epoch: &mut Epoch,
        source: &[i16],
        forwarded_end: u64,
    ) {
        for action in actions {
            match action {
                SegAction::Partial { id, text, .. } => epoch.signatures.push(Signature::Partial {
                    id: id - epoch.id_base,
                    text: text_hash(&text),
                }),
                SegAction::Endpoint { id, snapshot } => {
                    assert!(self.ids.insert(id), "duplicate final segment ID");
                    assert!(
                        !snapshot.pcm_truncated,
                        "permitted witness exceeded a segment bound"
                    );
                    assert!(
                        snapshot.start_sample >= epoch.origin,
                        "timestamp precedes selected epoch"
                    );
                    assert!(
                        snapshot.end_sample <= forwarded_end,
                        "timestamp exceeds forwarded source"
                    );
                    assert!(
                        snapshot.end_sample >= snapshot.start_sample,
                        "timestamp regressed"
                    );
                    let pcm_start = snapshot
                        .end_sample
                        .checked_sub(snapshot.pcm.len() as u64)
                        .expect("PCM start");
                    assert!(
                        pcm_start >= snapshot.start_sample,
                        "PCM exceeds its source interval"
                    );
                    assert!(
                        snapshot.end_sample <= source.len() as u64,
                        "snapshot exceeds captured audio"
                    );
                    assert_eq!(
                        pcm_hash(&snapshot.pcm),
                        pcm_hash(&source[pcm_start as usize..snapshot.end_sample as usize]),
                        "snapshot PCM differs from its absolute source suffix"
                    );
                    let final_text =
                        run_commit_pcm(&self.engine, self.cfg, &snapshot.pcm, &mut self.workspace)
                            .expect("released c16/B16 endpoint refinement")
                            .0;
                    self.finals.push(Final {
                        id,
                        start: snapshot.start_sample,
                        end: snapshot.end_sample,
                        pcm_start,
                        first_word: final_text.split_whitespace().next().map(str::to_owned),
                    });
                    epoch.signatures.push(Signature::Endpoint {
                        id: id - epoch.id_base,
                        start: snapshot.start_sample - epoch.origin,
                        end: snapshot.end_sample - epoch.origin,
                        pcm: pcm_hash(&snapshot.pcm),
                        pcm_samples: snapshot.pcm.len(),
                        provisional: text_hash(&snapshot.provisional),
                        final_text: text_hash(final_text.trim()),
                        forced_advances: snapshot.forced_advances,
                    });
                }
                SegAction::Phones { .. } => {}
            }
        }
    }
}

fn drain(
    route: &mut Route,
    segmenter: &mut Segmenter,
    recorder: &mut Recorder,
    run: &mut Run,
    current: &mut Option<usize>,
    source: &[i16],
) {
    while let Some(chunk) = route.next_chunk().expect("bounded source journal") {
        if chunk.begin_epoch || current.is_none() {
            let id_base = segmenter.current_id();
            assert!(
                !segmenter.speech_armed(),
                "wake attempted to replace an armed utterance"
            );
            if chunk.begin_epoch {
                segmenter
                    .begin_epoch_at(chunk.start_sample)
                    .expect("new source-coordinate epoch");
            }
            assert_eq!(
                segmenter.current_id(),
                id_base,
                "epoch reset reused segment IDs"
            );
            run.epochs.push(Epoch {
                origin: chunk.start_sample,
                id_base,
                chunks: Vec::new(),
                signatures: Vec::new(),
                flush_at_eof: false,
            });
            *current = Some(run.epochs.len() - 1);
        }
        let index = current.expect("a selected chunk has an epoch");
        let end = chunk.end_sample();
        let epoch = &mut run.epochs[index];
        let expected_start =
            epoch.origin + epoch.chunks.iter().map(|pcm| pcm.len() as u64).sum::<u64>();
        assert_eq!(
            chunk.start_sample, expected_start,
            "selected PCM duplicated or drifted within epoch"
        );
        let actions = segmenter
            .push_actions(&chunk.pcm)
            .expect("root live policy");
        run.live_decode_calls += segmenter.last_push_steps() as u64;
        recorder.record(actions, epoch, source, end);
        epoch.chunks.push(chunk.pcm);
        if segmenter.speech_armed() && !run.armed_reset_refused {
            assert!(
                segmenter.begin_epoch_at(end).is_err(),
                "armed segment reset must refuse"
            );
            run.armed_reset_refused = true;
        }
        route
            .complete_chunk(end, segmenter.speech_armed(), segmenter.model_activity())
            .expect("actual model/endpointer feedback");
        if route.stats().state == ModelState::Sleeping {
            *current = None;
        }
    }
}

pub(super) fn decode(dir: &ModelDir, source: &[i16], sleeping: bool) -> Run {
    let mut segmenter = Segmenter::new(dir, 1, false).expect("released live model initialization");
    let mut recorder = Recorder::new(&segmenter);
    let mut route = Route::new(sleeping);
    let mut run = Run {
        epochs: Vec::new(),
        finals: Vec::new(),
        stats: SleepStats::default(),
        live_decode_calls: 0,
        armed_reset_refused: false,
    };
    let mut current = None;
    let mut position = 0;
    // Acquisition boundaries deliberately differ from both detector frame sizes and ASR chunks.
    let packets = [13, 307, 511, 129, 640, 17, 127];
    let mut packet = 0;
    while position < source.len() {
        let end = (position + packets[packet % packets.len()]).min(source.len());
        route
            .ingest(&source[position..end])
            .expect("continuous capture");
        drain(
            &mut route,
            &mut segmenter,
            &mut recorder,
            &mut run,
            &mut current,
            source,
        );
        position = end;
        packet += 1;
    }
    route.finish_input().expect("EOF detector-only padding");
    drain(
        &mut route,
        &mut segmenter,
        &mut recorder,
        &mut run,
        &mut current,
        source,
    );
    assert!(route.is_done(), "EOF left pending required PCM");
    let discard_idle =
        sleeping && !segmenter.speech_armed() && segmenter.open_range().1 < source.len() as u64;
    if discard_idle {
        segmenter
            .begin_epoch_at(source.len() as u64)
            .expect("discard already-endpointed idle tail");
    }
    let final_actions = segmenter.finish_actions().expect("finish live policy");
    if let Some(index) = current.filter(|_| !discard_idle) {
        run.epochs[index].flush_at_eof = true;
        recorder.record(
            final_actions,
            &mut run.epochs[index],
            source,
            source.len() as u64,
        );
    } else {
        assert!(
            final_actions.is_empty(),
            "previous sleeping tail produced a final"
        );
    }
    run.stats = route.stats();
    run.finals = recorder.finals;
    assert_eq!(run.stats.captured_samples, source.len() as u64);
    assert_eq!(
        run.stats.captured_samples,
        run.stats.forwarded_samples + run.stats.skipped_samples + run.stats.pending_samples,
        "speech buffer accounting is incomplete"
    );
    assert_eq!(run.stats.pending_samples, 0);
    for pair in run.finals.windows(2) {
        assert_eq!(
            pair[1].id,
            pair[0].id + 1,
            "final IDs must remain ordered across wakes"
        );
        assert!(
            pair[1].start >= pair[0].end,
            "absolute final ranges overlap or regress"
        );
    }
    run
}

pub(super) fn assert_isolated_epochs(dir: &ModelDir, run: &Run) {
    let mut previous_end = 0;
    for selected in &run.epochs {
        assert!(
            selected.origin >= previous_end,
            "wake replay duplicated already selected PCM"
        );
        let source: Vec<i16> = selected.chunks.iter().flatten().copied().collect();
        previous_end = selected.origin + source.len() as u64;
        let mut isolated = Segmenter::new(dir, 1, false).expect("fresh isolated model state");
        let mut recorder = Recorder::new(&isolated);
        let mut oracle = Epoch {
            origin: 0,
            id_base: 0,
            chunks: Vec::new(),
            signatures: Vec::new(),
            flush_at_eof: selected.flush_at_eof,
        };
        let mut end = 0;
        for chunk in &selected.chunks {
            end += chunk.len() as u64;
            let actions = isolated.push_actions(chunk).expect("isolated selected PCM");
            recorder.record(actions, &mut oracle, &source, end);
        }
        if selected.flush_at_eof {
            let actions = isolated.finish_actions().expect("isolated EOF");
            recorder.record(actions, &mut oracle, &source, end);
        }
        assert_eq!(
            selected.signatures, oracle.signatures,
            "gated epoch differs from fresh isolated decoding of its exact selected PCM"
        );
    }
}
