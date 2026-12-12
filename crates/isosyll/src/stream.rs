//! `isosyll stream`: synchronous live-endpointer + commit-pass segmenter, a port of
//! `LiveCommitAsrStream::push_pcm` (`ultra-stream/src/native_commit.rs`) with no worker thread
//! and no deadline fallback.

use ultra_engine::commit::{
    run_commit_pcm, CommitConfig, CommitPassSession, CommitSnapshot, DEFAULT_SAMPLE_RATE,
};
use ultra_engine::{Engine, WordConfidence, Workspace};

use crate::decode::{
    commit_lm, e2s, live_engine, load_model, stream_commit_config, LIVE_BLANK_PENALTY, TOKEN_BONUS,
};
use crate::model::ModelDir;

/// Encoder frame hop (`ultra_stream::ort_r1::R1_SAMPLES_PER_ENC_FRAME`).
const SAMPLES_PER_ENC_FRAME: u64 = 640;
// Endpointer for `isosyll stream`: commit after 600 ms of trailing blank. Longer than the 300 ms of
// `ultra stream --commit-pass` so segments end at sentence pauses rather than mid-phrase (a 109 s
// check: 300 ms split "THE TOPPER" into "THE TOR"; 1000 ms ran segments into the 40 s window).
// Display policy only; the paper's measured modes are `transcribe` final and live.
const HANGOVER_MS: usize = 600;
const PREROLL_MS: usize = 300;

/// Output of [`Segmenter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SegEvent {
    /// Updated provisional text of the open segment.
    Partial(String),
    /// A committed (final) segment; never empty.
    Segment(String),
}

/// Internal actions; these are not transcript wire events.
#[derive(Debug)]
pub(crate) enum SegAction {
    Partial {
        id: u64,
        text: String,
        words: Vec<WordConfidence>,
        phones: String,
    },
    Phones {
        id: u64,
        phones: String,
    },
    Endpoint {
        id: u64,
        snapshot: CommitSnapshot,
    },
}

/// Synchronous live-endpointer + commit-pass segmenter (port of `LiveCommitAsrStream::push_pcm`).
pub struct Segmenter {
    sess: CommitPassSession,
    cfg: CommitConfig,
    ws: Workspace,
    hangover_samples: u64,
    preroll_keep: usize,
    last_tokens_len: usize,
    last_enc_frames: usize,
    last_hyp: String,
    last_phones: String,
    partial_emitted: bool,
    speech_armed: bool,
    trailing_blank: u64,
    next_id: u64,
    last_push_steps: usize,
    last_visual_range: Option<(u64, u64)>,
    sample_origin: u64,
}

impl Segmenter {
    pub fn new(dir: &ModelDir, threads: usize, rms_norm: bool) -> Result<Self, String> {
        let model = load_model(dir, false)?;
        let cfg = stream_commit_config(rms_norm);
        let live = live_engine(&model, &dir.live_lm(), threads, false, LIVE_BLANK_PENALTY)?;
        let lm = commit_lm(&dir.final_lm(), TOKEN_BONUS)?;
        let sess = CommitPassSession::with_stream_id(live, cfg, "isosyll", "isosyll-v4")
            .and_then(|s| s.with_commit_lm(Some(lm)))
            .map_err(e2s)?;
        let preroll = (PREROLL_MS * DEFAULT_SAMPLE_RATE).div_ceil(1000);
        Ok(Self {
            sess,
            cfg,
            ws: Workspace::default(),
            hangover_samples: ((HANGOVER_MS * DEFAULT_SAMPLE_RATE) as u64).div_ceil(1000),
            preroll_keep: (preroll + 8 * SAMPLES_PER_ENC_FRAME as usize).min(cfg.max_pcm_samples),
            last_tokens_len: 0,
            last_enc_frames: 0,
            last_hyp: String::new(),
            last_phones: String::new(),
            partial_emitted: false,
            speech_armed: false,
            trailing_blank: 0,
            next_id: 0,
            last_push_steps: 0,
            last_visual_range: None,
            sample_origin: 0,
        })
    }

    fn reset_tracking(&mut self) {
        self.last_tokens_len = 0;
        self.last_enc_frames = 0;
        self.speech_armed = false;
        self.partial_emitted = false;
        self.trailing_blank = 0;
        self.last_hyp.clear();
        self.last_phones.clear();
    }

    pub(crate) fn set_hangover_ms(&mut self, ms: u32) {
        let clamped = u64::from(ms.clamp(180, 1_500));
        self.hangover_samples = (clamped * DEFAULT_SAMPLE_RATE as u64).div_ceil(1000);
    }

    /// Actual retained PCM boundary, which diverges from logical segment start
    /// after idle trimming. Reading this watermark never copies audio or resets ASR.
    pub(crate) fn retained_start_sample(&self) -> u64 {
        self.sample_origin
            + self
                .sess
                .total_samples()
                .saturating_sub(self.sess.buffered_samples() as u64)
    }

    fn endpoint(&mut self, out: &mut Vec<SegAction>) -> Result<(), String> {
        let mut snap = self.sess.take_commit_snapshot().map_err(e2s)?;
        snap.start_sample += self.sample_origin;
        snap.end_sample += self.sample_origin;
        self.reset_tracking();
        out.push(SegAction::Endpoint {
            id: self.next_id,
            snapshot: snap,
        });
        self.next_id += 1;
        Ok(())
    }

    pub fn push(&mut self, pcm: &[i16]) -> Result<Vec<SegEvent>, String> {
        let actions = self.push_actions(pcm)?;
        self.resolve_actions(actions)
    }

    pub(crate) fn push_actions(&mut self, pcm: &[i16]) -> Result<Vec<SegAction>, String> {
        self.push_actions_tapped(pcm, None)
    }

    pub(crate) fn push_actions_tapped(
        &mut self,
        pcm: &[i16],
        tap: Option<ultra_engine::encoder::Tap<'_>>,
    ) -> Result<Vec<SegAction>, String> {
        let mut out = Vec::new();
        let steps = self.sess.accept_i16_live_tapped(pcm, tap).map_err(e2s)?;
        self.last_push_steps = steps;
        // Preserve the read-only range before endpoint/idle logic can reset the live stream.
        self.last_visual_range = self.sess.live_encoder_source_range().map(|(start, end)| {
            (
                self.sample_origin.saturating_add(start),
                self.sample_origin.saturating_add(end),
            )
        });
        if steps == 0 {
            return Ok(out);
        }
        let (cur_tok, cur_frames, _, _) = self.sess.live_progress();
        let delta_frames = cur_frames.saturating_sub(self.last_enc_frames);
        self.last_enc_frames = cur_frames;
        let prog = self.sess.last_decode_progress();
        if prog.has_activity() || cur_tok != self.last_tokens_len {
            self.last_tokens_len = cur_tok;
            self.speech_armed = true;
            self.trailing_blank = 0;
            let hyp = self.sess.provisional_text();
            let phones = if self.sess.phonemes_enabled() {
                self.sess.live_phones()
            } else {
                String::new()
            };
            if hyp != self.last_hyp {
                self.last_hyp.clone_from(&hyp);
                self.last_phones.clone_from(&phones);
                self.partial_emitted = true;
                let words = self.sess.live_word_confidences();
                out.push(SegAction::Partial {
                    id: self.next_id,
                    text: hyp,
                    words,
                    phones,
                });
            } else if phones != self.last_phones {
                self.last_phones.clone_from(&phones);
                out.push(SegAction::Phones {
                    id: self.next_id,
                    phones,
                });
            }
        } else if self.speech_armed && delta_frames > 0 {
            self.trailing_blank += delta_frames as u64 * SAMPLES_PER_ENC_FRAME;
            if self.trailing_blank >= self.hangover_samples {
                self.endpoint(&mut out)?;
            }
        } else if !self.speech_armed {
            let reset_live = cur_frames >= 100; // >= 4 s of pure silence
            self.sess.trim_idle_pcm(self.preroll_keep, reset_live);
            if reset_live {
                self.last_tokens_len = 0;
                self.last_enc_frames = 0;
            }
        }
        Ok(out)
    }

    /// Flush the open segment at end of input.
    pub fn finish(&mut self) -> Result<Vec<SegEvent>, String> {
        let actions = self.finish_actions()?;
        self.resolve_actions(actions)
    }

    pub(crate) fn finish_actions(&mut self) -> Result<Vec<SegAction>, String> {
        let mut out = Vec::new();
        let (s0, s1) = self.sess.segment_sample_range();
        if s1 > s0 {
            self.endpoint(&mut out)?;
        }
        Ok(out)
    }

    fn resolve_actions(&mut self, actions: Vec<SegAction>) -> Result<Vec<SegEvent>, String> {
        let mut out = Vec::new();
        for action in actions {
            match action {
                SegAction::Partial { text, .. } => out.push(SegEvent::Partial(text)),
                SegAction::Phones { .. } => {}
                SegAction::Endpoint { snapshot, .. } => {
                    let text = if snapshot.pcm_truncated {
                        snapshot.provisional
                    } else {
                        run_commit_pcm(
                            self.sess.commit_engine(),
                            self.cfg,
                            &snapshot.pcm,
                            &mut self.ws,
                        )
                        .map_err(e2s)?
                        .0
                    };
                    let text = text.trim();
                    if !text.is_empty() {
                        out.push(SegEvent::Segment(text.to_owned()));
                    }
                }
            }
        }
        Ok(out)
    }

    /// A separate helper pool is required when live and final inference overlap.
    pub(crate) fn refiner(&self, threads: usize) -> (Engine, CommitConfig) {
        (
            self.sess.commit_engine().clone().with_gemm_threads(threads),
            self.cfg,
        )
    }

    pub(crate) fn endpoint_remaining_ms(&self) -> Option<u64> {
        self.speech_armed.then(|| {
            self.hangover_samples.saturating_sub(self.trailing_blank) * 1000
                / DEFAULT_SAMPLE_RATE as u64
        })
    }
    pub(crate) fn current_id(&self) -> u64 {
        self.next_id
    }
    pub(crate) fn open_range(&self) -> (u64, u64) {
        let (start, end) = self.sess.segment_sample_range();
        (self.sample_origin + start, self.sample_origin + end)
    }

    /// Start a selected PCM epoch without reloading weights or reusing segment IDs.
    /// The router only calls this after the model endpointer is no longer armed.
    pub(crate) fn begin_epoch_at(&mut self, source_sample: u64) -> Result<(), String> {
        if self.speech_armed {
            return Err("cannot reset a speech-armed segmenter".into());
        }
        self.sess.reset_all();
        self.reset_tracking();
        self.last_push_steps = 0;
        self.last_visual_range = None;
        self.sample_origin = source_sample;
        Ok(())
    }

    /// Discard an interrupted open utterance at a hardware disconnect boundary
    /// and begin a fresh epoch without reloading weights or reusing segment IDs.
    /// Returns the interrupted segment ID only when a partial was emitted for it.
    pub(crate) fn abort_open_epoch_at(&mut self, source_sample: u64) -> Option<u64> {
        let interrupted = self.partial_emitted.then(|| {
            let id = self.next_id;
            self.next_id += 1;
            id
        });
        self.sess.reset_all();
        self.reset_tracking();
        self.last_push_steps = 0;
        self.last_visual_range = None;
        self.sample_origin = source_sample;
        interrupted
    }

    pub(crate) fn speech_armed(&self) -> bool {
        self.speech_armed
    }

    pub(crate) fn model_activity(&self) -> bool {
        self.sess.last_decode_progress().has_activity()
    }

    pub(crate) fn last_push_steps(&self) -> usize {
        self.last_push_steps
    }

    pub(crate) fn set_profiling(&mut self, on: bool) {
        self.sess.set_profiling(on);
    }

    pub(crate) fn set_token_confidence(&mut self, on: bool) {
        self.sess.set_token_confidence(on);
    }

    pub(crate) fn set_phonemes_enabled(&mut self, on: bool) {
        self.sess.set_phonemes_enabled(on);
        if !on {
            self.last_phones.clear();
        }
    }

    pub(crate) fn set_attention_tap(&mut self, target_layer: Option<usize>) {
        self.sess.set_attention_tap(target_layer);
    }

    pub(crate) fn take_attention_snapshot(
        &mut self,
    ) -> Option<ultra_engine::telemetry::AttentionSnapshot> {
        self.sess.take_attention_snapshot()
    }

    pub(crate) fn live_profile(&self) -> ultra_engine::telemetry::PhaseProfile {
        self.sess.live_profile()
    }

    pub(crate) fn live_mel_rows(&self) -> &[[f32; ultra_frontend::MEL_BINS]] {
        self.sess.live_mel_rows()
    }

    /// Absolute source-sample center of the first fresh 25 ms mel window.
    pub(crate) fn live_mel_center_start_sample(&self) -> Option<u64> {
        self.sess
            .live_mel_center_start_sample()
            .map(|center| self.sample_origin.saturating_add(center))
    }

    /// Nominal source-clock encoder frame range, preserved across endpoint/idle resets.
    pub(crate) fn last_visual_source_range(&self) -> Option<(u64, u64)> {
        self.last_visual_range
    }

    pub(crate) fn live_kv_occupancy(&self) -> ultra_engine::telemetry::KvOccupancy {
        self.sess.live_kv_occupancy()
    }

    pub(crate) fn live_beam_snapshot(
        &self,
        max_hyps: usize,
    ) -> ultra_engine::telemetry::BeamSnapshot {
        self.sess.live_beam_snapshot(max_hyps)
    }

    pub(crate) fn live_beam_text_candidates(&self, max_hyps: usize) -> Vec<(String, f32)> {
        self.sess
            .live_beam_snapshot(max_hyps)
            .candidates
            .into_iter()
            .map(|c| (c.text, c.score))
            .collect()
    }

    pub(crate) fn arch_summary(&self) -> ultra_engine::telemetry::ArchSummary {
        self.sess.arch_summary()
    }
}

#[cfg(test)]
#[path = "stream_tests.rs"]
mod tests;
