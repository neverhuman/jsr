//! Streaming state (`EngineStream`), workspace buffers (`Workspace`), and commit projection cache.

use ultra_frontend::{TrainerLogMel, MEL_BINS};
use ultra_gp::FeatureRing;

use crate::decoder::{DecState, DecWorkspace};
use crate::encoder::{EncState, EncWorkspace};
use crate::EngineError;

/// Per-stream decode progression signal recorded on each [`Engine::decode`] step (`F07`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeProgress {
    /// Number of encoder frames advanced in this step.
    pub frames_advanced: usize,
    /// `true` iff `tokens.len() > prev_tokens.len()`.
    pub emitted_new_tokens: bool,
    /// `true` iff the top token sequence changed (growth, equal-length substitution, or contraction).
    pub hypothesis_changed: bool,
    /// `true` iff any active hypothesis emitted a non-blank symbol during this step.
    pub non_blank_step: bool,
}

impl DecodeProgress {
    /// Returns `true` when the step showed genuine hypothesis or non-blank emission activity.
    #[inline]
    pub fn has_activity(self) -> bool {
        self.emitted_new_tokens || self.hypothesis_changed || self.non_blank_step
    }

    /// Accumulate progression across multiple consecutive decode steps.
    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.frames_advanced += other.frames_advanced;
        self.emitted_new_tokens |= other.emitted_new_tokens;
        self.hypothesis_changed |= other.hypothesis_changed;
        self.non_blank_step |= other.non_blank_step;
    }
}

/// One utterance/stream: frontend, feature ring, encoder caches and decoder state.
#[derive(Debug, Clone)]
pub struct EngineStream {
    pub(crate) mel: TrainerLogMel,
    pub(crate) rows: Vec<[f32; MEL_BINS]>,
    pub(crate) ring: FeatureRing,
    pub(crate) replay_rows: Vec<[f32; MEL_BINS]>,
    pub(crate) replay_base: usize,
    pub(crate) replay_cap: usize,
    pub(crate) tail_pad_samples: usize,
    pub(crate) finished: bool,
    /// Set when a chunk step failed after this stream's features or state were consumed;
    /// the stream is terminal (a retry could silently skip audio).
    pub(crate) failed: bool,
    pub(crate) blank_frames: usize,
    pub(crate) reset_armed: bool,
    pub(crate) endpoint_resets: u64,
    pub(crate) last_progress: DecodeProgress,
    pub enc: EncState,
    pub dec: DecState,
}

impl EngineStream {
    pub(super) fn open(&self) -> Result<(), EngineError> {
        if self.failed {
            return Err(EngineError::Lifecycle(
                "stream failed in an earlier chunk".into(),
            ));
        }
        if self.finished {
            return Err(EngineError::Lifecycle("audio after input_finished".into()));
        }
        Ok(())
    }

    pub(super) fn push_replay(&mut self, rows: &[[f32; MEL_BINS]]) {
        if self.replay_cap == 0 || rows.is_empty() {
            return;
        }
        self.replay_rows.extend_from_slice(rows);
        if self.replay_rows.len() > self.replay_cap {
            let drop_n = self.replay_rows.len() - self.replay_cap;
            self.replay_rows.drain(..drop_n);
            self.replay_base += drop_n;
        }
    }

    pub(super) fn extract_replay_chunk_into(&self, t0: usize, n: usize, dst: &mut [f32]) {
        dst.fill(0.0);
        let lo: isize = 4 * (t0 as isize) - 6;
        let hi: isize = 4 * ((t0 + n) as isize) - 4;
        let a = lo.max(self.replay_base as isize);
        if a <= hi {
            let dst_start = (a - lo) as usize;
            let src_start = (a as usize) - self.replay_base;
            let count =
                ((hi - a) as usize + 1).min(self.replay_rows.len().saturating_sub(src_start));
            for r in 0..count {
                let d_off = (dst_start + r) * MEL_BINS;
                dst[d_off..d_off + MEL_BINS].copy_from_slice(&self.replay_rows[src_start + r]);
            }
        }
    }

    pub fn accept_i16(&mut self, pcm: &[i16]) -> Result<(), EngineError> {
        self.open()?;
        self.rows.clear();
        self.mel.push_i16_into(pcm, &mut self.rows);
        self.ring.push_rows(&self.rows);
        if self.replay_cap > 0 && !self.rows.is_empty() {
            self.replay_rows.extend_from_slice(&self.rows);
            if self.replay_rows.len() > self.replay_cap {
                let drop_n = self.replay_rows.len() - self.replay_cap;
                self.replay_rows.drain(..drop_n);
                self.replay_base += drop_n;
            }
        }
        Ok(())
    }

    /// Read-only view of the most recently extracted 80-bin post-CMVN `TrainerLogMel` rows.
    pub fn last_mel_rows(&self) -> &[[f32; MEL_BINS]] {
        &self.rows
    }

    /// Read-only snapshot of encoder KV-cache occupancy across 25 Hz and optional 12.5 Hz groups.
    pub fn kv_occupancy(&self) -> crate::telemetry::KvOccupancy {
        let (mid_kv_len, mid_capacity) = self
            .enc
            .gmid
            .as_ref()
            .map_or((0, 0), |g| (g.kv_len, g.left));
        crate::telemetry::KvOccupancy {
            kv_len: self.enc.kv_len,
            capacity: self.enc.left(),
            kv_int8: self.enc.kv_int8,
            encoder_frame: self.enc.t,
            mid_kv_len,
            mid_capacity,
        }
    }

    pub fn accept_f32(&mut self, samples: &[f32]) -> Result<(), EngineError> {
        self.open()?;
        self.rows.clear();
        self.mel.push_f32_into(samples, &mut self.rows);
        self.ring.push_rows(&self.rows);
        if self.replay_cap > 0 && !self.rows.is_empty() {
            self.replay_rows.extend_from_slice(&self.rows);
            if self.replay_rows.len() > self.replay_cap {
                let drop_n = self.replay_rows.len() - self.replay_cap;
                self.replay_rows.drain(..drop_n);
                self.replay_base += drop_n;
            }
        }
        Ok(())
    }

    /// Feed already-normalised feature rows directly (parity tests bypass the frontend).
    pub fn accept_features(&mut self, rows: &[[f32; MEL_BINS]]) -> Result<(), EngineError> {
        self.open()?;
        self.ring.push_rows(rows);
        self.push_replay(rows);
        Ok(())
    }

    pub fn is_failed(&self) -> bool {
        self.failed
    }

    pub fn input_finished(&mut self) {
        if !self.finished && !self.failed && self.tail_pad_samples > 0 {
            let pad = vec![0i16; self.tail_pad_samples];
            self.rows.clear();
            self.mel.push_i16_into(&pad, &mut self.rows);
            self.ring.push_rows(&self.rows);
            if self.replay_cap > 0 && !self.rows.is_empty() {
                self.replay_rows.extend_from_slice(&self.rows);
                if self.replay_rows.len() > self.replay_cap {
                    let drop_n = self.replay_rows.len() - self.replay_cap;
                    self.replay_rows.drain(..drop_n);
                    self.replay_base += drop_n;
                }
            }
        }
        self.finished = true;
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    pub fn n_feat(&self) -> usize {
        self.ring.n_feat()
    }

    pub fn tokens(&self) -> &[u32] {
        &self.dec.tokens
    }

    pub fn forced_advances(&self) -> u64 {
        self.dec.forced
    }

    pub fn endpoint_resets(&self) -> u64 {
        self.endpoint_resets
    }

    pub fn last_progress(&self) -> DecodeProgress {
        self.last_progress
    }
}

/// Joiner-projected encoder rows of one commit segment, with the frame count of each decode step.
#[derive(Debug, Default)]
pub(crate) struct CommitProjection {
    pub(crate) frames: Vec<f32>,
    pub(crate) steps: Vec<usize>,
}

/// Per-worker scratch. Tensor buffers are reused (grown on demand, never shrunk); each
/// `decode` call still allocates a few small O(streams) index/reference vectors.
#[derive(Debug, Default)]
pub struct Workspace {
    pub(crate) enc: EncWorkspace,
    pub(crate) dec: DecWorkspace,
    pub(crate) feats: Vec<f32>,
    pub(crate) enc_out: Vec<f32>,
    pub(crate) ready: Vec<(usize, usize)>,
    pub(crate) ns: Vec<usize>,
    pub(crate) prev_tok_lens: Vec<usize>,
    pub(crate) hyp_changed: Vec<bool>,
}

impl Workspace {
    /// Turn per-phase accounting on or off (and reset it).
    pub fn set_profiling(&mut self, on: bool) {
        self.enc.q.prof = crate::prof::Prof {
            on,
            ..Default::default()
        };
        self.dec.q.prof = crate::prof::Prof {
            on,
            ..Default::default()
        };
    }

    /// Enable or disable zero-cost-when-None single-layer RoPE attention capture.
    pub fn set_attention_tap(&mut self, target_layer: Option<usize>) {
        self.enc.attn_tap = target_layer.map(crate::telemetry::AttentionTap::new);
    }

    /// Take the most recently captured single-layer attention snapshot, if any.
    pub fn take_attention_snapshot(&mut self) -> Option<crate::telemetry::AttentionSnapshot> {
        self.enc.attn_tap.as_mut().and_then(|t| t.captured.take())
    }

    /// `(encoder, decoder)` phase accounting since the last reset.
    pub fn profile(&self) -> (crate::prof::Prof, crate::prof::Prof) {
        (self.enc.q.prof.clone(), self.dec.q.prof.clone())
    }
}
