//! Language model configuration (`LmConfig`), context (`LmCtx`), and packed trie levels.

use super::bitvec::BitVec;
use super::MAX_ORDER;
use crate::EngineError;

/// Shallow-fusion + LODR hyperparameters (`train.lm_fusion` parity).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LmConfig {
    /// Weight on external token n-gram log-probability (`λ1`, natural log).
    pub lm_weight: f32,
    /// Weight subtracted for internal/LODR bigram log-probability (`λ2`, natural log).
    pub lodr_weight: f32,
    /// Penalty subtracted from the blank log-probability at every frame (`>= 0.0`).
    pub blank_penalty: f32,
}

impl LmConfig {
    pub fn validate(&self) -> Result<(), EngineError> {
        for (name, val) in [
            ("lm_weight", self.lm_weight),
            ("lodr_weight", self.lodr_weight),
            ("blank_penalty", self.blank_penalty),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(EngineError::Format(format!(
                    "{name} must be finite and >= 0 (got {val})"
                )));
            }
        }
        Ok(())
    }
}

/// Precomputed per-hypothesis LM context (cached on each [`crate::beam::Hyp`], updated only when
/// a non-blank token is emitted).
#[derive(Debug, Clone, Copy, Default)]
pub struct LmCtx {
    /// Context tokens in reverse chronological order: `rev[0]` is newest (`w_t` or `<s>`).
    pub rev: [u16; MAX_ORDER],
    /// Number of valid context tokens in `rev[..len]` (`0..=order-1`).
    pub len: u8,
    /// Cumulative backoff weight added when a candidate matches up to length `m` (`1..=len+1`).
    pub bow_sum: [f32; MAX_ORDER + 1],
    /// Previous token index into the dense LODR bigram table (`0..=vocab`, `vocab` = `<s>`).
    pub lodr_prev: u16,
    /// Airtight upper bound on `lm_logp(ctx, k)` for any `k` (exact branch-and-bound pruning).
    pub max_logp_ub: f32,
}

#[derive(Debug, Clone)]
pub(crate) enum LevelVals {
    Q8 {
        prob_lut: Box<[f32; 256]>,
        bow_lut: Box<[f32; 256]>,
        q_prob: Vec<u8>,
        q_bow: Vec<u8>,
    },
    F32 {
        prob: Vec<f32>,
        bow: Vec<f32>,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct TrieLevel {
    pub(in crate::lm) tok: BitVec,
    pub(in crate::lm) vals: LevelVals,
    pub(in crate::lm) child_off: BitVec,
}

impl TrieLevel {
    pub(crate) fn len(&self) -> usize {
        self.tok.len()
    }

    #[inline]
    pub(crate) fn prob(&self, idx: usize) -> f32 {
        match &self.vals {
            LevelVals::Q8 {
                prob_lut, q_prob, ..
            } => prob_lut[usize::from(q_prob[idx])],
            LevelVals::F32 { prob, .. } => prob[idx],
        }
    }

    #[inline]
    pub(crate) fn bow(&self, idx: usize) -> f32 {
        match &self.vals {
            LevelVals::Q8 { bow_lut, q_bow, .. } => {
                if q_bow.is_empty() {
                    0.0
                } else {
                    bow_lut[usize::from(q_bow[idx])]
                }
            }
            LevelVals::F32 { bow, .. } => {
                if bow.is_empty() {
                    0.0
                } else {
                    bow[idx]
                }
            }
        }
    }

    #[inline]
    pub(crate) fn find_child(&self, lo: usize, hi: usize, target: u16) -> Option<usize> {
        self.tok.find_sorted_u16(lo, hi, target)
    }

    #[inline]
    pub(crate) fn child_range(&self, idx: usize) -> (usize, usize) {
        (
            self.child_off.get_u32(idx) as usize,
            self.child_off.get_u32(idx + 1) as usize,
        )
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        let vals_bytes = match &self.vals {
            LevelVals::Q8 { q_prob, q_bow, .. } => 2048 + q_prob.len() + q_bow.len(),
            LevelVals::F32 { prob, bow } => (prob.len() + bow.len()) * 4,
        };
        self.tok.memory_bytes() + self.child_off.memory_bytes() + vals_bytes
    }
}
