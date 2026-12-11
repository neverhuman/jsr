//! Pure-Rust token n-gram language model with LODR bigram subtraction for frame-synchronous
//! RNN-T beam search (`ultra.lm-ngram/v2`, backward-compatible with `v1`).
//!
//! - **Bit-packed reverse-context SoA CSR trie:** sorted `tok` keys packed at exact
//!   `ceil(log2(vocab + 1))` bits (9 bits for BPE-500 → 1.125 B/node, 2.125 B/leaf with 8-bit
//!   quantile LUT) and bit-packed CSR `child_off` pointers.
//! - **Single-walk hypothesis backoff cache:** each hypothesis computes `bow_sum[1..=order]`
//!   once per token emission; scoring any candidate token `k` needs one reverse-trie walk plus
//!   one addition.
//! - **Dense `f32` LODR bigram table:** `(vocab + 1) x vocab` (~1.0 MB for `vocab = 501`),
//!   exact unquantized natural-log bigram scores including `<s>`, O(1) L2 load.
//! - **Zero C++ FFI, 100% safe Rust, bit-exact across x86 and ARM.**

mod arpa;
mod bitvec;
pub mod context_bias;
pub mod ffnn;
mod ffnn_io;
pub mod ilme;
mod io;
pub mod tf_rescore;
mod tf_rescore_io;
mod tf_rescore_trie;
pub mod traits;

pub use context_bias::ContextBiasTrie;
pub use ffnn::{FfnnActivation, FfnnLm};
pub use ilme::{IlmeArtifact, StatelessIlme, ILME_SCHEMA};
pub use tf_rescore::{
    TfConfig, TfDirection, TfRescorer, TfScore, TfWorkspace, TF_MAGIC, TF_VERSION,
};
pub use traits::TokenLm;

use std::path::Path;

use crate::EngineError;

/// Maximum supported n-gram order (`1..=8`).
pub const MAX_ORDER: usize = 8;

mod trie;
pub(crate) use trie::{LevelVals, TrieLevel};
pub use trie::{LmConfig, LmCtx};

/// Pure-Rust token n-gram LM + optional dense LODR bigram table (`ultra.lm-ngram/v1`).
#[derive(Debug, Clone)]
pub struct NgramLm {
    pub vocab: usize,
    pub order: usize,
    pub quantized: bool,
    pub has_eos: bool,
    pub(super) uni_prob: Vec<f32>,
    pub(super) uni_bow: Vec<f32>,
    pub(super) seen: Vec<bool>,
    pub(super) uni_child_off: Vec<u32>,
    pub(super) levels: Vec<TrieLevel>,
    pub(super) lodr_bigram: Vec<f32>,
    /// Per-`lodr_prev` minimum over `lodr_bigram[prev * vocab .. (prev + 1) * vocab]`, used as an
    /// airtight O(1) upper bound on `-lodr_weight * lodr_logp(ctx, k)` for exact branch-and-bound.
    pub(super) lodr_row_min: Vec<f32>,
    pub(super) max_lm_logp: f32,
    pub(super) source_path: Option<String>,
    pub(super) lodr_source_path: Option<String>,
    pub(super) file_sha256: Option<String>,
}

pub(super) fn compute_lodr_row_min(lodr_bigram: &[f32], vocab: usize) -> Vec<f32> {
    if lodr_bigram.is_empty() || vocab == 0 {
        return Vec::new();
    }
    let rows = lodr_bigram.len() / vocab;
    let mut mins = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut mn = f32::INFINITY;
        for &v in &lodr_bigram[r * vocab..(r + 1) * vocab] {
            if v < mn {
                mn = v;
            }
        }
        mins.push(if mn.is_finite() { mn } else { 0.0 });
    }
    mins
}

impl NgramLm {
    #[inline]
    pub fn max_lm_logp(&self) -> f32 {
        self.max_lm_logp
    }

    #[inline]
    pub fn has_lodr(&self) -> bool {
        !self.lodr_bigram.is_empty()
    }

    #[inline]
    pub fn has_eos(&self) -> bool {
        self.has_eos
    }

    /// Source file path recorded when loaded from disk (`.ulm` or ARPA).
    pub fn source_path(&self) -> Option<&str> {
        self.source_path.as_deref()
    }

    /// Separate LODR ARPA source path when constructed from separate ARPA files.
    pub fn lodr_source_path(&self) -> Option<&str> {
        self.lodr_source_path.as_deref()
    }

    /// Deterministic lowercase hex SHA-256 identifying this LM: exact `.ulm` file digest when
    /// loaded from disk, or canonical digest of the in-memory trie tables otherwise.
    pub fn lm_sha256(&self) -> String {
        use sha2::{Digest, Sha256};
        if let Some(hex) = &self.file_sha256 {
            return hex.clone();
        }
        let mut h = Sha256::new();
        h.update((self.vocab as u32).to_le_bytes());
        h.update((self.order as u32).to_le_bytes());
        h.update([u8::from(self.quantized), u8::from(self.has_eos)]);
        for &v in &self.uni_prob {
            h.update(v.to_le_bytes());
        }
        for &v in &self.uni_bow {
            h.update(v.to_le_bytes());
        }
        for lv in &self.levels {
            h.update((lv.len() as u32).to_le_bytes());
            match &lv.vals {
                LevelVals::Q8 {
                    prob_lut,
                    bow_lut,
                    q_prob,
                    q_bow,
                } => {
                    for &v in prob_lut.iter() {
                        h.update(v.to_le_bytes());
                    }
                    for &v in bow_lut.iter() {
                        h.update(v.to_le_bytes());
                    }
                    h.update(q_prob);
                    h.update(q_bow);
                }
                LevelVals::F32 { prob, bow } => {
                    for &v in prob {
                        h.update(v.to_le_bytes());
                    }
                    for &v in bow {
                        h.update(v.to_le_bytes());
                    }
                }
            }
        }
        for &v in &self.lodr_bigram {
            h.update(v.to_le_bytes());
        }
        format!("{:x}", h.finalize())
    }

    /// Deterministic lowercase hex SHA-256 of the dense LODR bigram table (`None` if absent).
    pub fn lodr_sha256(&self) -> Option<String> {
        use sha2::{Digest, Sha256};
        if self.lodr_bigram.is_empty() {
            return None;
        }
        let mut h = Sha256::new();
        h.update((self.vocab as u32).to_le_bytes());
        for &v in &self.lodr_bigram {
            h.update(v.to_le_bytes());
        }
        Some(format!("{:x}", h.finalize()))
    }

    #[inline]
    pub fn bos_id(&self) -> u16 {
        self.vocab as u16
    }

    #[inline]
    pub fn eos_id(&self) -> Option<u16> {
        self.has_eos.then_some((self.vocab + 1) as u16)
    }

    pub fn memory_bytes(&self) -> usize {
        let mut total = self.uni_prob.len() * 4
            + self.uni_bow.len() * 4
            + self.seen.len()
            + self.uni_child_off.len() * 4
            + self.lodr_bigram.len() * 4;
        for lv in &self.levels {
            total += lv.memory_bytes();
        }
        total
    }

    #[inline]
    fn map_tok(&self, tok: usize) -> u16 {
        if tok < self.seen.len() && self.seen[tok] {
            tok as u16
        } else {
            0
        }
    }

    /// Compute context + cumulative backoff sums for `tokens` (KenLM `BeginSentence` semantics).
    pub fn ctx_state(&self, tokens: &[u32]) -> LmCtx {
        let mut ctx = LmCtx::default();
        let bos = self.bos_id();
        ctx.lodr_prev = tokens.last().map_or(bos, |&t| {
            let tu = t as usize;
            if tu < self.vocab {
                tu as u16
            } else {
                0
            }
        });
        let max_ctx = self.order.saturating_sub(1);
        if max_ctx == 0 {
            ctx.max_logp_ub = self.max_lm_logp;
            return ctx;
        }
        let mut len = 0usize;
        for &t in tokens.iter().rev().take(max_ctx) {
            ctx.rev[len] = self.map_tok(t as usize);
            len += 1;
        }
        if len < max_ctx {
            ctx.rev[len] = bos;
            len += 1;
        }
        ctx.len = len as u8;

        let mut bows = [0.0f32; MAX_ORDER];
        let first = usize::from(ctx.rev[0]);
        bows[0] = self.uni_bow[first];
        if len > 1 && !self.levels.is_empty() {
            let mut lo = self.uni_child_off[first] as usize;
            let mut hi = self.uni_child_off[first + 1] as usize;
            for (step, slot) in bows.iter_mut().enumerate().take(len).skip(1) {
                let lv = &self.levels[step - 1];
                if let Some(idx) = lv.find_child(lo, hi, ctx.rev[step]) {
                    *slot = lv.bow(idx);
                    if step + 1 < len && step < self.levels.len() {
                        (lo, hi) = lv.child_range(idx);
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        ctx.bow_sum[len + 1] = 0.0;
        let mut max_bow = 0.0f32;
        for m in (1..=len).rev() {
            ctx.bow_sum[m] = ctx.bow_sum[m + 1] + bows[m - 1];
            max_bow = max_bow.max(ctx.bow_sum[m]);
        }
        ctx.max_logp_ub = max_bow + self.max_lm_logp;
        ctx
    }

    #[inline]
    pub fn lodr_logp(&self, ctx: &LmCtx, tok: usize) -> f32 {
        if self.lodr_bigram.is_empty() {
            return 0.0;
        }
        let k = if tok < self.vocab { tok } else { 0 };
        self.lodr_bigram[usize::from(ctx.lodr_prev) * self.vocab + k]
    }

    /// Dense LODR bigram row for `ctx.lodr_prev` (length `vocab`, or empty when LODR is absent).
    #[inline]
    pub fn lodr_row(&self, ctx: &LmCtx) -> &[f32] {
        if self.lodr_bigram.is_empty() {
            return &[];
        }
        let start = usize::from(ctx.lodr_prev) * self.vocab;
        &self.lodr_bigram[start..start + self.vocab]
    }

    /// Exact minimum of `lodr_logp(ctx, k)` over all `k` (`0.0` when LODR is absent).
    #[inline]
    pub fn lodr_row_min(&self, ctx: &LmCtx) -> f32 {
        if self.lodr_row_min.is_empty() {
            return 0.0;
        }
        self.lodr_row_min[usize::from(ctx.lodr_prev)]
    }

    #[inline]
    fn lookup_logp(&self, ctx: &LmCtx, k: usize) -> f32 {
        let mut best_prob = self.uni_prob[k];
        let mut matched = 1usize;
        let clen = usize::from(ctx.len);
        if clen > 0 && !self.levels.is_empty() {
            let mut lo = self.uni_child_off[k] as usize;
            let mut hi = self.uni_child_off[k + 1] as usize;
            for step in 0..clen {
                let lv = &self.levels[step];
                if let Some(idx) = lv.find_child(lo, hi, ctx.rev[step]) {
                    best_prob = lv.prob(idx);
                    matched = step + 2;
                    if step + 1 < clen && step + 1 < self.levels.len() {
                        (lo, hi) = lv.child_range(idx);
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        ctx.bow_sum[matched] + best_prob
    }

    #[inline]
    pub fn lm_logp(&self, ctx: &LmCtx, tok: usize) -> f32 {
        let k = usize::from(self.map_tok(tok));
        self.lookup_logp(ctx, k)
    }

    /// Natural-log end-of-sentence probability `ln P(</s> | ctx)` (`0.0` if `!self.has_eos`).
    #[inline]
    pub fn eos_logp(&self, ctx: &LmCtx) -> f32 {
        if !self.has_eos {
            return 0.0;
        }
        self.lookup_logp(ctx, self.vocab + 1)
    }

    /// Natural-log end-of-sentence probability `ln P(</s> | history)` (`0.0` if `!self.has_eos`).
    #[inline]
    pub fn score_eos(&self, history: &[u32]) -> f32 {
        if !self.has_eos {
            return 0.0;
        }
        let ctx = self.ctx_state(history);
        self.eos_logp(&ctx)
    }

    /// Select the highest-scoring hypothesis index after adding `eos_weight * score_eos(tokens)`.
    pub fn select_best_with_eos(&self, hyps: &[(&[u32], f32)], eos_weight: f32) -> Option<usize> {
        if hyps.is_empty() {
            return None;
        }
        let mut best_idx = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (i, &(toks, score)) in hyps.iter().enumerate() {
            let s = if self.has_eos && eos_weight != 0.0 {
                score + eos_weight * self.score_eos(toks)
            } else {
                score
            };
            if s > best_score {
                best_score = s;
                best_idx = i;
            }
        }
        Some(best_idx)
    }

    pub fn from_arpa_str(
        lm_arpa: &str,
        lodr_arpa: Option<&str>,
        vocab: usize,
        quantize_bits8: bool,
    ) -> Result<Self, EngineError> {
        arpa::from_arpa_str_with_eos(lm_arpa, lodr_arpa, vocab, quantize_bits8, false)
    }

    pub fn from_arpa_str_with_eos(
        lm_arpa: &str,
        lodr_arpa: Option<&str>,
        vocab: usize,
        quantize_bits8: bool,
        include_eos: bool,
    ) -> Result<Self, EngineError> {
        arpa::from_arpa_str_with_eos(lm_arpa, lodr_arpa, vocab, quantize_bits8, include_eos)
    }

    pub fn from_arpa_files(
        lm_path: &Path,
        lodr_path: Option<&Path>,
        vocab: usize,
        quantize_bits8: bool,
    ) -> Result<Self, EngineError> {
        arpa::from_arpa_files_with_eos(lm_path, lodr_path, vocab, quantize_bits8, false)
    }

    pub fn from_arpa_files_with_eos(
        lm_path: &Path,
        lodr_path: Option<&Path>,
        vocab: usize,
        quantize_bits8: bool,
        include_eos: bool,
    ) -> Result<Self, EngineError> {
        arpa::from_arpa_files_with_eos(lm_path, lodr_path, vocab, quantize_bits8, include_eos)
    }

    pub fn save(&self, path: &Path) -> Result<(), EngineError> {
        io::save(self, path)
    }

    /// Save in legacy `ultra.lm-ngram/v1` unpacked format (for backward-compatibility tests).
    pub fn save_v1(&self, path: &Path) -> Result<(), EngineError> {
        io::save_v1(self, path)
    }

    pub fn load(path: &Path) -> Result<Self, EngineError> {
        io::load(path)
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
