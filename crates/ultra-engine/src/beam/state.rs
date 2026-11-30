//! Beam hypothesis state (`Hyp`, `BeamState`, `Cand`) and hypothesis expansion helpers.

use std::sync::Arc;

use super::beam_chunk_with_lm;
use super::score::merge_hyp;
use crate::decoder::DecWorkspace;
use crate::encoder::Precision;
use crate::kernels::Isa;
use crate::model::Model;
use crate::EngineError;

/// One hypothesis: its token sequence, f32 log-probability, and cached predictor output for
/// its context (valid when `dec_ok`). `dec` is `Arc`-shared so blank continuations and
/// hypotheses sharing the same predictor context avoid copying `joiner` floats.
#[derive(Debug, Clone)]
pub struct Hyp {
    pub tokens: Vec<u32>,
    /// Index in `tokens` where the current predictor/LM context begins (advanced on
    /// [`BeamState::reset_context`] so previously emitted tokens remain preserved while
    /// predictor and LM context reset to the configured start tokens and BOS).
    pub ctx_start: usize,
    pub score: f32,
    pub(crate) dec: Arc<Vec<f32>>,
    pub(crate) dec_ok: bool,
    pub(crate) lm_ctx: Option<crate::lm::LmCtx>,
}

/// Per-stream beam state.
#[derive(Debug, Clone)]
pub struct BeamState {
    pub hyps: Vec<Hyp>,
    /// `true` iff any active hypothesis emitted a non-blank symbol during the last beam chunk.
    pub last_non_blank_step: bool,
}

impl BeamState {
    pub fn new(m: &Model) -> Self {
        Self {
            hyps: vec![Hyp {
                tokens: Vec::new(),
                ctx_start: 0,
                score: 0.0,
                dec: Arc::new(vec![0.0; m.arch.joiner]),
                dec_ok: false,
                lm_ctx: None,
            }],
            last_non_blank_step: false,
        }
    }

    /// The best hypothesis (first of equal maxima in insertion order).
    pub(crate) fn best_hyp(&self) -> &Hyp {
        let mut b = 0;
        for (i, h) in self.hyps.iter().enumerate() {
            if h.score > self.hyps[b].score {
                b = i;
            }
        }
        &self.hyps[b]
    }

    /// The best hypothesis' tokens (first of equal maxima in insertion order).
    pub fn best(&self) -> &[u32] {
        &self.best_hyp().tokens
    }

    pub(crate) fn shared_prefix(&self) -> &[u32] {
        let first = &self.hyps[0].tokens;
        let common = self.hyps[1..].iter().fold(first.len(), |len, hyp| {
            first[..len]
                .iter()
                .zip(&hyp.tokens)
                .take_while(|(a, b)| a == b)
                .count()
        });
        &first[..common]
    }

    /// Collapse the beam to a single hypothesis at the start of a fresh utterance segment,
    /// preserving previously emitted tokens while resetting predictor and LM context cleanly.
    pub fn reset_context(&mut self, m: &Model) {
        let best_tokens = self.best().to_vec();
        let ctx_start = best_tokens.len();
        self.hyps.clear();
        self.hyps.push(Hyp {
            tokens: best_tokens,
            ctx_start,
            score: 0.0,
            dec: Arc::new(vec![0.0; m.arch.joiner]),
            dec_ok: false,
            lm_ctx: None,
        });
    }
}

/// A candidate: (score, hypothesis index, token).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Cand {
    pub(super) score: f32,
    pub(super) h: usize,
    pub(super) k: usize,
}

#[inline]
pub(super) fn fill_joiner_hid(ev: &[f32], dec: &[f32], dst: &mut [f32]) {
    for ((o, &a), &b) in dst.iter_mut().zip(ev).zip(dec) {
        *o = (a + b).tanh();
    }
}

/// Apply `ws.beam_cands` into `st.hyps` for `max_sym == 1`, moving the parent's `tokens` vector
/// on its final consumer instead of cloning.
pub(super) fn expand_hyps_single(
    st: &mut BeamState,
    blank: usize,
    nh: usize,
    ws: &mut DecWorkspace,
) {
    ws.beam_refcounts.clear();
    ws.beam_refcounts.resize(nh, 0);
    for c in &ws.beam_cands {
        ws.beam_refcounts[c.h] += 1;
    }
    ws.beam_old_hyps.clear();
    ws.beam_old_hyps.extend(st.hyps.drain(..).map(Some));
    ws.beam_scratch_hyps.clear();
    for c in &ws.beam_cands {
        let rem = ws.beam_refcounts[c.h];
        ws.beam_refcounts[c.h] = rem - 1;
        let hy = if rem == 1 {
            let mut parent = ws.beam_old_hyps[c.h].take().expect("last parent use");
            parent.score = c.score;
            if c.k != blank {
                parent.tokens.push(c.k as u32);
                parent.dec_ok = false;
                parent.lm_ctx = None;
            }
            parent
        } else {
            let parent = ws.beam_old_hyps[c.h].as_ref().expect("shared parent");
            let (tokens, dec_ok, lm_ctx) = if c.k == blank {
                (parent.tokens.clone(), parent.dec_ok, parent.lm_ctx)
            } else {
                let mut tk = Vec::with_capacity(parent.tokens.len() + 1);
                tk.extend_from_slice(&parent.tokens);
                tk.push(c.k as u32);
                (tk, false, None)
            };
            Hyp {
                tokens,
                ctx_start: parent.ctx_start,
                score: c.score,
                dec: Arc::clone(&parent.dec),
                dec_ok,
                lm_ctx,
            }
        };
        merge_hyp(&mut ws.beam_scratch_hyps, hy);
    }
    std::mem::swap(&mut st.hyps, &mut ws.beam_scratch_hyps);
}

/// Apply `ws.beam_cands` into `ws.beam_done[s]` (blanks) and `st.hyps` (non-blanks) for `max_sym > 1`.
pub(super) fn expand_hyps_multi(
    st: &mut BeamState,
    s: usize,
    blank: usize,
    nh: usize,
    ws: &mut DecWorkspace,
) {
    ws.beam_refcounts.clear();
    ws.beam_refcounts.resize(nh, 0);
    for c in &ws.beam_cands {
        ws.beam_refcounts[c.h] += 1;
    }
    ws.beam_old_hyps.clear();
    ws.beam_old_hyps.extend(st.hyps.drain(..).map(Some));
    ws.beam_scratch_hyps.clear();
    for c in &ws.beam_cands {
        let rem = ws.beam_refcounts[c.h];
        ws.beam_refcounts[c.h] = rem - 1;
        if c.k == blank {
            let hy = if rem == 1 {
                let mut parent = ws.beam_old_hyps[c.h].take().expect("last parent use");
                parent.score = c.score;
                parent
            } else {
                let parent = ws.beam_old_hyps[c.h].as_ref().expect("shared parent");
                Hyp {
                    tokens: parent.tokens.clone(),
                    ctx_start: parent.ctx_start,
                    score: c.score,
                    dec: Arc::clone(&parent.dec),
                    dec_ok: parent.dec_ok,
                    lm_ctx: parent.lm_ctx,
                }
            };
            merge_hyp(&mut ws.beam_done[s], hy);
        } else {
            let hy = if rem == 1 {
                let mut parent = ws.beam_old_hyps[c.h].take().expect("last parent use");
                parent.tokens.push(c.k as u32);
                parent.score = c.score;
                parent.dec_ok = false;
                parent.lm_ctx = None;
                parent
            } else {
                let parent = ws.beam_old_hyps[c.h].as_ref().expect("shared parent");
                let mut tk = Vec::with_capacity(parent.tokens.len() + 1);
                tk.extend_from_slice(&parent.tokens);
                tk.push(c.k as u32);
                Hyp {
                    tokens: tk,
                    ctx_start: parent.ctx_start,
                    score: c.score,
                    dec: Arc::clone(&parent.dec),
                    dec_ok: false,
                    lm_ctx: None,
                }
            };
            merge_hyp(&mut ws.beam_scratch_hyps, hy);
        }
    }
    std::mem::swap(&mut st.hyps, &mut ws.beam_scratch_hyps);
}

/// Beam search over one chunk (default 1 token/frame B6 parity, exact always-on beam).
#[allow(clippy::too_many_arguments)]
pub fn beam_chunk(
    m: &Model,
    isa: Isa,
    prec: Precision,
    beam: usize,
    states: &mut [&mut BeamState],
    ns: &[usize],
    enc: &[f32],
    ws: &mut DecWorkspace,
) -> Result<(), EngineError> {
    beam_chunk_with_opts(m, isa, prec, beam, 1, 0.0, states, ns, enc, ws)
}

/// Beam search over one chunk with configurable `max_symbols` per frame (`1..=8`) and
/// optional Entropy-Gated Micro-Beam-4 threshold (`beam_margin > 0.0`).
#[allow(clippy::too_many_arguments)]
pub fn beam_chunk_with_opts(
    m: &Model,
    isa: Isa,
    prec: Precision,
    beam: usize,
    max_symbols: usize,
    beam_margin: f32,
    states: &mut [&mut BeamState],
    ns: &[usize],
    enc: &[f32],
    ws: &mut DecWorkspace,
) -> Result<(), EngineError> {
    beam_chunk_with_lm(
        m,
        isa,
        prec,
        beam,
        max_symbols,
        beam_margin,
        None,
        states,
        ns,
        enc,
        ws,
    )
}
