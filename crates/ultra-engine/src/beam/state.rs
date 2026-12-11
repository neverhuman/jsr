//! Beam hypothesis state (`Hyp`, `BeamState`, `Cand`) and hypothesis expansion helpers.

use std::sync::Arc;

use super::beam_chunk_with_lm_and_bias;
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
    /// Opt-in quantized per-token acoustic emission probabilities (`0..=65535`); empty when off.
    pub token_p_q16: Vec<u16>,
    /// Index in `tokens` where the current predictor/LM context begins (advanced on
    /// [`BeamState::reset_context`] so previously emitted tokens remain preserved while
    /// predictor and LM context reset to the configured start tokens and BOS).
    pub ctx_start: usize,
    pub score: f32,
    pub(crate) dec: Arc<Vec<f32>>,
    pub(crate) dec_ok: bool,
    pub(crate) lm_ctx: Option<crate::lm::LmCtx>,
    pub(crate) bias_node: u32,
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
                token_p_q16: Vec::new(),
                ctx_start: 0,
                score: 0.0,
                dec: Arc::new(vec![0.0; m.arch.joiner]),
                dec_ok: false,
                lm_ctx: None,
                bias_node: 0,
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
        let best = self.best_hyp();
        let best_tokens = best.tokens.clone();
        let best_probs = best.token_p_q16.clone();
        let ctx_start = best_tokens.len();
        self.hyps.clear();
        self.hyps.push(Hyp {
            tokens: best_tokens,
            token_p_q16: best_probs,
            ctx_start,
            score: 0.0,
            dec: Arc::new(vec![0.0; m.arch.joiner]),
            dec_ok: false,
            lm_ctx: None,
            bias_node: 0,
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

/// Record opt-in per-candidate quantized acoustic emission probabilities for non-blank `beam_cands`.
pub(super) fn populate_cand_probs(
    ws: &mut DecWorkspace,
    blank: usize,
    v: usize,
    map_base: usize,
    fb_base: Option<usize>,
) {
    ws.beam_cand_p_q16.clear();
    if !ws.track_confidence {
        return;
    }
    ws.beam_cand_p_q16.reserve(ws.beam_cands.len());
    for c in &ws.beam_cands {
        if c.k == blank {
            ws.beam_cand_p_q16.push(0);
            continue;
        }
        let (is_pri, r_idx) = if let Some(fb_b) = fb_base {
            if c.h == 0 {
                (true, ws.beam_row_map[map_base])
            } else {
                let code = ws.beam_fb_row_map[fb_b + (c.h - 1)];
                if code < 0 {
                    (true, (-1 - code) as usize)
                } else {
                    (false, code as usize)
                }
            }
        } else {
            (true, ws.beam_row_map[map_base + c.h])
        };
        let (logit, lse) = if is_pri {
            (ws.logits[r_idx * v + c.k], ws.beam_lse[r_idx])
        } else {
            (ws.beam_fb_logits[r_idx * v + c.k], ws.beam_fb_lse[r_idx])
        };
        ws.beam_cand_p_q16
            .push(crate::confidence::quantize_prob_u16((logit - lse).exp()));
    }
}

/// Apply `ws.beam_cands` into `st.hyps` for `max_sym == 1`, moving the parent's `tokens` vector
/// on its final consumer instead of cloning.
pub(super) fn expand_hyps_single(
    st: &mut BeamState,
    blank: usize,
    nh: usize,
    bias: Option<&crate::lm::ContextBiasTrie>,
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
    let track = ws.track_confidence;
    for (ci, c) in ws.beam_cands.iter().enumerate() {
        let rem = ws.beam_refcounts[c.h];
        ws.beam_refcounts[c.h] = rem - 1;
        let p_q16 = if track { ws.beam_cand_p_q16[ci] } else { 0 };
        let hy = if rem == 1 {
            let mut parent = ws.beam_old_hyps[c.h].take().expect("last parent use");
            parent.score = c.score;
            if c.k != blank {
                parent.tokens.push(c.k as u32);
                if track {
                    parent.token_p_q16.push(p_q16);
                }
                parent.dec_ok = false;
                parent.lm_ctx = None;
                parent.bias_node = bias.map_or(0, |b| b.step(parent.bias_node, c.k).0);
            }
            parent
        } else {
            let parent = ws.beam_old_hyps[c.h].as_ref().expect("shared parent");
            let (tokens, token_p_q16, dec_ok, lm_ctx, bias_node) = if c.k == blank {
                (
                    parent.tokens.clone(),
                    if track {
                        parent.token_p_q16.clone()
                    } else {
                        Vec::new()
                    },
                    parent.dec_ok,
                    parent.lm_ctx,
                    parent.bias_node,
                )
            } else {
                let mut tk = Vec::with_capacity(parent.tokens.len() + 1);
                tk.extend_from_slice(&parent.tokens);
                tk.push(c.k as u32);
                let tp = if track {
                    let mut v = Vec::with_capacity(parent.token_p_q16.len() + 1);
                    v.extend_from_slice(&parent.token_p_q16);
                    v.push(p_q16);
                    v
                } else {
                    Vec::new()
                };
                let next_bias = bias.map_or(0, |b| b.step(parent.bias_node, c.k).0);
                (tk, tp, false, None, next_bias)
            };
            Hyp {
                tokens,
                token_p_q16,
                ctx_start: parent.ctx_start,
                score: c.score,
                dec: Arc::clone(&parent.dec),
                dec_ok,
                lm_ctx,
                bias_node,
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
    bias: Option<&crate::lm::ContextBiasTrie>,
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
    let track = ws.track_confidence;
    for (ci, c) in ws.beam_cands.iter().enumerate() {
        let rem = ws.beam_refcounts[c.h];
        ws.beam_refcounts[c.h] = rem - 1;
        let p_q16 = if track { ws.beam_cand_p_q16[ci] } else { 0 };
        if c.k == blank {
            let hy = if rem == 1 {
                let mut parent = ws.beam_old_hyps[c.h].take().expect("last parent use");
                parent.score = c.score;
                parent
            } else {
                let parent = ws.beam_old_hyps[c.h].as_ref().expect("shared parent");
                Hyp {
                    tokens: parent.tokens.clone(),
                    token_p_q16: if track {
                        parent.token_p_q16.clone()
                    } else {
                        Vec::new()
                    },
                    ctx_start: parent.ctx_start,
                    score: c.score,
                    dec: Arc::clone(&parent.dec),
                    dec_ok: parent.dec_ok,
                    lm_ctx: parent.lm_ctx,
                    bias_node: parent.bias_node,
                }
            };
            merge_hyp(&mut ws.beam_done[s], hy);
        } else {
            let hy = if rem == 1 {
                let mut parent = ws.beam_old_hyps[c.h].take().expect("last parent use");
                parent.tokens.push(c.k as u32);
                if track {
                    parent.token_p_q16.push(p_q16);
                }
                parent.score = c.score;
                parent.dec_ok = false;
                parent.lm_ctx = None;
                parent.bias_node = bias.map_or(0, |b| b.step(parent.bias_node, c.k).0);
                parent
            } else {
                let parent = ws.beam_old_hyps[c.h].as_ref().expect("shared parent");
                let mut tk = Vec::with_capacity(parent.tokens.len() + 1);
                tk.extend_from_slice(&parent.tokens);
                tk.push(c.k as u32);
                let tp = if track {
                    let mut v = Vec::with_capacity(parent.token_p_q16.len() + 1);
                    v.extend_from_slice(&parent.token_p_q16);
                    v.push(p_q16);
                    v
                } else {
                    Vec::new()
                };
                let next_bias = bias.map_or(0, |b| b.step(parent.bias_node, c.k).0);
                Hyp {
                    tokens: tk,
                    token_p_q16: tp,
                    ctx_start: parent.ctx_start,
                    score: c.score,
                    dec: Arc::clone(&parent.dec),
                    dec_ok: false,
                    lm_ctx: None,
                    bias_node: next_bias,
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

/// Beam search over one chunk with optional pure-Rust token n-gram shallow fusion + LODR
/// (`crate::lm::NgramLm`) and exact branch-and-bound pruning.
#[allow(clippy::too_many_arguments)]
pub fn beam_chunk_with_lm(
    m: &Model,
    isa: Isa,
    prec: Precision,
    beam: usize,
    max_symbols: usize,
    beam_margin: f32,
    lm: Option<(&crate::lm::NgramLm, crate::lm::LmConfig)>,
    states: &mut [&mut BeamState],
    ns: &[usize],
    enc: &[f32],
    ws: &mut DecWorkspace,
) -> Result<(), EngineError> {
    beam_chunk_with_lm_and_bias(
        m,
        isa,
        prec,
        beam,
        max_symbols,
        beam_margin,
        lm,
        None,
        states,
        ns,
        enc,
        ws,
    )
}
