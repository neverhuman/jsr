//! Bounded frame-synchronous beam search (`python/ultra/train/beam.py::modified_beam_search`,
//! icefall's modified beam search), batched across streams.
//!
//! Per encoder frame, for every hypothesis `s` of a stream: context = `(s[-2], s[-1])` with
//! BLANK where the sequence is shorter, `logp = log_softmax(joiner(enc_t, pred(ctx)))` in f32,
//! candidate score = `score(s) + logp[k]`. The `beam` best candidates over all hypotheses
//! and the whole vocabulary are kept: blank keeps `s`, a token `k` gives `s + (k)`, and
//! candidates with equal token sequences are merged by f32 `logaddexp`. At most one token
//! per frame (no `max_symbols` loop) by default, or up to `max_symbols` per frame when configured.
//! The answer is the highest-scoring hypothesis.
//!
//! Determinism: ties in the top-`beam` selection are broken by (score descending, then
//! hypothesis index, then token id ascending), i.e. the flat index of beam.py's `topk`
//! input; merges happen in that order; the final pick takes the first of equal maxima in
//! insertion order (Python's `max` over the dict). Batch invariance: each stream's
//! hypotheses are their own joiner rows, and the joiner GEMM quantises per row.

mod pred;
mod score;

pub(crate) use pred::context;
use pred::{grow, refresh_beam_pred, same_pred_ctx};
use score::{
    is_confident_blank_margin, logsumexp_and_max_nb, merge_hyp, push_cand, score_nonblank_lm,
    update_hyps_all_blank_inplace,
};

use crate::decoder::DecWorkspace;
use crate::encoder::{linear, Precision};
use crate::kernels::Isa;
use crate::model::Model;
use crate::EngineError;

mod state;
pub(crate) use state::Cand;
use state::{expand_hyps_multi, expand_hyps_single, fill_joiner_hid, populate_cand_probs};
pub use state::{BeamState, Hyp};

pub use state::{beam_chunk, beam_chunk_with_lm, beam_chunk_with_opts};

/// Beam search over one chunk with optional token n-gram shallow fusion + LODR and optional
/// Aho-Corasick context-biasing trie (`crate::lm::ContextBiasTrie`).
#[allow(clippy::too_many_arguments)]
pub fn beam_chunk_with_lm_and_bias(
    m: &Model,
    isa: Isa,
    prec: Precision,
    beam: usize,
    max_symbols: usize,
    beam_margin: f32,
    lm: Option<(&crate::lm::NgramLm, crate::lm::LmConfig)>,
    bias: Option<&crate::lm::ContextBiasTrie>,
    states: &mut [&mut BeamState],
    ns: &[usize],
    enc: &[f32],
    ws: &mut DecWorkspace,
) -> Result<(), EngineError> {
    let bias = bias.filter(|b| !b.is_empty());
    let (jn, v, blank) = (m.arch.joiner, m.arch.vocab, m.arch.blank);
    let initial = &m.arch.ctx_init;
    let max_sym = max_symbols.max(1);
    let use_margin = beam_margin.is_finite() && beam_margin > 0.0;
    let blank_pen = lm.map_or(0.0, |(_, c)| c.blank_penalty);
    ws.beam_offs.clear();
    let mut acc = 0usize;
    for &n in ns {
        ws.beam_offs.push(acc);
        acc += n;
    }
    let tmax = ns.iter().copied().max().unwrap_or(0);
    for st in states.iter_mut() {
        st.last_non_blank_step = false;
    }
    let t_all = ws.q.prof.start();
    let gemm0 = ws.q.prof.ns;

    if max_sym > 1 {
        if ws.beam_done.len() < states.len() {
            ws.beam_done.resize_with(states.len(), Vec::new);
        }
        ws.beam_fast_blank.resize(states.len(), false);
    }

    for t in 0..tmax {
        if max_sym > 1 {
            for s in 0..states.len() {
                ws.beam_done[s].clear();
                ws.beam_fast_blank[s] = false;
            }
        }
        ws.beam_active.clear();
        for (s, &n) in ns.iter().enumerate().take(states.len()) {
            if t < n {
                ws.beam_active.push(s);
            }
        }
        for round in 0..max_sym {
            if ws.beam_active.is_empty() {
                break;
            }
            if let Some((ngram, _)) = lm {
                for &s in &ws.beam_active {
                    for hy in &mut states[s].hyps {
                        if hy.lm_ctx.is_none() {
                            hy.lm_ctx = Some(ngram.ctx_state(&hy.tokens[hy.ctx_start..]));
                        }
                    }
                }
            }
            // Entropy-Gated Micro-Beam-4: on round 0, if hyps[0] dominates runner-up by > beam_margin,
            // evaluate ONLY hyps[0] first; if blank dominates non-blank by > beam_margin, collapse to 1.
            ws.beam_gated.clear();
            ws.beam_need.clear();
            for &s in &ws.beam_active {
                let st = &states[s];
                let gate = use_margin
                    && round == 0
                    && st.hyps.len() > 1
                    && (st.hyps[0].score - st.hyps[1].score) > beam_margin;
                ws.beam_gated.push(gate);
                let lim = if gate { 1 } else { st.hyps.len() };
                for h in 0..lim {
                    if !st.hyps[h].dec_ok {
                        ws.beam_need.push((s, h));
                    }
                }
            }
            refresh_beam_pred(m, isa, states, ws);

            // Deduplicate joiner rows within each stream by exact predictor context.
            ws.beam_stream_row_off.clear();
            ws.beam_row_map.clear();
            let mut unique_rows = 0usize;
            for (&s, &g) in ws.beam_active.iter().zip(&ws.beam_gated) {
                let map_base = ws.beam_row_map.len();
                ws.beam_stream_row_off.push(map_base);
                let hyps = &states[s].hyps;
                let lim = if g { 1 } else { hyps.len() };
                for h in 0..lim {
                    let mut dup = None;
                    for hp in 0..h {
                        if same_pred_ctx(&hyps[h], &hyps[hp], initial) {
                            dup = Some(ws.beam_row_map[map_base + hp]);
                            break;
                        }
                    }
                    if let Some(r_idx) = dup {
                        ws.beam_row_map.push(r_idx);
                    } else {
                        ws.beam_row_map.push(unique_rows);
                        unique_rows += 1;
                    }
                }
            }
            let hid = grow(&mut ws.hid, unique_rows * jn);
            let mut next_r = 0usize;
            for (idx, (&s, &g)) in ws.beam_active.iter().zip(&ws.beam_gated).enumerate() {
                let ev = &enc[(ws.beam_offs[s] + t) * jn..(ws.beam_offs[s] + t + 1) * jn];
                let map_base = ws.beam_stream_row_off[idx];
                let hyps = &states[s].hyps;
                let lim = if g { 1 } else { hyps.len() };
                for (h, hy) in hyps[..lim].iter().enumerate() {
                    if ws.beam_row_map[map_base + h] == next_r {
                        fill_joiner_hid(ev, &hy.dec, &mut hid[next_r * jn..(next_r + 1) * jn]);
                        next_r += 1;
                    }
                }
            }
            debug_assert_eq!(next_r, unique_rows);
            let logits = grow(&mut ws.logits, unique_rows * v);
            linear(
                isa,
                prec,
                &m.joiner_out,
                &ws.hid[..unique_rows * jn],
                unique_rows,
                logits,
                &mut ws.q,
            );

            ws.beam_lse.clear();
            ws.beam_max_nb.clear();
            for r in 0..unique_rows {
                let row = &ws.logits[r * v..(r + 1) * v];
                let (lse, max_nb) = logsumexp_and_max_nb(isa, row, blank)?;
                ws.beam_lse.push(lse);
                ws.beam_max_nb.push(max_nb);
            }

            // If any gated stream's top hyp was NOT a confident blank, re-run its remaining hyps.
            ws.beam_fallback.clear();
            for (idx, (&s, &g)) in ws.beam_active.iter().zip(&ws.beam_gated).enumerate() {
                if g {
                    let r0 = ws.beam_row_map[ws.beam_stream_row_off[idx]];
                    let row = &ws.logits[r0 * v..(r0 + 1) * v];
                    if !is_confident_blank_margin(
                        row,
                        ws.beam_max_nb[r0],
                        blank,
                        blank_pen,
                        beam_margin,
                        lm,
                        states[s].hyps[0].lm_ctx,
                        bias,
                        states[s].hyps[0].bias_node,
                    ) {
                        ws.beam_fallback.push(idx);
                    }
                }
            }

            // Evaluate fallback hyps with predictor-context dedup (including matching h == 0).
            ws.beam_fb_row_map.clear();
            ws.beam_fb_stream_off.clear();
            ws.beam_fb_lse.clear();
            ws.beam_fb_max_nb.clear();
            if !ws.beam_fallback.is_empty() {
                ws.beam_need.clear();
                for &idx in &ws.beam_fallback {
                    let s = ws.beam_active[idx];
                    for h in 1..states[s].hyps.len() {
                        if !states[s].hyps[h].dec_ok {
                            ws.beam_need.push((s, h));
                        }
                    }
                }
                refresh_beam_pred(m, isa, states, ws);

                let mut fb_unique = 0usize;
                for &idx in &ws.beam_fallback {
                    let s = ws.beam_active[idx];
                    let r0 = ws.beam_row_map[ws.beam_stream_row_off[idx]];
                    let hyps = &states[s].hyps;
                    let fb_base = ws.beam_fb_row_map.len();
                    ws.beam_fb_stream_off.push(fb_base);
                    for h in 1..hyps.len() {
                        if same_pred_ctx(&hyps[h], &hyps[0], initial) {
                            ws.beam_fb_row_map.push(-1 - (r0 as isize));
                            continue;
                        }
                        let mut dup = None;
                        for hp in 1..h {
                            if same_pred_ctx(&hyps[h], &hyps[hp], initial) {
                                dup = Some(ws.beam_fb_row_map[fb_base + (hp - 1)]);
                                break;
                            }
                        }
                        if let Some(m_idx) = dup {
                            ws.beam_fb_row_map.push(m_idx);
                        } else {
                            ws.beam_fb_row_map.push(fb_unique as isize);
                            fb_unique += 1;
                        }
                    }
                }
                if fb_unique > 0 {
                    let fb_hid = grow(&mut ws.hid, fb_unique * jn);
                    let mut next_fr = 0usize;
                    for (fb_i, &idx) in ws.beam_fallback.iter().enumerate() {
                        let s = ws.beam_active[idx];
                        let ev = &enc[(ws.beam_offs[s] + t) * jn..(ws.beam_offs[s] + t + 1) * jn];
                        let fb_base = ws.beam_fb_stream_off[fb_i];
                        for (off_h, hy) in states[s].hyps[1..].iter().enumerate() {
                            if ws.beam_fb_row_map[fb_base + off_h] == next_fr as isize {
                                fill_joiner_hid(
                                    ev,
                                    &hy.dec,
                                    &mut fb_hid[next_fr * jn..(next_fr + 1) * jn],
                                );
                                next_fr += 1;
                            }
                        }
                    }
                    debug_assert_eq!(next_fr, fb_unique);
                    let fb_logits = grow(&mut ws.beam_fb_logits, fb_unique * v);
                    linear(
                        isa,
                        prec,
                        &m.joiner_out,
                        &ws.hid[..fb_unique * jn],
                        fb_unique,
                        fb_logits,
                        &mut ws.q,
                    );
                    for r in 0..fb_unique {
                        let row = &ws.beam_fb_logits[r * v..(r + 1) * v];
                        let (lse, max_nb) = logsumexp_and_max_nb(isa, row, blank)?;
                        ws.beam_fb_lse.push(lse);
                        ws.beam_fb_max_nb.push(max_nb);
                    }
                }
            }

            let mut fb_pos = 0usize;
            ws.beam_next_active.clear();
            for idx in 0..ws.beam_active.len() {
                let s = ws.beam_active[idx];
                let g = ws.beam_gated[idx];
                let st = &mut *states[s];
                let is_fb = fb_pos < ws.beam_fallback.len() && ws.beam_fallback[fb_pos] == idx;
                let map_base = ws.beam_stream_row_off[idx];
                if g && !is_fb {
                    let r0 = ws.beam_row_map[map_base];
                    let row = &ws.logits[r0 * v..(r0 + 1) * v];
                    let score = st.hyps[0].score + (row[blank] - ws.beam_lse[r0]) - blank_pen;
                    st.hyps.truncate(1);
                    st.hyps[0].score = score;
                    if max_sym > 1 {
                        ws.beam_fast_blank[s] = true;
                    }
                    continue;
                }
                let nh = st.hyps.len();
                let fb_base = if is_fb {
                    let b = ws.beam_fb_stream_off[fb_pos];
                    fb_pos += 1;
                    Some(b)
                } else {
                    None
                };

                let row_ref = |h: usize| -> (bool, usize) {
                    if let Some(fb_b) = fb_base {
                        if h == 0 {
                            (true, ws.beam_row_map[map_base])
                        } else {
                            let code = ws.beam_fb_row_map[fb_b + (h - 1)];
                            if code < 0 {
                                (true, (-1 - code) as usize)
                            } else {
                                (false, code as usize)
                            }
                        }
                    } else {
                        (true, ws.beam_row_map[map_base + h])
                    }
                };

                // Step A: Score ALL blanks across `h in 0..nh` first to seed a tight beam cutoff.
                ws.beam_cands.clear();
                for h in 0..nh {
                    let (is_pri, r_idx) = row_ref(h);
                    let (row, lse) = if is_pri {
                        (&ws.logits[r_idx * v..(r_idx + 1) * v], ws.beam_lse[r_idx])
                    } else {
                        (
                            &ws.beam_fb_logits[r_idx * v..(r_idx + 1) * v],
                            ws.beam_fb_lse[r_idx],
                        )
                    };
                    let b_score = st.hyps[h].score + (row[blank] - lse) - blank_pen;
                    if ws.beam_cands.len() < beam || b_score >= ws.beam_cands[beam - 1].score {
                        push_cand(
                            &mut ws.beam_cands,
                            beam,
                            Cand {
                                score: b_score,
                                h,
                                k: blank,
                            },
                        );
                    }
                }

                // Step B: Score non-blanks for each `h in 0..nh` using exact branch-and-bound.
                for h in 0..nh {
                    let (is_pri, r_idx) = row_ref(h);
                    let (row, lse, max_nb) = if is_pri {
                        (
                            &ws.logits[r_idx * v..(r_idx + 1) * v],
                            ws.beam_lse[r_idx],
                            ws.beam_max_nb[r_idx],
                        )
                    } else {
                        (
                            &ws.beam_fb_logits[r_idx * v..(r_idx + 1) * v],
                            ws.beam_fb_lse[r_idx],
                            ws.beam_fb_max_nb[r_idx],
                        )
                    };
                    let base = st.hyps[h].score;
                    let bias_node = st.hyps[h].bias_node;
                    if let Some((ngram, cfg)) = lm {
                        let ctx = st.hyps[h].lm_ctx.expect("lm_ctx refreshed");
                        score_nonblank_lm(
                            h,
                            row,
                            lse,
                            max_nb,
                            base,
                            blank,
                            beam,
                            ngram,
                            cfg,
                            &ctx,
                            bias,
                            bias_node,
                            &mut ws.beam_cands,
                            &mut ws.beam_shortlist,
                            &mut ws.beam_ub_buf,
                        );
                    } else {
                        let bias_ub = bias.map_or(0.0, |b| b.max_delta(bias_node));
                        let slack = 1e-3f32.max(base.abs() * 1e-5);
                        if ws.beam_cands.len() == beam
                            && base + (max_nb - lse) + bias_ub
                                < ws.beam_cands[beam - 1].score - slack
                        {
                            continue;
                        }
                        for (k, &x) in row.iter().enumerate() {
                            if k == blank {
                                continue;
                            }
                            let score = if let Some(b) = bias {
                                base + (x - lse) + b.step(bias_node, k).1
                            } else {
                                base + (x - lse)
                            };
                            if ws.beam_cands.len() == beam && score < ws.beam_cands[beam - 1].score
                            {
                                continue;
                            }
                            push_cand(&mut ws.beam_cands, beam, Cand { score, h, k });
                        }
                    }
                }

                let all_blank_distinct = ws.beam_cands.len() == nh
                    && ws.beam_cands.iter().all(|c| c.k == blank)
                    && (0..ws.beam_cands.len())
                        .all(|i| ws.beam_cands[..i].iter().all(|p| p.h != ws.beam_cands[i].h));
                if ws.beam_cands.first().is_some_and(|c| c.k != blank) {
                    st.last_non_blank_step = true;
                }

                if max_sym == 1 {
                    if all_blank_distinct {
                        update_hyps_all_blank_inplace(
                            &mut st.hyps,
                            &ws.beam_cands,
                            &mut ws.beam_old_hyps,
                        );
                        continue;
                    }
                    populate_cand_probs(ws, blank, v, map_base, fb_base);
                    expand_hyps_single(st, blank, nh, bias, ws);
                } else {
                    if round == 0 && all_blank_distinct {
                        update_hyps_all_blank_inplace(
                            &mut st.hyps,
                            &ws.beam_cands,
                            &mut ws.beam_old_hyps,
                        );
                        ws.beam_fast_blank[s] = true;
                        continue;
                    }
                    populate_cand_probs(ws, blank, v, map_base, fb_base);
                    expand_hyps_multi(st, s, blank, nh, bias, ws);
                    if !st.hyps.is_empty() && round + 1 < max_sym {
                        ws.beam_next_active.push(s);
                    }
                }
            }
            if max_sym > 1 {
                std::mem::swap(&mut ws.beam_active, &mut ws.beam_next_active);
            }
        }
        if max_sym > 1 {
            for s in 0..states.len() {
                if t >= ns[s] || ws.beam_fast_blank[s] {
                    continue;
                }
                let st = &mut *states[s];
                for hy in st.hyps.drain(..) {
                    merge_hyp(&mut ws.beam_done[s], hy);
                }
                ws.beam_done[s].sort_by(|a, b| b.score.total_cmp(&a.score));
                ws.beam_done[s].truncate(beam);
                std::mem::swap(&mut st.hyps, &mut ws.beam_done[s]);
            }
        }
    }
    if let Some(t) = t_all {
        let inner: u64 = ws.q.prof.ns.iter().zip(&gemm0).map(|(a, b)| a - b).sum();
        let total = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
        ws.q.prof.ns[crate::prof::Phase::Greedy as usize] += total.saturating_sub(inner);
    }
    Ok(())
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
