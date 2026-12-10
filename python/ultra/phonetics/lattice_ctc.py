"""CTC over a pronunciation lattice (numpy reference).

Matches the k2 graph CTC score (`Lattice.to_openfst(vocab)` -> `k2.Fsa.from_openfst` ->
compose with `k2.ctc_topo` -> `k2.intersect_dense` -> `get_tot_scores`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NEG = -1e30


@dataclass
class Compiled:
    labels: np.ndarray        # (S,) output index emitted in each state (0 = blank)
    word: np.ndarray          # (S,) word index of the state's arc (-1: blank state or pause)
    tok: list[str | None]     # token name per state (None for blank states)
    rule: list[str | None]    # rule tag of the arc that owns the state
    init: np.ndarray          # (S,) log-weight of starting in the state
    fin: np.ndarray           # (S,) log-weight of ending in the state
    t_src: np.ndarray         # transitions, sorted by destination
    t_dst: np.ndarray
    t_w: np.ndarray
    starts: np.ndarray        # reduceat offsets into the sorted transitions
    has_in: np.ndarray        # (S,) bool


def _logsumexp2(a: float, b: float) -> float:
    return float(np.logaddexp(a, b))


def compile_lattice(lat, vocab: dict[str, int], blank: int = 0) -> Compiled:
    """Expand multi-token arcs, take the weighted epsilon closure and lay out CTC states."""
    arcs = []
    n_nodes = lat.n_nodes
    for a in lat.arcs:
        if not a.tokens:
            arcs.append((a.src, a.dst, None, a.logw, a.rule, a.word))
            continue
        u = a.src
        for i, t in enumerate(a.tokens):
            v = a.dst if i == len(a.tokens) - 1 else n_nodes
            if i < len(a.tokens) - 1:
                n_nodes += 1
            arcs.append((u, v, t, a.logw if i == 0 else 0.0, a.rule, a.word))
            u = v
    eps_out: dict[int, list[tuple[int, float]]] = {}
    emit_out: dict[int, list[int]] = {}
    emit = [x for x in arcs if x[2] is not None]
    for x in arcs:
        if x[2] is None:
            eps_out.setdefault(x[0], []).append((x[1], x[3]))
    for j, x in enumerate(emit):
        emit_out.setdefault(x[0], []).append(j)

    closure_memo: dict[int, dict[int, float]] = {}

    def closure(u: int) -> dict[int, float]:
        if u not in closure_memo:
            res = {u: 0.0}
            for v, w in eps_out.get(u, ()):
                for x, wx in closure(v).items():
                    res[x] = _logsumexp2(res[x], w + wx) if x in res else w + wx
            closure_memo[u] = res
        return closure_memo[u]

    n_e = len(emit)
    labels = np.zeros(n_e + n_nodes, dtype=np.int64)
    word = np.full(n_e + n_nodes, -1, dtype=np.int64)
    tok: list[str | None] = [None] * (n_e + n_nodes)
    rule: list[str | None] = [None] * (n_e + n_nodes)
    for j, (_, _, t, _, r, wd) in enumerate(emit):
        if t not in vocab:
            raise KeyError(f"token {t!r} is not in the head vocabulary")
        labels[j], word[j], tok[j], rule[j] = vocab[t], wd, t, r
    labels[n_e:] = blank

    def blank_state(u: int) -> int:
        return n_e + u

    src, dst, wts = [], [], []

    def enter(from_state: int, node: int, same_label: int | None):
        for v, wv in closure(node).items():
            for j in emit_out.get(v, ()):
                if same_label is not None and labels[j] == same_label:
                    continue
                src.append(from_state)
                dst.append(j)
                wts.append(wv + emit[j][3])

    init = np.full(n_e + n_nodes, NEG)
    fin = np.full(n_e + n_nodes, NEG)
    init[blank_state(lat.start)] = 0.0
    for v, wv in closure(lat.start).items():
        for j in emit_out.get(v, ()):
            init[j] = _logsumexp2(init[j], wv + emit[j][3]) if init[j] > NEG / 2 else wv + emit[j][3]
    for u in range(n_nodes):
        b = blank_state(u)
        src.append(b)
        dst.append(b)
        wts.append(0.0)
        enter(b, u, None)
        if lat.final in closure(u):
            fin[b] = closure(u)[lat.final]
    for j, (_, v, _, _, _, _) in enumerate(emit):
        src.append(j)
        dst.append(j)
        wts.append(0.0)
        src.append(j)
        dst.append(blank_state(v))
        wts.append(0.0)
        enter(j, v, int(labels[j]))
        if lat.final in closure(v):
            fin[j] = closure(v)[lat.final]
    t_src, t_dst, t_w = np.array(src), np.array(dst), np.array(wts, dtype=np.float64)
    order = np.argsort(t_dst, kind="stable")
    t_src, t_dst, t_w = t_src[order], t_dst[order], t_w[order]
    has_in = np.zeros(n_e + n_nodes, dtype=bool)
    has_in[t_dst] = True
    starts = np.flatnonzero(np.r_[True, t_dst[1:] != t_dst[:-1]])
    return Compiled(labels, word, tok, rule, init, fin, t_src, t_dst, t_w, starts, has_in)


def forward_score(logp: np.ndarray, c: Compiled) -> float:
    """log sum over lattice paths and alignments of prod_t p(label_t | frame t) * path weight."""
    alpha = c.init + logp[0, c.labels]
    dst_states = c.t_dst[c.starts]
    for t in range(1, logp.shape[0]):
        vals = alpha[c.t_src] + c.t_w
        new = np.full_like(alpha, NEG)
        new[dst_states] = np.logaddexp.reduceat(vals, c.starts)
        alpha = new + logp[t, c.labels]
    return float(np.logaddexp.reduce(alpha + c.fin))


def viterbi(logp: np.ndarray, c: Compiled) -> tuple[float, np.ndarray]:
    """Best path score and the state occupied at each frame."""
    T = logp.shape[0]
    alpha = c.init + logp[0, c.labels]
    dst_states = c.t_dst[c.starts]
    back = np.zeros((T, alpha.shape[0]), dtype=np.int64)
    seg_id = np.repeat(np.arange(len(c.starts)), np.diff(np.r_[c.starts, len(c.t_dst)]))
    idx = np.arange(len(c.t_dst))
    for t in range(1, T):
        vals = alpha[c.t_src] + c.t_w
        best = np.maximum.reduceat(vals, c.starts)
        first = np.minimum.reduceat(np.where(vals >= best[seg_id], idx, len(idx)), c.starts)
        new = np.full_like(alpha, NEG)
        new[dst_states] = best
        back[t, dst_states] = c.t_src[first]
        alpha = new + logp[t, c.labels]
    end = alpha + c.fin
    s = int(np.argmax(end))
    score = float(end[s])
    path = np.zeros(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s = int(back[t, s])
    return score, path


def decode_path(path: np.ndarray, c: Compiled) -> list[dict]:
    """Viterbi state path -> emitted tokens with first/last frame, word index and rule tag."""
    out, prev = [], -1
    for t, s in enumerate(path.tolist()):
        if c.tok[s] is None:
            prev = -1
            continue
        if s != prev:
            out.append({"token": c.tok[s], "t0": t, "t1": t, "word": int(c.word[s]), "rule": c.rule[s]})
        else:
            out[-1]["t1"] = t
        prev = s
    return out


def word_agreement(logp: np.ndarray, path: np.ndarray, c: Compiled, n_words: int) -> np.ndarray:
    """Per-word acoustic agreement: mean over the word's frames of log p(forced) - max log p."""
    forced = logp[np.arange(len(path)), c.labels[path]]
    free = logp.max(axis=1)
    w = c.word[path].copy()
    last = -1
    for t in range(len(w)):
        if c.tok[int(path[t])] is None:
            w[t] = last
        else:
            last = w[t]
    out = np.full(n_words, np.nan)
    for k in range(n_words):
        m = w == k
        if m.any():
            out[k] = float((forced[m] - free[m]).mean())
    return out


def greedy_ctc(logp: np.ndarray, names: list[str], blank: int = 0) -> list[tuple[str, int, float]]:
    """Free decode: (token, frame, probability) per collapsed emission, as the Rust head does."""
    ids = logp.argmax(axis=1)
    out, prev = [], blank
    for t, i in enumerate(ids.tolist()):
        if i != blank and i != prev:
            out.append((names[i], t, float(np.exp(logp[t, i]))))
        prev = i
    return out
