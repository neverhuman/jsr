"""v6 Wave 3: Gated Top-K Phonetic Rescoring & `phone_le1` Rare-Word Repair.

In live text-only mode, the ARPA-X compositional phone head is dropped (`0.00%` runtime cost).
In the gated offline final pass (low-confidence utterances, where `v5.2.0` SIMD `PhoneHead`
already runs in `+0.16 ms/chunk`), this module scores candidate N-best hypotheses against the
acoustic phone log-posteriors `log_probs (T, V_phone)` via:
  1. Exact CTC forward log-probability `ctc_forward_logp(log_probs, phone_ids)` normalized by
     audio frames (`log P_ctc(phones(hyp) | audio) / T`).
  2. Greedy collapsed acoustic phone sequence edit-distance (`phone_le1_agreement`), catching
     homophones and rare/OOV names where acoustic phone evidence strongly favors a candidate
     whose LM probability was penalized by rarity.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import torch


def ctc_forward_logp(
    log_probs: torch.Tensor,
    targets: Sequence[int],
    *,
    blank: int = 0,
) -> float:
    """Exact CTC forward log-likelihood `log P(targets | log_probs)` in float64.

    Args:
        log_probs: `(T, V)` log-softmax probabilities over `[blank, phone_1, ...]`.
        targets: sequence of non-blank phone IDs in `1..V-1`.
    """
    lp = log_probs.detach().cpu().to(torch.float64)
    t_len, vocab = lp.shape
    if t_len == 0:
        return 0.0 if not targets else -1e9
    if not targets:
        return float(lp[:, blank].sum().item())

    # Check exact repeat-aware CTC feasibility
    repeats = sum(1 for a, b in zip(targets, targets[1:]) if a == b)
    if len(targets) + repeats > t_len:
        return -1e9

    # Extended label sequence: [blank, y0, blank, y1, ..., blank], length S = 2L + 1
    ext: list[int] = [blank]
    for y in targets:
        if y <= 0 or y >= vocab:
            raise ValueError(f"target phone id {y} out of valid non-blank range [1, {vocab - 1}]")
        ext.append(int(y))
        ext.append(blank)
    s_len = len(ext)

    neg_inf = float("-inf")
    alpha = torch.full((s_len,), neg_inf, dtype=torch.float64)
    alpha[0] = lp[0, blank]
    if s_len > 1:
        alpha[1] = lp[0, ext[1]]

    ext_t = torch.tensor(ext, dtype=torch.long)
    # Precompute skip-allowed mask: s >= 2 and ext[s] != blank and ext[s] != ext[s-2]
    can_skip = torch.zeros((s_len,), dtype=torch.bool)
    for s in range(2, s_len):
        if ext[s] != blank and ext[s] != ext[s - 2]:
            can_skip[s] = True

    for t in range(1, t_len):
        prev = alpha
        stay = prev
        step1 = torch.full((s_len,), neg_inf, dtype=torch.float64)
        step1[1:] = prev[:-1]
        step2 = torch.full((s_len,), neg_inf, dtype=torch.float64)
        step2[2:] = torch.where(can_skip[2:], prev[:-2], torch.tensor(neg_inf, dtype=torch.float64))
        merged = torch.logsumexp(torch.stack((stay, step1, step2), dim=0), dim=0)
        alpha = merged + lp[t, ext_t]

    if s_len == 1:
        return float(alpha[0].item())
    return float(torch.logsumexp(alpha[s_len - 2 : s_len], dim=0).item())


def greedy_collapse_phones(log_probs: torch.Tensor, *, blank: int = 0) -> list[int]:
    """Greedy argmax + CTC repeat/blank collapse returning observed acoustic phone IDs."""
    if log_probs.numel() == 0:
        return []
    ids = log_probs.argmax(dim=-1).tolist()
    out: list[int] = []
    prev = -1
    for idx in ids:
        if idx != prev and idx != blank:
            out.append(int(idx))
        prev = idx
    return out


def phone_edit_distance(a: Sequence[int], b: Sequence[int]) -> int:
    """Levenshtein edit distance between two phone ID sequences."""
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ai != b[j - 1]))
        prev = cur
    return prev[m]


@dataclass(frozen=True)
class RerankCandidate:
    text: str
    base_score: float
    phone_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class RerankResult:
    best_index: int
    best_text: str
    triggered: bool
    scores: tuple[float, ...]
    phone_logps: tuple[float, ...]
    phone_edits: tuple[int, ...]


def text_to_phone_ids(
    text: str,
    lexicon: Mapping[str, Sequence[str]],
    phone_to_id: Mapping[str, int],
) -> tuple[int, ...]:
    """Map whitespace-separated words to canonical ARPA-X phone IDs using `lexicon`."""
    ids: list[int] = []
    for raw in text.strip().split():
        w = raw.upper().strip(".,!?;:\"'()")
        if not w:
            continue
        pron = lexicon.get(w) or lexicon.get(w.lower())
        if not pron:
            return ()  # OOV word without pronunciation -> abstain safely
        for sym in pron:
            pid = phone_to_id.get(sym)
            if pid is None:
                return ()
            ids.append(int(pid))
    return tuple(ids)


def rescore_nbest_phonetic(
    candidates: Sequence[RerankCandidate],
    phone_log_probs: torch.Tensor,
    *,
    margin_gate: float = 3.75,
    ctc_weight: float = 0.25,
    le1_bonus: float = 0.5,
    blank: int = 0,
) -> RerankResult:
    """Gated top-K phonetic rescoring matching Isosyll v4.2/v6 final-pass confidence gating.

    If `candidates[0].base_score - candidates[1].base_score >= margin_gate`, the reranker is
    skipped cleanly (0 compute, preserving top-1 verbatim). Otherwise, each candidate with
    valid `phone_ids` receives:
      `total = base_score + ctc_weight * ctc_forward_logp(phone_log_probs, phone_ids)`
      `        + (le1_bonus if phone_edit_distance(obs, phone_ids) <= 1 else 0.0)`
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")
    if len(candidates) == 1:
        return RerankResult(0, candidates[0].text, False, (candidates[0].base_score,), (0.0,), (0,))

    # Margin gate: skip phonetic rescoring when top-1 already leads decisively.
    sorted_idx = sorted(range(len(candidates)), key=lambda i: candidates[i].base_score, reverse=True)
    lead = candidates[sorted_idx[0]].base_score - candidates[sorted_idx[1]].base_score
    if lead >= margin_gate:
        return RerankResult(
            sorted_idx[0],
            candidates[sorted_idx[0]].text,
            False,
            tuple(c.base_score for c in candidates),
            tuple(0.0 for _ in candidates),
            tuple(0 for _ in candidates),
        )

    obs = greedy_collapse_phones(phone_log_probs, blank=blank)
    scores: list[float] = []
    phone_lps: list[float] = []
    edits_list: list[int] = []
    all_have_phones = all(len(c.phone_ids) > 0 for c in candidates)

    for c in candidates:
        if not all_have_phones or not c.phone_ids:
            # Fail-closed abstain if any candidate lacks a pronunciation, avoiding OOV bias.
            scores.append(c.base_score)
            phone_lps.append(0.0)
            edits_list.append(0)
            continue
        plp = ctc_forward_logp(phone_log_probs, c.phone_ids, blank=blank)
        ed = phone_edit_distance(obs, c.phone_ids)
        bonus = le1_bonus if ed <= 1 else 0.0
        total = c.base_score + ctc_weight * plp + bonus
        if not math.isfinite(total):
            total = c.base_score
        scores.append(total)
        phone_lps.append(plp)
        edits_list.append(ed)

    best_i = max(range(len(candidates)), key=lambda i: scores[i])
    return RerankResult(
        best_i,
        candidates[best_i].text,
        True,
        tuple(scores),
        tuple(phone_lps),
        tuple(edits_list),
    )
