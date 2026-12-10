"""Unit tests for Wave 3 gated phonetic top-K rescoring & `phone_le1` (`phonetics/rerank.py`)."""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from phonetics.rerank import (  # noqa: E402
    RerankCandidate,
    ctc_forward_logp,
    greedy_collapse_phones,
    phone_edit_distance,
    rescore_nbest_phonetic,
    text_to_phone_ids,
)


def test_ctc_forward_logp_matches_torch_ctc_loss():
    torch.manual_seed(7)
    t_len, vocab = 24, 9
    logits = torch.randn(t_len, vocab, dtype=torch.float64)
    lp = F.log_softmax(logits, dim=-1)
    targets = [2, 5, 5, 3, 7]  # includes repeated phone to test repeat-aware CTC

    got = ctc_forward_logp(lp, targets, blank=0)
    ref_nll = F.ctc_loss(
        lp.unsqueeze(1),
        torch.tensor(targets, dtype=torch.long),
        torch.tensor([t_len], dtype=torch.long),
        torch.tensor([len(targets)], dtype=torch.long),
        blank=0,
        reduction="sum",
        zero_infinity=False,
    ).item()
    assert abs(got - (-ref_nll)) < 1e-6


def test_rescore_nbest_margin_gate_and_homophone_repair():
    # Acoustic phone sequence strongly matches [1, 2, 3] ("B AT") over [4, 2, 3] ("P AT")
    t_len, vocab = 12, 6
    logits = torch.full((t_len, vocab), -4.0)
    logits[:, 0] = 0.0  # blank default
    logits[2, 1] = 6.0  # /B/
    logits[5, 2] = 6.0  # /AE/
    logits[8, 3] = 6.0  # /T/
    lp = F.log_softmax(logits, dim=-1)

    assert greedy_collapse_phones(lp) == [1, 2, 3]
    assert phone_edit_distance([1, 2, 3], [4, 2, 3]) == 1

    # Confident margin (>= 3.75): skipped cleanly, preserves top-1 verbatim
    conf = [
        RerankCandidate("PAT", base_score=-1.0, phone_ids=(4, 2, 3)),
        RerankCandidate("BAT", base_score=-5.5, phone_ids=(1, 2, 3)),
    ]
    res_skip = rescore_nbest_phonetic(conf, lp, margin_gate=3.75)
    assert not res_skip.triggered
    assert res_skip.best_text == "PAT"

    # Low-confidence margin (< 3.75): triggers phonetic rescoring and repairs to "BAT"
    close = [
        RerankCandidate("PAT", base_score=-2.0, phone_ids=(4, 2, 3)),
        RerankCandidate("BAT", base_score=-2.4, phone_ids=(1, 2, 3)),
    ]
    res_fix = rescore_nbest_phonetic(close, lp, margin_gate=3.75, ctc_weight=0.25, le1_bonus=0.5)
    assert res_fix.triggered
    assert res_fix.best_text == "BAT"

    # Lexicon helper abstains cleanly on OOV word
    lex = {"BAT": ["B", "AE", "T"], "PAT": ["P", "AE", "T"]}
    p2i = {"B": 1, "AE": 2, "T": 3, "P": 4}
    assert text_to_phone_ids("bat pat", lex, p2i) == (1, 2, 3, 4, 2, 3)
    assert text_to_phone_ids("bat unknownword", lex, p2i) == ()
