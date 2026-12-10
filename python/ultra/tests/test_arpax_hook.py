"""Unit tests for `train.arpax_hook.ArpaxAuxPlugIn` mixed-corpus & zero-cost stripping."""
from __future__ import annotations

import numpy as np
import torch

from phonetics.build_labels_v2 import SCHEMA
from train.arpax_hook import ArpaxAuxPlugIn, strip_arpax_keys


def _write_tiny_labels(path) -> None:
    np.savez(
        path,
        schema=np.asarray(SCHEMA),
        lang_schema=np.asarray("ultra.arpax-en/v2"),
        inventory=np.asarray(["AH0", "K", "T", "SP"]),
        uids=np.asarray(["103-1240-0000", "103-1240-0001"]),
        tok_offsets=np.asarray([0, 3, 5], dtype=np.int64),
        tok_id=np.asarray([0, 1, 2, 1, 0], dtype=np.int64),
    )


def test_arpax_plugin_mixed_corpus_and_zero_support(tmp_path):
    npz_path = tmp_path / "tiny_arpax.npz"
    _write_tiny_labels(npz_path)

    plugin = ArpaxAuxPlugIn(str(npz_path), d_in=32, d_hid=16)
    assert plugin.vocab_size == 5  # <blank> + 4

    # Mixed batch: 1 LibriSpeech UID, 1 prefixed UID, 1 unlabeled MLS UID
    enc = torch.randn(3, 12, 32, requires_grad=True)
    lens = torch.tensor([12, 10, 8], dtype=torch.long)
    res = plugin.compute_loss(enc, lens, ["103-1240-0000", "ls:103-1240-0001", "mls_unlabeled_99"])
    assert res.valid_utts == 2
    assert res.valid_tokens == 5
    assert torch.isfinite(res.loss) and float(res.loss) > 0.0
    res.loss.backward()
    assert enc.grad is not None and torch.isfinite(enc.grad).all()
    assert float(enc.grad[2].abs().max()) == 0.0  # unlabeled MLS item untouched

    # Pure unlabeled batch (zero-support DDP safety)
    enc2 = torch.randn(2, 12, 32, requires_grad=True)
    res2 = plugin.compute_loss(enc2, torch.tensor([12, 10]), ["mls_1", "mls_2"])
    assert res2.valid_utts == 0 and res2.valid_tokens == 0
    assert float(res2.loss) == 0.0
    res2.loss.backward()
    assert plugin.head.fc1.weight.grad is not None


def test_strip_arpax_keys_removes_only_aux_head():
    sd = {
        "encoder.blocks.0.weight": torch.zeros(2),
        "arpax_head.fc1.weight": torch.zeros(2),
        "model.arpax_plugin.head.fc1.weight": torch.zeros(2),
    }
    clean = strip_arpax_keys(sd)
    assert list(clean.keys()) == ["encoder.blocks.0.weight"]
