"""Unit tests for v6 exact function-preserving depth growth (`tools/grow_depth.py`)."""
from __future__ import annotations

import dataclasses
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tools.grow_depth import grow_model, interleave_schedule  # noqa: E402
from train.asr import PRESETS, ASRModel  # noqa: E402


def test_interleave_schedule_16_to_24():
    plan = interleave_schedule(16, 24)
    assert len(plan) == 24
    assert sum(1 for _, ins in plan if not ins) == 16
    assert sum(1 for _, ins in plan if ins) == 8
    assert [idx for idx, ins in plan if not ins] == list(range(16))


def test_grow_model_is_exact_identity_at_step_0():
    torch.manual_seed(42)
    base = PRESETS["TINY"]
    prenorm_cfg = dataclasses.replace(base, encoder=dataclasses.replace(base.encoder, post_block_norm=False))
    src = ASRModel(prenorm_cfg)
    src.eval()
    dst = grow_model(src, dst_blocks=4)
    dst.eval()
    assert dst.cfg.encoder.n_blocks == 4

    x = torch.randn(2, 40, 80)
    lens = torch.tensor([40, 32])
    with torch.no_grad():
        e_src, l_src = src.encode(x, lens)
        e_dst, l_dst = dst.encode(x, lens)
    assert torch.equal(l_src, l_dst)
    assert torch.max(torch.abs(e_src - e_dst)).item() < 1e-6

    # Verify gradients still flow into the newly inserted blocks on step 1
    dst.train()
    e_tr, _ = dst.encode(x, lens)
    e_tr.pow(2).mean().backward()
    inserted_has_grad = any(
        p.grad is not None and float(p.grad.abs().max()) > 0.0
        for p in dst.encoder.blocks[1].parameters()
    )
    assert inserted_has_grad


def test_grow_model_with_v6_features_and_spk_film_is_exact_step0_identity():
    torch.manual_seed(99)
    base = PRESETS["TINY"]
    prenorm_cfg = dataclasses.replace(base, encoder=dataclasses.replace(base.encoder, post_block_norm=False))
    src = ASRModel(prenorm_cfg).eval()
    dst = grow_model(src, dst_blocks=4, in_channels=3, side_dim=24, spk_film_dim=16).eval()
    assert dst.cfg.encoder.in_channels == 3
    assert dst.cfg.encoder.side_dim == 24
    assert dst.cfg.encoder.spk_film_dim == 16

    x0 = torch.randn(2, 40, 80)
    x_multi = torch.stack((x0, torch.randn_like(x0), torch.randn_like(x0)), dim=1)
    side = torch.randn(2, 40, 24)
    lens = torch.tensor([40, 32])
    with torch.no_grad():
        e_src, l_src = src.encoder(x0, lens)
        e_dst, l_dst = dst.encoder(x_multi, lens, side=side)
    assert torch.equal(l_src, l_dst)
    assert torch.max(torch.abs(e_src - e_dst)).item() < 1e-6
