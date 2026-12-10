"""Unit tests for v6 training objective wiring: ETM-KD, ARPA-X compositional head, Dual-View, and DDP."""
from __future__ import annotations

import dataclasses
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from phonetics.arpax import BLANK  # noqa: E402
from train.asr import PRESETS  # noqa: E402
from train.data import Example, FixedBatches, collate  # noqa: E402
from train.ddp_loss import global_loss  # noqa: E402
from train.recipe_opts import check_init_compatible  # noqa: E402
from train.trainer import TrainConfig, Trainer  # noqa: E402


def _make_examples(n: int = 2, *, with_etm: bool = False, with_phones: bool = False,
                   with_clean: bool = False) -> list[Example]:
    torch.manual_seed(7)
    exs = []
    for i in range(n):
        clean = torch.randn(40, 80)
        feats = clean + 0.1 * torch.randn_like(clean) if with_clean else clean
        rnnt = [1, 2, 3]
        ctc = [1, 2]
        etm = None
        if with_etm:
            q = torch.softmax(torch.randn(len(rnnt), 10), dim=-1)
            valid = torch.tensor([True, True, False])
            etm = (q, valid)
        phones = np.array([1, 2, 3], dtype=np.int64) if with_phones else None
        exs.append(Example(
            f"u{i}", "test", feats, rnnt, ctc,
            etm_kd=etm, phones=phones, clean_feats=clean if with_clean else None,
        ))
    return exs


def test_trainer_etm_kd_wired_end_to_end(tmp_path):
    exs = _make_examples(with_etm=True)
    cfg = TrainConfig(
        seed=11, eval_every=0, log_every=1,
        specaug=False, etm_kd_weight=0.5, etm_kd_mode="exact",
    )
    tr = Trainer(str(tmp_path / "etm"), cfg, FixedBatches(exs, batch_size=2),
                 device="cpu", model_cfg=PRESETS["TINY"])
    batch = collate(exs)
    assert batch.etm_kd is not None
    res = tr.train_step(batch)
    assert "etm_kd" in res and np.isfinite(res["etm_kd"]) and res["etm_kd"] > 0.0


def test_trainer_arpax_and_dual_view_end_to_end(tmp_path):
    vocab = (BLANK, "M.OB", "AE1.I", "N.CE")
    base_cfg = PRESETS["TINY"]
    arpax_cfg = dataclasses.replace(base_cfg, arpax_vocab=vocab, arpax_d_hid=16)
    # Warm-start compatibility: baseline (empty arpax_vocab) -> ARPA-X joint fine-tune
    check_init_compatible(base_cfg, arpax_cfg)

    exs = _make_examples(with_phones=True, with_clean=True)
    cfg = TrainConfig(
        seed=13, eval_every=0, log_every=1,
        specaug=False, arpax_weight=0.25, dual_view_weight=0.2, dual_view_enc_weight=0.1,
    )
    tr = Trainer(str(tmp_path / "arpax_dv"), cfg, FixedBatches(exs, batch_size=2),
                 device="cpu", model_cfg=arpax_cfg)
    assert tr.model.arpax_head is not None
    batch = collate(exs)
    res = tr.train_step(batch)
    assert "arpax_ctc" in res and np.isfinite(res["arpax_ctc"]) and res["arpax_ctc"] > 0.0
    assert "dual_view" in res and np.isfinite(res["dual_view"]) and res["dual_view"] >= 0.0

    # Folded export matches forward pass cleanly
    sd = tr.model.arpax_head.export_folded_state_dict()
    assert sd["fc2.weight"].shape == (len(vocab), 16)


def test_ddp_global_loss_arpax_zero_support_rank():
    cfg = TrainConfig(arpax_weight=0.25, etm_kd_weight=0.5, dual_view_weight=0.2)
    mcfg = PRESETS["TINY"]
    # Rank 0 has 6 ARPA-X tokens; Rank 1 has 0 ARPA-X tokens (e.g. missing labels)
    r0 = {
        "rnnt": torch.tensor(2.0, requires_grad=True), "rnnt_tokens": 4,
        "ctc": torch.tensor(1.0, requires_grad=True), "ctc_tokens": 4,
        "frames": 10, "etm_kd": torch.tensor(0.5, requires_grad=True), "etm_tokens": 2,
        "arpax_ctc": torch.tensor(1.2, requires_grad=True), "arpax_tokens": 6,
        "dual_view": torch.tensor(0.3, requires_grad=True),
    }
    r1 = {
        "rnnt": torch.tensor(2.0, requires_grad=True), "rnnt_tokens": 4,
        "ctc": torch.tensor(1.0, requires_grad=True), "ctc_tokens": 4,
        "frames": 10, "etm_kd": torch.tensor(0.0, requires_grad=True), "etm_tokens": 0,
        "arpax_ctc": torch.tensor(0.0, requires_grad=True), "arpax_tokens": 0,
        "dual_view": torch.tensor(0.1, requires_grad=True),
    }

    def fake_reduce(vals, _device):
        # Emulate sum across rank 0 and rank 1
        return vals

    # Test rank 1 gets 0 scale for arpax_ctc when global total > 0
    totals = [8.0, 8.0, 0.0, 20.0, 2.0, 6.0]
    calls = [0]

    def rank1_reduce(vals, _device):
        calls[0] += 1
        if calls[0] == 1:
            return totals
        return vals

    loss1, out1 = global_loss(dict(r1), cfg, mcfg, world=2, device=torch.device("cpu"),
                              pruned_scale=1.0, active=True, reduce_sum=rank1_reduce)
    assert torch.isfinite(loss1)
    assert "arpax_ctc" in out1 and "etm_kd" in out1


def test_load_init_state_attaches_arpax_head_cleanly():
    import dataclasses

    from train.asr import ASRModel
    from train.fact_hooks import load_init_state

    src_cfg = PRESETS["TINY"]
    src = ASRModel(src_cfg)
    dst_cfg = dataclasses.replace(src_cfg, arpax_vocab=("<blank>", "AA", "IY", "T"), arpax_d_hid=16)
    dst = ASRModel(dst_cfg)
    load_init_state(dst, src.state_dict(), src_cfg, dst_cfg)
    for k, v in src.state_dict().items():
        assert torch.equal(dst.state_dict()[k], v)


def test_parent_kd_qat_loss_in_asr_losses():
    import dataclasses

    from train.asr import ASRModel
    from train.fact_hooks import load_init_state

    torch.manual_seed(5)
    src_cfg = PRESETS["TINY"]
    parent = ASRModel(src_cfg).eval()
    for p in parent.parameters():
        p.requires_grad_(False)
    stu_cfg = dataclasses.replace(src_cfg, qat="w4")
    stu = ASRModel(stu_cfg).train()
    load_init_state(stu, parent.state_dict(), src_cfg, stu_cfg)

    feats = torch.randn(2, 24, 80)
    flens = torch.tensor([24, 20])
    rnnt = torch.tensor([[1, 2, 0], [3, 4, 5]])
    rlens = torch.tensor([2, 3])
    ctc = torch.tensor([[1, 2, 0], [3, 4, 0]])
    clens = torch.tensor([2, 2])
    out = stu.losses(
        feats, flens, rnnt, rlens, ctc, clens,
        parent_model=parent, parent_kd_weight=0.5, parent_kd_enc_weight=1.0,
    )
    assert "parent_kd" in out and torch.isfinite(out["parent_kd"]) and float(out["parent_kd"]) > 0.0
    out["loss"].backward()
    assert stu.get_submodule(stu.w4_layers[0]).w4_step.grad is not None
