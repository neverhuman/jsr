"""Unit tests for v6 W4A8 LSQ QAT, exact INT8 oracle export, offline FFN permutation, and KD loss."""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from train.asr import PRESETS, ASRModel  # noqa: E402
from train.qat_w4 import (  # noqa: E402
    W4A8Linear,
    apply_w4_qat,
    kd_qat_loss,
    permute_ffn_pair,
)


def test_w4a8_midrise_and_sym7_int8_oracle_exact():
    torch.manual_seed(0)
    base = nn.Linear(256, 64)
    x = torch.randn(4, 256)
    for mode in ("midrise", "sym7"):
        for gs in (0, 128):
            layer = W4A8Linear(base, group_size=gs, mode=mode, quant_act=False)
            y_fake = layer(x)
            u, q_oracle, scale_oracle = layer.quantize_weight_codes()
            if mode == "midrise":
                assert int(u.min()) >= 0 and int(u.max()) <= 15
                assert int(q_oracle.min()) >= -15 and int(q_oracle.max()) <= 15
            else:
                assert int(u.min()) >= 1 and int(u.max()) <= 15
                assert int(q_oracle.min()) >= -7 and int(q_oracle.max()) <= 7

            # Reconstruct weights from INT8 oracle codes & scales -> must match fake_quant bit-closely!
            g = layer.eff_group
            w_rec = (q_oracle.float().view(64, -1, g) * scale_oracle.unsqueeze(-1)).view(64, 256)
            y_oracle = F.linear(x, w_rec, layer.bias)
            assert torch.max(torch.abs(y_fake - y_oracle)).item() < 1e-5

            # Gradients flow into both weight and log_delta
            loss = layer(x).pow(2).mean()
            loss.backward()
            assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
            assert layer.log_delta.grad is not None and torch.isfinite(layer.log_delta.grad).all()


def test_offline_ffn_permutation_is_function_preserving_and_cuts_g128_mse():
    torch.manual_seed(3)
    w1 = nn.Linear(64, 256)
    w2 = nn.Linear(256, 64)
    # Inject sparse heavy-tailed post-SiLU outlier columns scattered across both 128-ch groups
    with torch.no_grad():
        w2.weight.mul_(0.05)
        for col in (5, 19, 41, 130, 177, 211):
            w2.weight[:, col] *= 25.0
    x = torch.randn(8, 64)
    y_before = w2(F.silu(w1(x)))
    err_before = (w2.weight - W4A8Linear(w2, group_size=128, mode="midrise").fake_quant_weight()).pow(2).mean().item()

    permute_ffn_pair(w1, w2)
    y_after = w2(F.silu(w1(x)))
    err_after = (w2.weight - W4A8Linear(w2, group_size=128, mode="midrise").fake_quant_weight()).pow(2).mean().item()

    # Exact mathematical function preservation (0 runtime cost!)
    assert torch.max(torch.abs(y_before - y_after)).item() < 1e-5
    # Grouping all 6 outlier columns into group 0 dramatically lowers group-128 W4 reconstruction MSE!
    assert err_after < err_before * 0.65


def test_apply_w4_qat_preserves_sensitive_heads_and_kd_loss_flows():
    model = ASRModel(PRESETS["TINY"])
    replaced = apply_w4_qat(model, group_size=0, mode="midrise")
    assert len(replaced) > 0
    assert all("joiner" not in r and "ctc_head" not in r and "predictor" not in r for r in replaced)

    enc_s = torch.randn(2, 10, 32, requires_grad=True)
    enc_t = torch.randn(2, 10, 32)
    lp_s = F.log_softmax(torch.randn(2, 10, 7, requires_grad=True), dim=-1)
    lp_t = F.log_softmax(torch.randn(2, 10, 7), dim=-1)
    res = kd_qat_loss(enc_s, enc_t, lp_s, lp_t, torch.tensor([10, 7]))
    assert torch.isfinite(res["total"]) and float(res["total"]) > 0.0
    res["total"].backward()
    assert enc_s.grad is not None and torch.isfinite(enc_s.grad).all()


def test_w4_ptq_eval_and_oracle_export():
    import copy

    from tools.w4_ptq_eval import (
        apply_ffn_permutations,
        export_dequant_oracle_state,
        quantize_model_ptq,
    )

    torch.manual_seed(17)
    model = ASRModel(PRESETS["TINY"]).eval()
    x = torch.randn(2, 24, 80)
    lens = torch.tensor([24, 20])

    # Verify FFN + Conv + Attention offline permutations are 100% function-preserving!
    p_model = copy.deepcopy(model).eval()
    counts = apply_ffn_permutations(p_model, include_conv_att=True)
    assert counts["ffn"] > 0 and counts["conv"] > 0 and counts["att"] > 0
    with torch.no_grad():
        e0, _ = model.encode(x, lens)
        ep, _ = p_model.encode(x, lens)
    assert torch.max(torch.abs(e0 - ep)).item() < 1e-5

    q_model, stats = quantize_model_ptq(
        model, group_size=0, mode="midrise", permute_ffn=True, quant_act=False,
    )
    assert stats["replaced_layers"] > 0
    assert stats["permuted_ffn_pairs"] > 0
    assert stats["permuted_conv_blocks"] > 0
    assert stats["permuted_att_blocks"] > 0
    assert stats["weight_snr_db"] > 10.0

    ora_sd = export_dequant_oracle_state(q_model)
    ora_model = ASRModel(PRESETS["TINY"]).eval()
    ora_model.load_state_dict(ora_sd, strict=True)

    with torch.no_grad():
        e_q, _ = q_model.encode(x, lens)
        e_ora, _ = ora_model.encode(x, lens)
    assert torch.max(torch.abs(e_q - e_ora)).item() < 1e-5


def test_smooth_ln_linear_preserves_function_and_reduces_w4a8_error():
    from train.qat_w4 import smooth_ln_linear

    torch.manual_seed(23)
    # Match real H247 width (d=384, 3 groups of 128) with strong salient activation channels
    ln = nn.LayerNorm(384)
    lin = nn.Linear(384, 64)
    with torch.no_grad():
        ln.weight.fill_(0.5)
        ln.weight[:32] = 12.0
    x = torch.randn(32, 384)
    with torch.no_grad():
        h_before = ln(x)
        y_ref = lin(h_before)
        err_before = (W4A8Linear(lin, group_size=128, mode="midrise", quant_act=True)(h_before) - y_ref).pow(2).mean().item()

        _, alpha = smooth_ln_linear(ln, lin, h_before, group_size=128, mode="midrise", quant_act=True)
        h_after = ln(x)
        y_after = lin(h_after)
        err_after = (
            W4A8Linear(lin, group_size=128, mode="midrise", quant_act=True, col_energy=h_after.pow(2).mean(dim=0))(h_after)
            - y_ref
        ).pow(2).mean().item()

    assert torch.max(torch.abs(y_ref - y_after)).item() < 1e-4
    assert alpha > 0.0
    assert err_after < err_before


def test_engine_matched_w4linear_warmstart_and_export():
    import dataclasses

    from train.fact_hooks import load_init_state
    from train.qat_w4 import UMAX, W4Linear, export_w4_layer

    torch.manual_seed(31)
    src_cfg = PRESETS["TINY"]
    src = ASRModel(src_cfg).eval()
    dst_cfg = dataclasses.replace(src_cfg, qat="w4")
    dst = ASRModel(dst_cfg).eval()
    assert len(dst.w4_layers) > 0

    load_init_state(dst, src.state_dict(), src_cfg, dst_cfg)
    for name in dst.w4_layers:
        mod = dst.get_submodule(name)
        assert isinstance(mod, W4Linear)
        expected_step = mod.weight.detach().float().abs().amax(dim=1, keepdim=True) / UMAX
        assert torch.allclose(mod.w4_step.detach().float(), expected_step.clamp(min=1e-8), atol=1e-7)
        exp = export_w4_layer(mod)
        assert exp["codes"].dtype == torch.int8
        assert int(exp["codes"].min()) >= -15 and int(exp["codes"].max()) <= 15
        assert torch.all((exp["codes"].abs() % 2) == 1)  # strictly odd mid-rise codes

    # Verify forward + backward flow cleanly through W4Linear
    x = torch.randn(2, 24, 80)
    lens = torch.tensor([24, 20])
    dst.train()
    enc, _ = dst.encode(x, lens)
    enc.pow(2).mean().backward()
    m0 = dst.get_submodule(dst.w4_layers[0])
    assert m0.w4_step.grad is not None and torch.isfinite(m0.w4_step.grad).all()


def test_fake_quant_rows_ste_zero_bloat_exact_match():
    from train.qat import QMAX, fake_quant_rows

    torch.manual_seed(41)
    x_raw = torch.randn(4, 17, 64, dtype=torch.float32)
    x_raw[0, 0] = 3.25  # constant row edge case
    x1 = x_raw.clone().requires_grad_(True)
    x2 = x_raw.clone().requires_grad_(True)

    # Reference formula (original autograd expression)
    xf = x1.float()
    hi = xf.amax(dim=-1, keepdim=True)
    lo = xf.amin(dim=-1, keepdim=True)
    half = 0.5 * hi - 0.5 * lo
    c = 0.5 * hi + 0.5 * lo
    inv = QMAX / half
    ok = (half > 0) & torch.isfinite(inv)
    q = torch.clamp(torch.round((xf - c) * torch.where(ok, inv, torch.zeros_like(inv))), -QMAX, QMAX)
    xq = torch.where(ok, q * (half / QMAX) + c, c)
    y_ref = xf + (xq - xf).detach()

    y_ste = fake_quant_rows(x2)
    assert torch.equal(y_ste, xq), "forward output must be bit-identical to engine xq"
    assert torch.allclose(y_ste, y_ref, atol=1e-6, rtol=0.0)

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_ste.backward(grad_out)
    assert torch.equal(x2.grad, x1.grad), "STE gradient must be bit-identical"
