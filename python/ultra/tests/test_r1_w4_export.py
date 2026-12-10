"""Unit tests for native W4-QAT `r1_w4_export.py` exporter (`codes: "w4"`)."""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import torch

from tools.r1_to_safetensors import read_safetensors, sha256_file
from tools.r1_w4_export import export_w4_checkpoint
from train.asr import PRESETS, ASRModel


def test_export_w4_checkpoint_produces_exact_odd_codes_and_strips_arpax(tmp_path):
    torch.manual_seed(7)
    cfg = dataclasses.replace(PRESETS["TINY"], qat="w4")
    model = ASRModel(cfg).eval()
    sd = dict(model.state_dict())
    sd["arpax_head.fc1.weight"] = torch.ones(4, 4)  # must be stripped

    ckpt_path = tmp_path / "w4_ckpt.pt"
    torch.save({"step": 150, "ema": sd, "model": sd, "model_config": cfg.to_dict()}, ckpt_path)

    assets = tmp_path / "assets"
    assets.mkdir()
    for fname in ("tokens.txt", "bpe.model", "mel_fbank.f32"):
        (assets / fname).write_bytes(b"stub-" + fname.encode())
    assets_arch = {
        "schema": "ultra.r1-weights/v1",
        "files": {
            "tokens": {"path": "tokens.txt", "sha256": sha256_file(str(assets / "tokens.txt"))},
            "bpe": {"path": "bpe.model", "sha256": sha256_file(str(assets / "bpe.model"))},
            "mel_fbank": {"path": "mel_fbank.f32", "sha256": sha256_file(str(assets / "mel_fbank.f32"))},
        },
        "features": {"sample_rate": 16000},
        "streaming": {},
        "decoder": {},
    }
    (assets / "arch.json").write_text(json.dumps(assets_arch))

    out = tmp_path / "out_w4"
    res = export_w4_checkpoint(str(ckpt_path), str(assets), str(out))
    assert res["w4_layers"] == len(model.w4_layers)

    arch = json.loads((out / "arch.json").read_text())
    assert arch["int8"]["codes"] == "w4"
    assert arch["int8"]["fp32_kinds"] == ["stem_c2", "stem_out", "enc_proj", "joiner_out"]

    fp32 = read_safetensors(str(out / "weights.safetensors"))
    assert not any("arpax" in k for k in fp32)
    assert not any(k.endswith(".w4_step") for k in fp32)

    import struct
    with open(out / "weights.int8.safetensors", "rb") as fh:
        (hdr_len,) = struct.unpack("<Q", fh.read(8))
        hdr = json.loads(fh.read(hdr_len))
        raw = fh.read()
    q_keys = [k for k in hdr if k != "__metadata__" and k.endswith(".q")]
    assert len(q_keys) == len(model.w4_layers)
    # Every non-zero padded code is strictly odd in [-15, 15]
    for qk in q_keys:
        spec = hdr[qk]
        assert spec["dtype"] == "I8"
        a, b = spec["data_offsets"]
        arr = np.frombuffer(raw[a:b], dtype=np.int8)
        assert int(arr.min()) >= -15 and int(arr.max()) <= 15
        nz = arr[arr != 0]
        assert np.all((np.abs(nz) % 2) == 1)


def test_w4_weight_lsq_exact_esser_gradients():
    """Verify exact Esser et al. (ICLR 2020) mid-rise LSQ forward and analytical dw/ds gradients."""
    import math

    from train.qat_w4 import UMAX, w4_codes, w4_weight_lsq

    w = torch.tensor([[0.034, -0.026, 0.25, -0.25]], dtype=torch.float32, requires_grad=True)
    s = torch.tensor([[0.01]], dtype=torch.float32, requires_grad=True)
    y = w4_weight_lsq(w, s)
    q_exp = w4_codes(w.detach(), s.detach())
    assert torch.equal(y.detach(), q_exp * s.detach())

    g_out = torch.tensor([[1.0, -2.0, 0.5, -0.5]])
    (y * g_out).sum().backward()

    # Interior (|w| <= 15*s): dw = g_out, ds = (q - w/s) * g_out (zero gain-collapse bias!)
    # Clipped  (|w| >  15*s): dw = 0,     ds = q * g_out
    assert torch.allclose(w.grad, torch.tensor([[1.0, -2.0, 0.0, 0.0]]), atol=1e-6)
    gscale = 1.0 / math.sqrt(w.shape[1] * UMAX)
    ds_raw = (
        (q_exp[0, 0] - w.detach()[0, 0] / 0.01) * 1.0
        + (q_exp[0, 1] - w.detach()[0, 1] / 0.01) * (-2.0)
        + q_exp[0, 2] * 0.5
        + q_exp[0, 3] * (-0.5)
    )
    assert torch.allclose(s.grad, torch.tensor([[ds_raw * gscale]]), atol=1e-5)


def test_export_w4_ffn_scope_mixed_int8(tmp_path):
    """Verify --w4-scope ffn emits FFN layers as W4 (listed in w4_layers) and att/conv as symmetric INT8."""
    torch.manual_seed(11)
    cfg = dataclasses.replace(PRESETS["TINY"], qat="w4")
    model = ASRModel(cfg).eval()
    sd = dict(model.state_dict())

    ckpt_path = tmp_path / "w4_ckpt.pt"
    torch.save({"step": 50, "ema": sd, "model": sd, "model_config": cfg.to_dict()}, ckpt_path)

    assets = tmp_path / "assets"
    assets.mkdir()
    for fname in ("tokens.txt", "bpe.model", "mel_fbank.f32"):
        (assets / fname).write_bytes(b"stub-" + fname.encode())
    assets_arch = {
        "schema": "ultra.r1-weights/v1",
        "files": {
            "tokens": {"path": "tokens.txt", "sha256": sha256_file(str(assets / "tokens.txt"))},
            "bpe": {"path": "bpe.model", "sha256": sha256_file(str(assets / "bpe.model"))},
            "mel_fbank": {"path": "mel_fbank.f32", "sha256": sha256_file(str(assets / "mel_fbank.f32"))},
        },
        "features": {"sample_rate": 16000},
        "streaming": {},
        "decoder": {},
    }
    (assets / "arch.json").write_text(json.dumps(assets_arch))

    out = tmp_path / "out_ffn"
    res = export_w4_checkpoint(str(ckpt_path), str(assets), str(out), w4_scope="ffn")
    assert res["w4_layers"] > 0
    assert res["int8_encoder_layers"] > 0
    assert res["w4_layers"] + res["int8_encoder_layers"] == len(model.w4_layers)

    arch = json.loads((out / "arch.json").read_text())
    assert arch["int8"]["codes"] == "w4"
    w4_layers = arch["int8"]["w4_layers"]
    assert len(w4_layers) == res["w4_layers"]
    assert all(("ff1" in nm or "ff2" in nm) for nm in w4_layers)

    out_none = tmp_path / "out_int8"
    res_none = export_w4_checkpoint(str(ckpt_path), str(assets), str(out_none), w4_scope="none")
    assert res_none["w4_layers"] == 0
    assert res_none["int8_encoder_layers"] == len(model.w4_layers)
    arch_none = json.loads((out_none / "arch.json").read_text())
    assert "codes" not in arch_none["int8"]
    assert "w4_layers" not in arch_none["int8"]

    # Pure FP32 checkpoint (no .w4_step keys) also exports cleanly with w4_scope="none"
    fp32_sd = {k: v for k, v in sd.items() if not k.endswith(".w4_step")}
    fp32_ckpt = tmp_path / "fp32_ckpt.pt"
    torch.save({"step": 50, "ema": fp32_sd, "model": fp32_sd, "model_config": cfg.to_dict()}, fp32_ckpt)
    out_fp32_none = tmp_path / "out_fp32_int8"
    res_fp32 = export_w4_checkpoint(str(fp32_ckpt), str(assets), str(out_fp32_none), w4_scope="none")
    assert res_fp32["w4_layers"] == 0
    assert res_fp32["int8_encoder_layers"] == len(model.w4_layers)
