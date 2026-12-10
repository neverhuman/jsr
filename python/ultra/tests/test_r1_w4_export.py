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
