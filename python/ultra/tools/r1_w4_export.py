"""Export a v6 W4-QAT checkpoint (`W4Linear` with `*.w4_step`) directly to `ultra-engine` W4.

Writes an `ultra.r1-weights/v1` directory with `weights.safetensors` + `weights.int8.safetensors`
carrying exact odd mid-rise W4 codes `q in {-15, -13, ..., +15}` packed into the engine's
`NR=16, KG=4` panel layout (`codes: "w4"`), preserving the exact learned LSQ `w4_step` scales.
Training-only heads (`arpax_*`) are stripped cleanly for 0.00% live inference overhead.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import numpy as np
import torch

from tools.r1_to_safetensors import (
    SCHEMA,
    ConvertError,
    sha256_file,
    source_identity,
    write_safetensors,
)
from train.arpax_hook import strip_arpax_keys
from train.qat_w4 import EPS, w4_codes

INT8_LAYOUT = (
    "ultra-engine/packed-i8 v1: panels NR=16, K groups of 4, per-channel symmetric weights, wsum"
)
FP32_KINDS_W4 = ["stem_c2", "stem_out", "enc_proj", "joiner_out"]
_TAIL = {
    "ff1.w1": "ff1_w1",
    "ff1.w2": "ff1_w2",
    "att.qkv": "qkv",
    "att.out": "att_out",
    "conv.pw1": "pw1",
    "conv.pw2": "pw2",
    "ff2.w1": "ff2_w1",
    "ff2.w2": "ff2_w2",
}


def engine_name(torch_name: str, enc: dict) -> str:
    """Engine layer name (`Model::linears_named`) of a quantized torch Linear."""
    special = {
        "encoder.pair": "pair",
        "encoder.restore": "restore",
        "joiner.enc_proj": "enc_proj",
        "joiner.out": "joiner_out",
    }
    if torch_name in special:
        return special[torch_name]
    parts = torch_name.split(".")
    group, idx, tail = parts[1], int(parts[2]), ".".join(parts[3:])
    lower = enc["lower_blocks"] if enc.get("family") == "multirate" else enc["n_blocks"]
    base = {"blocks": 0, "mid_blocks": lower, "final_blocks": lower + enc.get("middle_blocks", 0)}[group]
    return f"blocks.{base + idx}.{_TAIL[tail]}"


def pack_panels(codes: np.ndarray) -> np.ndarray:
    """(n, k) int8 codes -> the engine's int8 panel layout [panel][k/4][16 cols][4]."""
    n, k = codes.shape
    kp, panels = (k + 3) // 4 * 4, (n + 15) // 16
    c = np.zeros((panels * 16, kp), dtype=np.int8)
    c[:n, :k] = codes
    return np.ascontiguousarray(c.reshape(panels, 16, kp // 4, 4).transpose(0, 2, 1, 3)).reshape(-1)


def _is_w4_prefix(prefix: str, w4_scope: str) -> bool:
    if w4_scope == "all":
        return True
    if w4_scope == "ffn":
        return ".ff1." in prefix or ".ff2." in prefix
    if w4_scope == "none":
        return False
    raise ConvertError(f"unsupported w4_scope={w4_scope!r}; expected 'all', 'ffn', or 'none'")


def export_w4_checkpoint(
    ckpt_path: str,
    assets_dir: str,
    out_dir: str,
    *,
    use_ema: bool = True,
    w4_scope: str = "all",
) -> dict:
    """Convert a W4-QAT `.pt` checkpoint + asset dir (`arch.json`, `bpe.model`, `tokens.txt`,
    `mel_fbank.f32`) into a native `ultra-engine` `codes: "w4"` directory."""
    if os.path.exists(out_dir) and os.listdir(out_dir):
        raise ConvertError(f"{out_dir} is not empty; outputs go to a fresh directory")

    ckpt_sha = sha256_file(ckpt_path)
    p = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    key = "ema" if (use_ema and "ema" in p) else "model"
    raw_sd: dict[str, torch.Tensor] = strip_arpax_keys(p[key])
    cfg = p["model_config"]
    enc = {
        **{
            "post_block_norm": True,
            "family": "dense",
            "lower_blocks": 4,
            "middle_blocks": 10,
            "final_blocks": 2,
        },
        **cfg["encoder"],
    }

    with open(os.path.join(assets_dir, "arch.json")) as fh:
        assets_arch = json.load(fh)

    w4_prefixes = sorted(k[: -len(".w4_step")] for k in raw_sd if k.endswith(".w4_step"))
    if not w4_prefixes:
        if w4_scope != "none":
            raise ConvertError(f"{ckpt_path} ({key}) contains no *.w4_step tensors (not a W4-QAT checkpoint)")
        # Pure FP32 checkpoint with --w4-scope none: pack all 8 encoder block GEMMs/block as symmetric INT8.
        _ENC_SUFFIXES = (".ff1.w1", ".ff1.w2", ".ff2.w1", ".ff2.w2", ".att.qkv", ".att.out", ".conv.pw1", ".conv.pw2")
        w4_prefixes = sorted(
            k[: -len(".weight")]
            for k in raw_sd
            if k.startswith("encoder.blocks.") and k.endswith(".weight") and k[: -len(".weight")].endswith(_ENC_SUFFIXES)
        )
        if not w4_prefixes:
            raise ConvertError(f"{ckpt_path} ({key}) contains no encoder block GEMM weights to quantize")

    fp32: dict[str, np.ndarray] = {}
    q8: dict[str, np.ndarray] = {}

    for k, v in raw_sd.items():
        if k.endswith(".w4_step"):
            continue
        fp32[k] = v.detach().float().cpu().numpy()

    dh = enc["d_model"] // enc["n_heads"]
    fp32["engine.rope_inv_freq"] = (
        1.0 / (10000 ** (torch.arange(0, dh, 2, dtype=torch.float32) / dh))
    ).numpy()

    w4_engine_names: list[str] = []
    int8_engine_names: list[str] = []
    for prefix in w4_prefixes:
        w = raw_sd[f"{prefix}.weight"].detach().float().cpu()
        nm = engine_name(prefix, enc)
        if _is_w4_prefix(prefix, w4_scope):
            s = raw_sd[f"{prefix}.w4_step"].detach().float().cpu().clamp(min=EPS)
            if s.ndim == 1:
                s = s.unsqueeze(1)
            q = w4_codes(w, s).to(torch.int8).numpy()
            scale = s.squeeze(1).numpy().astype("<f4")
            w4_engine_names.append(nm)
        else:
            max_abs = w.abs().amax(dim=1).clamp(min=1e-8)
            scale_t = max_abs / 127.0
            q = torch.round(w / scale_t.unsqueeze(1)).clamp(-127, 127).to(torch.int8).numpy()
            scale = scale_t.numpy().astype("<f4")
            int8_engine_names.append(nm)
        n = q.shape[0]
        panels = (n + 15) // 16
        pad = lambda v: np.concatenate([v.astype("<f4"), np.zeros(panels * 16 - n, "<f4")])
        qsum = q.astype(np.int64).sum(axis=1).astype(np.float32)
        q8[f"{nm}.q"] = pack_panels(q)
        q8[f"{nm}.scale"] = pad(scale)
        q8[f"{nm}.wsum"] = pad(qsum * scale)
        # Keep dequantized weight in weights.safetensors for fp32 oracle / integrity checks.
        fp32[f"{prefix}.weight"] = (q.astype(np.float32) * scale[:, None]).astype("<f4")

    os.makedirs(out_dir, exist_ok=True)
    wpath = os.path.join(out_dir, "weights.safetensors")
    write_safetensors(
        wpath,
        fp32,
        {"schema": SCHEMA, "checkpoint_sha256": ckpt_sha, "weights_source": key},
    )
    wsha = sha256_file(wpath)

    ipath = os.path.join(out_dir, "weights.int8.safetensors")
    write_safetensors(
        ipath,
        q8,
        {"layout": INT8_LAYOUT, "source_weights_sha256": wsha, "checkpoint_sha256": ckpt_sha},
    )
    isha = sha256_file(ipath)

    files: dict[str, dict[str, str]] = {
        "weights": {"path": "weights.safetensors", "sha256": wsha},
        "weights_int8": {"path": "weights.int8.safetensors", "sha256": isha},
    }
    for asset_key in ("tokens", "bpe", "mel_fbank"):
        name = assets_arch["files"][asset_key]["path"]
        dst_asset = os.path.join(out_dir, name)
        if asset_key == "mel_fbank":
            fb_key = "mel_fbank_ema" if (use_ema and "mel_fbank_ema" in p) else ("mel_fbank" if "mel_fbank" in p else None)
            if fb_key is not None:
                p[fb_key].detach().float().cpu().contiguous().numpy().astype("<f4").tofile(dst_asset)
            else:
                shutil.copyfile(os.path.join(assets_dir, name), dst_asset)
        else:
            shutil.copyfile(os.path.join(assets_dir, name), dst_asset)
        files[asset_key] = {"path": name, "sha256": sha256_file(dst_asset)}

    arch = dict(assets_arch)
    arch["schema"] = SCHEMA
    arch["model"] = {
        "family": enc["family"],
        "config": cfg,
        "encoder": enc,
        "checkpoint_step": int(p.get("step", -1)),
        "tensors": len(fp32),
        "engine_tensors": ["engine.rope_inv_freq"],
        "params": int(sum(v.size for v in fp32.values())),
    }
    arch["source"] = {
        "checkpoint": os.path.abspath(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "tokenizer_sha256": p.get("tokenizer_sha256"),
        "weights_source": key,
    }
    arch["files"] = files
    arch["features"] = dict(assets_arch.get("features", {}))
    arch["features"]["cmvn"] = {
        "mean": fp32["cmvn.mean"].tolist(),
        "istd": fp32["cmvn.istd"].tolist(),
    }
    int8_meta: dict = {
        "layout": INT8_LAYOUT,
        "source_weights_sha256": wsha,
        "fp32_kinds": list(FP32_KINDS_W4),
        "self_contained": False,
        "weights": (
            "per-output-channel symmetric int8 (|q| <= 127), scale = max|w| / 127"
            if not w4_engine_names
            else (
                "mid-rise 4-bit odd codes {-15,-13,...,+15} x learned LSQ w4_step (v6 W4-QAT)"
                if not int8_engine_names
                else "w4_layers: mid-rise 4-bit odd codes x LSQ w4_step; other encoder layers: symmetric int8"
            )
        ),
        "activations": "per-row centred dynamic int8 at inference time",
        "producer": "r1_w4_export.py",
    }
    if w4_engine_names:
        int8_meta["codes"] = "w4"
        if int8_engine_names:
            int8_meta["w4_layers"] = sorted(w4_engine_names)
    arch["int8"] = int8_meta
    arch["converter"] = {"tool": "python/ultra/tools/r1_w4_export.py", **source_identity()}
    with open(os.path.join(out_dir, "arch.json"), "w") as fh:
        json.dump(arch, fh, indent=1)
    return {
        "out": out_dir,
        "w4_layers": len(w4_engine_names),
        "int8_encoder_layers": len(int8_engine_names),
        "weights_int8_sha256": isha,
        "files": files,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--assets", required=True, help="Existing ultra.r1-weights dir for tokens/bpe/fbank/arch")
    ap.add_argument("--out", required=True)
    ap.add_argument("--use-model", action="store_true", help="Export raw model weights instead of EMA")
    ap.add_argument(
        "--w4-scope",
        choices=("all", "ffn", "none"),
        default="all",
        help="Which encoder layers use 4-bit W4 ('all' = all 8 GEMMs/block; 'ffn' = FFNs W4 + att/conv INT8; 'none' = all INT8)",
    )
    a = ap.parse_args()
    res = export_w4_checkpoint(a.checkpoint, a.assets, a.out, use_ema=not a.use_model, w4_scope=a.w4_scope)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
