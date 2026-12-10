#!/usr/bin/env python3
"""v6 Function-Preserving Depth Growth (`S-16 -> S-24`, exact step-0 identity).

Inserts new Conformer blocks into a pre-norm dense encoder (`post_block_norm=False`) by copying
inner weights from the preceding block and zero-initialising the four residual output projections
(`ff1.w2`, `att.out`, `conv.pw2`, `ff2.w2`), guaranteeing `grown(x) == parent(x)` bit-closely at
step 0 while preserving clean gradient flow on step 1.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import os

import torch

from train.asr import ASRModel, ModelConfig

RESIDUAL_OUT_SUFFIXES = (
    ".ff1.w2.weight",
    ".ff1.w2.bias",
    ".att.out.weight",
    ".att.out.bias",
    ".conv.pw2.weight",
    ".conv.pw2.bias",
    ".ff2.w2.weight",
    ".ff2.w2.bias",
)


def interleave_schedule(src_blocks: int, dst_blocks: int) -> list[tuple[int, bool]]:
    """Return `[(src_idx, is_inserted_identity), ...]` of length `dst_blocks` evenly interleaving
    inserted identity blocks across the network (e.g., 16 -> 24 inserts 1 identity block after
    every 2 source blocks)."""
    if dst_blocks < src_blocks or src_blocks <= 0:
        raise ValueError(f"cannot grow {src_blocks} -> {dst_blocks}")
    extra = dst_blocks - src_blocks
    if extra == 0:
        return [(i, False) for i in range(src_blocks)]
    plan: list[tuple[int, bool]] = []
    # Spread `extra` insertions evenly after blocks
    ins_after = {int(round((k + 1) * src_blocks / extra)) - 1 for k in range(extra)}
    # Guarantee exact count if rounding collided
    idx = src_blocks - 1
    while len(ins_after) < extra and idx >= 0:
        ins_after.add(idx)
        idx -= 1
    for i in range(src_blocks):
        plan.append((i, False))
        if i in ins_after:
            plan.append((i, True))
    while len(plan) < dst_blocks:
        plan.append((src_blocks - 1, True))
    return plan


def grow_state_dict(
    src_state: dict[str, torch.Tensor],
    src_cfg: ModelConfig,
    dst_blocks: int,
) -> tuple[dict[str, torch.Tensor], ModelConfig]:
    """Exact function-preserving depth growth of a dense pre-norm Conformer state dict."""
    enc = src_cfg.encoder
    if enc.family != "dense":
        raise ValueError(f"grow_depth only supports family='dense', got {enc.family!r}")
    if enc.post_block_norm:
        raise ValueError("exact identity growth requires pre-norm (post_block_norm=False)")

    plan = interleave_schedule(enc.n_blocks, dst_blocks)
    dst_cfg = dataclasses.replace(src_cfg, encoder=dataclasses.replace(enc, n_blocks=dst_blocks))
    dst_state: dict[str, torch.Tensor] = {}

    # Copy all non-block tensors verbatim
    block_prefix = "encoder.blocks."
    per_src: dict[int, list[tuple[str, torch.Tensor]]] = {i: [] for i in range(enc.n_blocks)}
    for k, v in src_state.items():
        if k.startswith(block_prefix):
            rest = k[len(block_prefix):]
            idx_str, _, sub = rest.partition(".")
            per_src[int(idx_str)].append((sub, v))
        else:
            dst_state[k] = v.clone()

    for dst_i, (src_i, is_inserted) in enumerate(plan):
        for sub, tensor in per_src[src_i]:
            dst_k = f"{block_prefix}{dst_i}.{sub}"
            if is_inserted and any(dst_k.endswith(sfx) for sfx in RESIDUAL_OUT_SUFFIXES):
                dst_state[dst_k] = torch.zeros_like(tensor)
            else:
                dst_state[dst_k] = tensor.clone()

    return dst_state, dst_cfg


def expand_v6_features_state_dict(
    src_state: dict[str, torch.Tensor],
    src_cfg: ModelConfig,
    *,
    in_channels: int = 1,
    side_dim: int = 0,
    spk_film_dim: int = 0,
) -> tuple[dict[str, torch.Tensor], ModelConfig]:
    """Function-preserving stem & conditioning upgrade to `Cochlea-V6` + `Spk-FiLM-16`.

    Copies channel-0 of `encoder.stem.c1.weight` verbatim and zero-initializes extra stem
    channels (`1..in_channels-1`), `encoder.side_proj`, and `encoder.spk_film.proj`, so at
    step 0 the upgraded model produces bit-close (`<1e-6`) identical states to the parent.
    """
    enc = src_cfg.encoder
    if in_channels < enc.in_channels:
        raise ValueError(f"cannot shrink in_channels {enc.in_channels} -> {in_channels}")
    dst_enc = dataclasses.replace(
        enc, in_channels=in_channels, side_dim=side_dim, spk_film_dim=spk_film_dim,
    )
    dst_cfg = dataclasses.replace(src_cfg, encoder=dst_enc)
    dst_state = {k: v.clone() for k, v in src_state.items()}

    if in_channels > enc.in_channels:
        w = dst_state["encoder.stem.c1.weight"]
        expanded = torch.zeros(
            (w.shape[0], in_channels, w.shape[2], w.shape[3]), dtype=w.dtype, device=w.device,
        )
        expanded[:, : w.shape[1], :, :] = w
        dst_state["encoder.stem.c1.weight"] = expanded

    if side_dim > 0 and "encoder.side_proj.weight" not in dst_state:
        dst_state["encoder.side_proj.weight"] = torch.zeros((enc.d_model, side_dim))
        dst_state["encoder.side_proj.bias"] = torch.zeros((enc.d_model,))

    if spk_film_dim > 0 and "encoder.spk_film.proj.weight" not in dst_state:
        dst_state["encoder.spk_film.proj.weight"] = torch.zeros((2 * enc.d_model, spk_film_dim))
        dst_state["encoder.spk_film.proj.bias"] = torch.zeros((2 * enc.d_model,))

    return dst_state, dst_cfg


def grow_model(
    src: ASRModel,
    dst_blocks: int,
    *,
    in_channels: int | None = None,
    side_dim: int | None = None,
    spk_film_dim: int | None = None,
) -> ASRModel:
    """Return a new `ASRModel` with `dst_blocks` (and optional v6 feature channels) matching `src`."""
    dst_state, dst_cfg = grow_state_dict(src.state_dict(), src.cfg, dst_blocks)
    ic = src.cfg.encoder.in_channels if in_channels is None else in_channels
    sd = src.cfg.encoder.side_dim if side_dim is None else side_dim
    sf = src.cfg.encoder.spk_film_dim if spk_film_dim is None else spk_film_dim
    if (ic, sd, sf) != (dst_cfg.encoder.in_channels, dst_cfg.encoder.side_dim, dst_cfg.encoder.spk_film_dim):
        dst_state, dst_cfg = expand_v6_features_state_dict(
            dst_state, dst_cfg, in_channels=ic, side_dim=sd, spk_film_dim=sf,
        )
    dst = ASRModel(dst_cfg)
    dst.load_state_dict(dst_state, strict=True)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--src", required=True, help="Source 16-block PyTorch checkpoint (.pt)")
    ap.add_argument("--out", required=True, help="Output 24-block PyTorch checkpoint (.pt)")
    ap.add_argument("--dst-blocks", type=int, default=24)
    ap.add_argument("--in-channels", type=int, default=None)
    ap.add_argument("--side-dim", type=int, default=None)
    ap.add_argument("--spk-film-dim", type=int, default=None)
    a = ap.parse_args()

    ckpt = torch.load(a.src, map_location="cpu", weights_only=False)
    raw_cfg = ckpt.get("model_config") or ckpt["model_cfg"]
    src_cfg = ModelConfig.from_dict(raw_cfg)
    src_state = ckpt.get("ema") or ckpt["model"]
    dst_state, dst_cfg = grow_state_dict(src_state, src_cfg, a.dst_blocks)
    ic = src_cfg.encoder.in_channels if a.in_channels is None else a.in_channels
    sd = src_cfg.encoder.side_dim if a.side_dim is None else a.side_dim
    sf = src_cfg.encoder.spk_film_dim if a.spk_film_dim is None else a.spk_film_dim
    if (ic, sd, sf) != (dst_cfg.encoder.in_channels, dst_cfg.encoder.side_dim, dst_cfg.encoder.spk_film_dim):
        dst_state, dst_cfg = expand_v6_features_state_dict(
            dst_state, dst_cfg, in_channels=ic, side_dim=sd, spk_film_dim=sf,
        )

    out_ckpt = {
        "model": dst_state,
        "ema": {k: v.clone() for k, v in dst_state.items()},
        "model_config": dst_cfg.to_dict(),
        "step": 0,
        "tokenizer_sha256": ckpt.get("tokenizer_sha256"),
        "grown_from": os.path.basename(a.src),
        "grown_src_blocks": src_cfg.encoder.n_blocks,
        "grown_dst_blocks": a.dst_blocks,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"
    torch.save(out_ckpt, tmp)
    os.replace(tmp, a.out)
    h = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    print(f"Grew {src_cfg.encoder.n_blocks} -> {a.dst_blocks} blocks: {a.out} (sha256={h})")


if __name__ == "__main__":
    main()
