#!/usr/bin/env python3
"""v6 Wave 1/3: Mid-Rise W4 PTQ & Offline FFN-Permutation Ablation + Exact INT8 Oracle Exporter.

Evaluates 4-bit weight quantization (`midrise` `q = 2u - 15` matching `ultra.r1-weights/v2`, or
`sym7`) on any R1/S/S24 PyTorch checkpoint with zero-runtime-cost offline FFN channel permutation
(`permute_ffn_pair`), comparing:
  - `fp32`: unquantized baseline
  - `w4_plain`: mid-rise W4 G=128/64 across encoder linears
  - `w4_perm`: offline FFN permutation + mid-rise W4 G=128/64 (0% runtime cost)
  - `w4_protect`: mid-rise W4 with post-SiLU layers (`ff1.w2`, `ff2.w2`, `conv.pw2`) kept W8/FP32

Can optionally emit an exact-oracle FP32-dequantized checkpoint (`--export-oracle-pt`) where every
quantized weight equals `(2*u - 15) * (delta / 2)` exactly, enabling 0-ULP cross-validation against
`ultra-engine`'s W4 `K2g` and INT8 oracle paths.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from train.asr import ASRModel, ModelConfig  # noqa: E402
from train.qat_w4 import (  # noqa: E402
    W4A8Linear,
    apply_w4_qat,
    permute_attention_v,
    permute_conv_module,
    permute_ffn_pair,
)


@torch.no_grad()
def apply_ffn_permutations(model: nn.Module, *, include_conv_att: bool = True) -> dict[str, int]:
    """Apply zero-runtime-cost offline channel permutations to every FFN, Conv, and Attention block."""
    counts = {"ffn": 0, "conv": 0, "att": 0}
    for mod in model.modules():
        if hasattr(mod, "w1") and hasattr(mod, "w2") and isinstance(mod.w1, nn.Linear) and isinstance(mod.w2, nn.Linear):
            if mod.w1.out_features == mod.w2.in_features:
                permute_ffn_pair(mod.w1, mod.w2)
                counts["ffn"] += 1
        elif include_conv_att and hasattr(mod, "pw1") and hasattr(mod, "dw") and hasattr(mod, "dnorm") and hasattr(mod, "pw2"):
            permute_conv_module(mod)
            counts["conv"] += 1
        elif include_conv_att and hasattr(mod, "qkv") and hasattr(mod, "out") and hasattr(mod, "h") and hasattr(mod, "kvh"):
            if mod.h == mod.kvh:
                permute_attention_v(mod)
                counts["att"] += 1
    return counts


@torch.no_grad()
def quantize_model_ptq(
    model: ASRModel,
    *,
    group_size: int = 128,
    mode: str = "midrise",
    permute_ffn: bool = True,
    skip_post_act: bool = False,
    quant_act: bool = True,
) -> tuple[ASRModel, dict]:
    """Return a deep-copied model with encoder linears replaced by `W4A8Linear` + reconstruction stats."""
    q_model = copy.deepcopy(model).eval()
    perm_counts = apply_ffn_permutations(q_model) if permute_ffn else {"ffn": 0, "conv": 0, "att": 0}
    # Snapshot pre-quantized weights for exact per-layer SNR measurement
    orig_weights = {
        name: mod.weight.detach().float().clone()
        for name, mod in q_model.named_modules()
        if isinstance(mod, nn.Linear)
    }
    replaced = apply_w4_qat(
        q_model,
        group_size=group_size,
        mode=mode,
        skip_post_act=skip_post_act,
    )
    sq_err = 0.0
    sq_sig = 0.0
    w4_params = 0
    post_act_err = 0.0
    post_act_sig = 0.0
    for name in replaced:
        mod = q_model.get_submodule(name)
        assert isinstance(mod, W4A8Linear)
        mod.quant_act = quant_act
        w_orig = orig_weights[name]
        _, q_ora, s_ora = mod.quantize_weight_codes()
        w_hat = (
            q_ora.float().view(mod.out_features, mod.n_groups, mod.eff_group)
            * s_ora.unsqueeze(-1)
        ).view_as(w_orig)
        err = float((w_orig - w_hat).pow(2).sum().item())
        sig = float(w_orig.pow(2).sum().item())
        sq_err += err
        sq_sig += sig
        w4_params += w_orig.numel()
        if any(k in name for k in ("ff1.w2", "ff2.w2", "conv.pw2")):
            post_act_err += err
            post_act_sig += sig

    total_params = sum(p.numel() for p in q_model.parameters())
    snr_db = 10.0 * float(torch.log10(torch.tensor(max(sq_sig, 1e-12) / max(sq_err, 1e-12))).item())
    post_snr_db = (
        10.0 * float(torch.log10(torch.tensor(max(post_act_sig, 1e-12) / max(post_act_err, 1e-12))).item())
        if post_act_sig > 0.0 else None
    )
    stats = {
        "mode": mode,
        "group_size": group_size,
        "permute_ffn": permute_ffn,
        "permuted_ffn_pairs": perm_counts["ffn"],
        "permuted_conv_blocks": perm_counts["conv"],
        "permuted_att_blocks": perm_counts["att"],
        "skip_post_act": skip_post_act,
        "replaced_layers": len(replaced),
        "w4_params": w4_params,
        "total_params": total_params,
        "w4_param_fraction": round(w4_params / max(1, total_params), 4),
        "weight_snr_db": round(snr_db, 3),
        "post_act_snr_db": round(post_snr_db, 3) if post_snr_db is not None else None,
        "est_w4_mb": round((w4_params * 0.5 + (total_params - w4_params) * 1.0) / 1e6, 2),
    }
    return q_model, stats


@torch.no_grad()
def export_dequant_oracle_state(q_model: ASRModel) -> dict[str, torch.Tensor]:
    """Fold every `W4A8Linear` back to a standard `nn.Linear` state dict with exact quantized weights."""
    sd: dict[str, torch.Tensor] = {}
    skip_prefixes: set[str] = set()
    for name, mod in q_model.named_modules():
        if isinstance(mod, W4A8Linear):
            _, q_ora, s_ora = mod.quantize_weight_codes()
            w_hat = (
                q_ora.float().view(mod.out_features, mod.n_groups, mod.eff_group)
                * s_ora.unsqueeze(-1)
            ).view(mod.out_features, mod.in_features)
            sd[f"{name}.weight"] = w_hat
            if mod.bias is not None:
                sd[f"{name}.bias"] = mod.bias.detach().cpu().clone()
            skip_prefixes.add(name + ".")
    for k, v in q_model.state_dict().items():
        if any(k.startswith(p) for p in skip_prefixes):
            continue
        sd[k] = v.detach().cpu().clone()
    return sd


@torch.no_grad()
def eval_greedy_dev(
    model: ASRModel,
    split: str,
    *,
    limit: int = 200,
    batch_size: int = 16,
    device: str = "cpu",
    chunk: int | None = None,
    tokenizer_file: str = "",
) -> dict:
    """Measure provisional greedy WER (`ultra.wer`) on a `dev-*` split (fail-closed on `test-*`)."""
    from train.data import Featurizer, collate
    from train.evaluate import check_split
    from train.tokenizer import Tokenizer, tokenizer_path
    from train.transducer import greedy_decode
    from ultra import libri
    from ultra.wer import corpus_wer

    check_split(split)
    dev_t = torch.device(device)
    model = model.to(dev_t).eval()
    tok = Tokenizer(tokenizer_file or tokenizer_path(model.cfg.vocab_rnnt - 1))
    feat = Featurizer(tok, tok)
    utts = libri.load_split(split, limit)
    exs = sorted((feat.example(u.uid, u.text, u.pcm) for u in utts), key=lambda e: e.seconds)
    refs: list[str] = []
    hyps_txt: list[str] = []
    for k in range(0, len(exs), batch_size):
        b = collate(exs[k : k + batch_size]).to(dev_t)
        enc, elens = model.encode(b.feats, b.feat_lens, chunk)
        enc_p = model.joiner.enc_proj(enc.float())
        hyps, _ = greedy_decode(model.predictor, model.joiner, enc_p, elens, max_symbols=8)
        for r, hyp_ids in zip(b.texts, hyps, strict=True):
            refs.append(r)
            hyps_txt.append(tok.decode(hyp_ids))
    w = corpus_wer(refs, hyps_txt)
    edits = w["sub"] + w["del"] + w["ins"]
    return {
        "split": split,
        "utts": len(exs),
        "wer_pct": w["wer"],
        "edits": edits,
        "words": w["ref_words"],
        "sub": w["sub"],
        "del": w["del"],
        "ins": w["ins"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="Input FP32 checkpoint (.pt)")
    ap.add_argument("--use-ema", action="store_true", help="Load EMA weights when present")
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--mode", default="midrise", choices=("midrise", "sym7"))
    ap.add_argument("--no-permute-ffn", action="store_true")
    ap.add_argument("--skip-post-act", action="store_true")
    ap.add_argument("--no-quant-act", action="store_true")
    ap.add_argument("--eval-split", default="", help="Optional dev-* split for greedy FP32 vs W4A8 WER check")
    ap.add_argument("--eval-limit", type=int, default=200)
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--export-oracle-pt", default="", help="Optional output .pt with exact quantized oracle weights")
    a = ap.parse_args()

    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    raw_cfg = ckpt.get("model_config") or ckpt["model_cfg"]
    cfg = ModelConfig.from_dict(raw_cfg)
    model = ASRModel(cfg).eval()
    src_sd = (ckpt.get("ema") or ckpt.get("ema_model") or ckpt["model"]) if a.use_ema else ckpt["model"]
    model.load_state_dict(src_sd, strict=True)

    q_model, stats = quantize_model_ptq(
        model,
        group_size=a.group_size,
        mode=a.mode,
        permute_ffn=not a.no_permute_ffn,
        skip_post_act=a.skip_post_act,
        quant_act=not a.no_quant_act,
    )
    if a.eval_split:
        stats["fp32_dev"] = eval_greedy_dev(model, a.eval_split, limit=a.eval_limit, batch_size=a.eval_batch, device=a.device)
        stats["w4_dev"] = eval_greedy_dev(q_model, a.eval_split, limit=a.eval_limit, batch_size=a.eval_batch, device=a.device)
        stats["wer_delta_pp"] = round(stats["w4_dev"]["wer_pct"] - stats["fp32_dev"]["wer_pct"], 3)
    if a.export_oracle_pt:
        ora_sd = export_dequant_oracle_state(q_model)
        out_ckpt = {
            "model": ora_sd,
            "ema": {k: v.clone() for k, v in ora_sd.items()},
            "model_config": cfg.to_dict(),
            "step": int(ckpt.get("step", 0)),
            "tokenizer_sha256": ckpt.get("tokenizer_sha256"),
            "w4_ptq_stats": stats,
        }
        os.makedirs(os.path.dirname(os.path.abspath(a.export_oracle_pt)), exist_ok=True)
        tmp = a.export_oracle_pt + ".tmp"
        torch.save(out_ckpt, tmp)
        os.replace(tmp, a.export_oracle_pt)
        stats["oracle_pt"] = a.export_oracle_pt
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
