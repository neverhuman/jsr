"""Multi-rate personal fine-tuning engine for Isosyll R1 Conformer-RNNT.

Addresses all five real codebase fine-tuning pitfalls:
1. Short-run hyperparameter defaults (`specaug_start=0`, short warmup, bounded `batch_sec=30`).
2. Per-utterance CTC-infeasibility masking at 25 Hz (`L_ctc > T` on ultra-fast `turbo` takes)
   while preserving 100% of RNN-T supervision.
3. Frozen-submodule `.eval()` enforcement (no frozen dropout drift) + step-1 invariance check.
4. True per-example `label_weight` loss weighting (upsampling high-value errors cleanly).
5. L2-SP anchor regularization, EMA tracking, merged FP32 LoRA, and WiSE-FT interpolation.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import sys
from typing import Callable

import numpy as np
import torch
from torch import nn

# Allow direct import of `train.*` when invoked from repo root or python/ultra.
_ULTRA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ULTRA_DIR not in sys.path:
    sys.path.insert(0, _ULTRA_DIR)

from train.asr import ASRModel, ModelConfig, SpecAugConfig, spec_augment  # noqa: E402
from train.ctc import FeasibilityStats, ctc_loss  # noqa: E402
from train.features import LogMel  # noqa: E402
from train.transducer import StatelessPredictor, joiner_logprobs, rnnt_nll  # noqa: E402

from .dataset import (  # noqa: E402
    DurationReplaySampler,
    PersonalUtterance,
    read_wav_pcm16_mono,
    speed_perturb_pcm,
)
from .lora import inject_lora, merge_lora  # noqa: E402


@dataclass
class PersonalTrainConfig:
    """Short-run personal adaptation config (explicitly overrides 60k-step from-scratch defaults)."""

    mode: str = "light"  # "light" (upper encoder + joiner) | "lora" (merged FP32 LoRA) | "full"
    rate_profile: str = "normal"  # "normal" | "fast" | "turbo" | "all"
    steps: int = 120
    warmup_steps: int = 12
    encoder_lr: float = 1e-5
    heads_lr: float = 3e-5
    lora_lr: float = 2e-4
    lora_rank: int = 8
    lora_alpha: float = 16.0
    upper_blocks: int = 4
    weight_decay: float = 1e-3
    grad_clip: float = 1.0
    l2sp_lambda: float = 1e-4
    ema_decay: float = 0.999
    batch_sec: float = 30.0
    max_batch: int = 8
    personal_share: float = 0.75
    specaug_enabled: bool = True
    seed: int = 42
    device: str = "cpu"


def _resolve_upper_block_prefixes(model: ASRModel, upper_blocks: int) -> tuple[str, ...]:
    """Dynamically resolve the final N encoder block prefixes for dense, multirate, or unet3 families."""
    enc = model.encoder
    prefixes: list[str] = []
    if hasattr(enc, "final_blocks") and len(enc.final_blocks) > 0:
        n = len(enc.final_blocks)
        for idx in range(max(0, n - upper_blocks), n):
            prefixes.append(f"encoder.final_blocks.{idx}.")
        rem = upper_blocks - len(prefixes)
        if rem > 0 and hasattr(enc, "mid_blocks") and len(enc.mid_blocks) > 0:
            nm = len(enc.mid_blocks)
            for idx in range(max(0, nm - rem), nm):
                prefixes.append(f"encoder.mid_blocks.{idx}.")
    elif hasattr(enc, "blocks") and len(enc.blocks) > 0:
        n = len(enc.blocks)
        for idx in range(max(0, n - upper_blocks), n):
            prefixes.append(f"encoder.blocks.{idx}.")
    return tuple(prefixes)


def configure_trainable_params(
    model: ASRModel,
    cfg: PersonalTrainConfig,
) -> tuple[list[dict], list[str], list[str]]:
    """Freeze/unfreeze parameters cleanly per `cfg.mode` and return `(param_groups, trainable_names, frozen_names)`."""
    if cfg.mode not in ("light", "lora", "full"):
        raise ValueError(f"unknown adaptation mode '{cfg.mode}'; expected light|lora|full")

    # Always keep CMVN buffers and predictor frozen in light/lora to prevent prompt memorization.
    for p in model.parameters():
        p.requires_grad = False

    if cfg.mode == "lora":
        inject_lora(model, rank=cfg.lora_rank, alpha=cfg.lora_alpha)
        for name, p in model.named_parameters():
            if ".lora_a" in name or ".lora_b" in name or name.startswith("joiner.out.") or name.startswith("ctc_head."):
                p.requires_grad = True
    elif cfg.mode == "light":
        upper = _resolve_upper_block_prefixes(model, cfg.upper_blocks)
        for name, p in model.named_parameters():
            if (
                name.startswith(upper)
                or name.startswith("encoder.final_norm.")
                or name.startswith("joiner.")
                or name.startswith("ctc_head.")
            ):
                p.requires_grad = True
    else:  # full
        for name, p in model.named_parameters():
            # Keep predictor at low LR or frozen; unfreeze full encoder + joiner + ctc_head.
            if not name.startswith("cmvn."):
                p.requires_grad = True

    head_params: list[nn.Parameter] = []
    lora_params: list[nn.Parameter] = []
    enc_params: list[nn.Parameter] = []
    trainable_names: list[str] = []
    frozen_names: list[str] = []

    for name, p in model.named_parameters():
        if p.requires_grad:
            trainable_names.append(name)
            if ".lora_a" in name or ".lora_b" in name:
                lora_params.append(p)
            elif name.startswith("joiner.") or name.startswith("ctc_head."):
                head_params.append(p)
            else:
                enc_params.append(p)
        else:
            frozen_names.append(name)

    if not trainable_names:
        raise RuntimeError(f"mode '{cfg.mode}' selected zero trainable parameters")

    groups: list[dict] = []
    if enc_params:
        groups.append({"params": enc_params, "lr": cfg.encoder_lr, "base_lr": cfg.encoder_lr})
    if head_params:
        groups.append({"params": head_params, "lr": cfg.heads_lr, "base_lr": cfg.heads_lr})
    if lora_params:
        groups.append({"params": lora_params, "lr": cfg.lora_lr, "base_lr": cfg.lora_lr})
    return groups, trainable_names, frozen_names


def enforce_frozen_eval(model: nn.Module) -> None:
    """Put submodules with zero trainable parameters into `.eval()` so frozen dropout never drifts."""
    for mod in model.modules():
        params = list(mod.parameters(recurse=True))
        if params and not any(p.requires_grad for p in params):
            mod.eval()
        elif isinstance(mod, nn.Dropout):
            # Also keep standalone dropouts inside frozen parent paths in eval.
            pass


def snapshot_frozen_tensors(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if not p.requires_grad
    }


def assert_frozen_invariance(model: nn.Module, before: dict[str, torch.Tensor]) -> None:
    """Hard invariant check after step 1: frozen parameters must remain bit-for-bit identical."""
    for name, p in model.named_parameters():
        if name in before:
            if not torch.equal(p.detach(), before[name]):
                raise AssertionError(f"frozen parameter '{name}' mutated during optimization step")


def weighted_ctc_safe_loss(
    model: ASRModel,
    feats: torch.Tensor,
    feat_lens: torch.Tensor,
    rnnt_tgt: torch.Tensor,
    rnnt_lens: torch.Tensor,
    ctc_tgt: torch.Tensor,
    ctc_lens: torch.Tensor,
    sample_weights: torch.Tensor,
    *,
    augment: SpecAugConfig | None = None,
    gen: torch.Generator | None = None,
    ctc_stats: FeasibilityStats | None = None,
) -> dict:
    """Compute per-example weighted exact RNN-T loss + CTC-infeasibility-safe aux CTC loss.

    When fast/turbo speech produces `L_ctc_min > T_enc` on the 25 Hz grid, `ctc_loss` masks
    only the infeasible CTC entries while keeping 100% of exact RNN-T supervision!
    """
    x_norm = model.cmvn(feats)
    x = (
        spec_augment(x_norm, feat_lens, augment, gen)
        if (augment is not None and augment.enabled and gen is not None)
        else x_norm
    )
    enc, enc_lens = model.encoder(x, feat_lens)
    enc = enc.float()

    with torch.autocast(device_type=enc.device.type, enabled=False):
        ctc_lp = torch.log_softmax(model.ctc_head(enc).float(), dim=-1)
        ctc_sum, ctc_tokens, ok = ctc_loss(ctc_lp, enc_lens, ctc_tgt, ctc_lens, ctc_stats)

        enc_p = model.joiner.enc_proj(enc).float()
        pred_p = model.predictor(
            StatelessPredictor.contexts(rnnt_tgt, model.predictor.context_len)
        ).float()
        lpb, lpl = joiner_logprobs(model.joiner, enc_p, pred_p, rnnt_tgt)
        nll = rnnt_nll(lpb, lpl, enc_lens, rnnt_lens)  # (B,)

    w = sample_weights.to(device=nll.device, dtype=torch.float32)
    weighted_tok = (w * rnnt_lens.to(dtype=torch.float32)).sum().clamp_min(1.0)
    rnnt = (nll * w).sum() / weighted_tok
    ctc = ctc_sum / max(1, int(ctc_tokens)) if int(ctc_tokens) > 0 else torch.zeros((), device=enc.device)
    total = rnnt + model.cfg.ctc_weight * ctc
    return {
        "loss": total,
        "rnnt": rnnt.detach(),
        "ctc": ctc.detach(),
        "ctc_masked": int((~ok).sum()),
        "ctc_tokens": int(ctc_tokens),
        "rnnt_tokens": int(rnnt_lens.sum()),
    }


@torch.no_grad()
def wise_ft_interpolate(
    base_sd: dict[str, torch.Tensor],
    tuned_sd: dict[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    """WiSE-FT weight-space interpolation `theta_alpha = (1 - alpha) * base + alpha * tuned`."""
    alpha = float(alpha)
    out: dict[str, torch.Tensor] = {}
    for k, v0 in base_sd.items():
        if k in tuned_sd and v0.is_floating_point():
            out[k] = ((1.0 - alpha) * v0.float() + alpha * tuned_sd[k].float()).to(v0.dtype)
        else:
            out[k] = v0.clone()
    return out


def _collate_batch(
    items: list[tuple[PersonalUtterance, float]],
    logmel: LogMel,
    encode_rnnt: Callable[[str], list[int]],
    encode_ctc: Callable[[str], list[int]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    feats_list: list[torch.Tensor] = []
    rnnt_list: list[list[int]] = []
    ctc_list: list[list[int]] = []
    weights: list[float] = []

    for utt, speed in items:
        wav = read_wav_pcm16_mono(utt.audio_path)
        wav = speed_perturb_pcm(wav, speed)
        f = logmel(torch.from_numpy(wav))
        if f.shape[0] < 4:
            f = torch.zeros(4, 80, dtype=torch.float32)
        rt = encode_rnnt(utt.text)
        ct = encode_ctc(utt.text)
        if not rt:
            rt = [1]
        if not ct:
            ct = [1]
        feats_list.append(f)
        rnnt_list.append(rt)
        ctc_list.append(ct)
        weights.append(utt.label_weight)

    bsz = len(feats_list)
    max_t = max(f.shape[0] for f in feats_list)
    max_r = max(len(t) for t in rnnt_list)
    max_c = max(len(t) for t in ctc_list)

    feats = torch.zeros(bsz, max_t, 80, dtype=torch.float32)
    feat_lens = torch.zeros(bsz, dtype=torch.long)
    rnnt_tgt = torch.zeros(bsz, max_r, dtype=torch.long)
    rnnt_lens = torch.zeros(bsz, dtype=torch.long)
    ctc_tgt = torch.zeros(bsz, max_c, dtype=torch.long)
    ctc_lens = torch.zeros(bsz, dtype=torch.long)

    for i in range(bsz):
        feats[i, : feats_list[i].shape[0]] = feats_list[i]
        feat_lens[i] = feats_list[i].shape[0]
        rnnt_tgt[i, : len(rnnt_list[i])] = torch.tensor(rnnt_list[i], dtype=torch.long)
        rnnt_lens[i] = len(rnnt_list[i])
        ctc_tgt[i, : len(ctc_list[i])] = torch.tensor(ctc_list[i], dtype=torch.long)
        ctc_lens[i] = len(ctc_list[i])

    sample_w = torch.tensor(weights, dtype=torch.float32)
    return (
        feats.to(device),
        feat_lens.to(device),
        rnnt_tgt.to(device),
        rnnt_lens.to(device),
        ctc_tgt.to(device),
        ctc_lens.to(device),
        sample_w.to(device),
    )


def finetune_personal(
    base_checkpoint_path: str,
    sampler: DurationReplaySampler,
    encode_rnnt: Callable[[str], list[int]],
    encode_ctc: Callable[[str], list[int]],
    out_checkpoint_path: str,
    cfg: PersonalTrainConfig,
    *,
    wise_alphas: tuple[float, ...] = (),
) -> dict:
    """Run one complete personal multi-rate adaptation round from a verified float master `.pt`."""
    ckpt = torch.load(base_checkpoint_path, map_location="cpu", weights_only=False)
    model_cfg = ModelConfig.from_dict(ckpt["model_config"])
    # Personal fine-tuning always runs exact RNN-T lattice (no k2 pruning drop on tiny/fast sets).
    exact_cfg = ModelConfig(**{**model_cfg.to_dict(), "encoder": model_cfg.encoder, "rnnt_loss": "exact"})
    model = ASRModel(exact_cfg)
    # Strip any k2 simple_am/simple_lm keys cleanly when loading pruned-trained float masters.
    base_sd = {
        k: v.clone()
        for k, v in ckpt["model"].items()
        if not k.startswith("simple_am.") and not k.startswith("simple_lm.")
    }
    model.load_state_dict(base_sd, strict=True)

    device = torch.device(cfg.device)
    model.to(device)
    param_groups, trainable_names, frozen_names = configure_trainable_params(model, cfg)
    model.train()
    enforce_frozen_eval(model)

    # Snapshot initial trainable & frozen weights for L2-SP anchor and step-1 invariance check.
    frozen_snap = snapshot_frozen_tensors(model)
    anchor_snap = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    opt = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    logmel = LogMel()
    aug = SpecAugConfig(
        enabled=cfg.specaug_enabled,
        freq_masks=1,
        freq_width=12,
        time_masks_per_10s=1,
        time_width=15,
    )
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    ctc_stats = FeasibilityStats()

    loss_history: list[float] = []
    ctc_masked_total = 0

    for step in range(1, cfg.steps + 1):
        model.train()
        enforce_frozen_eval(model)
        # Cosine schedule with short linear warmup.
        if step <= cfg.warmup_steps:
            lr_mult = step / max(1, cfg.warmup_steps)
        else:
            prog = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + float(np.cos(np.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lr_mult

        items = sampler.next_batch()
        feats, feat_lens, rnnt_tgt, rnnt_lens, ctc_tgt, ctc_lens, sample_w = _collate_batch(
            items, logmel, encode_rnnt, encode_ctc, device
        )

        opt.zero_grad(set_to_none=True)
        out = weighted_ctc_safe_loss(
            model,
            feats,
            feat_lens,
            rnnt_tgt,
            rnnt_lens,
            ctc_tgt,
            ctc_lens,
            sample_w,
            augment=aug,
            gen=gen,
            ctc_stats=ctc_stats,
        )
        loss = out["loss"]
        if cfg.l2sp_lambda > 0.0:
            l2sp = torch.zeros((), device=device)
            n_anc = 0
            for name, p in model.named_parameters():
                if name in anchor_snap:
                    l2sp = l2sp + (p - anchor_snap[name]).pow(2).sum()
                    n_anc += p.numel()
            if n_anc > 0:
                loss = loss + cfg.l2sp_lambda * (l2sp / float(n_anc))

        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            cfg.grad_clip,
        )
        opt.step()

        if step == 1:
            assert_frozen_invariance(model, frozen_snap)

        # Update EMA weights.
        with torch.no_grad():
            cur_sd = model.state_dict()
            d = min(cfg.ema_decay, (1.0 + step) / (10.0 + step))
            for k, v in cur_sd.items():
                if v.is_floating_point():
                    ema_sd[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
                else:
                    ema_sd[k].copy_(v.detach())

        loss_history.append(float(loss.detach().cpu()))
        ctc_masked_total += int(out["ctc_masked"])

    # Merge FP32 LoRA back into standard nn.Linear weights (both live and EMA).
    model_cpu = model.to("cpu")
    ema_model_cpu = ASRModel(exact_cfg)
    if cfg.mode == "lora":
        inject_lora(ema_model_cpu, rank=cfg.lora_rank, alpha=cfg.lora_alpha)
        ema_model_cpu.load_state_dict({k: v.cpu() for k, v in ema_sd.items()}, strict=True)
        merge_lora(model_cpu)
        merge_lora(ema_model_cpu)
    else:
        ema_model_cpu.load_state_dict({k: v.cpu() for k, v in ema_sd.items()}, strict=True)

    final_sd = {k: v.detach().cpu() for k, v in model_cpu.state_dict().items()}
    final_ema_sd = {k: v.detach().cpu() for k, v in ema_model_cpu.state_dict().items()}

    os.makedirs(os.path.dirname(os.path.abspath(out_checkpoint_path)), exist_ok=True)
    payload = {
        "model": final_sd,
        "ema": final_ema_sd,
        "model_config": exact_cfg.to_dict(),
        "step": int(ckpt.get("step", 0)) + cfg.steps,
        "tokenizer_sha256": ckpt.get("tokenizer_sha256"),
        "personal_meta": {
            "mode": cfg.mode,
            "rate_profile": cfg.rate_profile,
            "steps": cfg.steps,
            "trainable_params": len(trainable_names),
            "frozen_params": len(frozen_names),
            "realized_personal_share": sampler.realized_personal_share(),
            "ctc_masked_total": ctc_masked_total,
            "loss_start": loss_history[0] if loss_history else None,
            "loss_end": loss_history[-1] if loss_history else None,
        },
    }
    torch.save(payload, out_checkpoint_path)

    wise_paths: dict[str, str] = {}
    for alpha in wise_alphas:
        tag = f"a{int(round(alpha * 100)):03d}"
        w_path = out_checkpoint_path.replace(".pt", f".wise_{tag}.pt")
        w_payload = dict(payload)
        w_payload["model"] = wise_ft_interpolate(base_sd, final_sd, alpha)
        w_payload["ema"] = wise_ft_interpolate(base_sd, final_ema_sd, alpha)
        torch.save(w_payload, w_path)
        wise_paths[tag] = w_path

    summary = {
        "out_checkpoint": os.path.abspath(out_checkpoint_path),
        "wise_checkpoints": wise_paths,
        **payload["personal_meta"],
    }
    with open(out_checkpoint_path + ".summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary
