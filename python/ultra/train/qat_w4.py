"""v6 W1: W4 quantisation-aware training, matched to the engine's `quant::w4` (mid-rise nibbles).

Weight rule (per output channel n, learned step s_n > 0, LSQ):
    u = clamp(round_half_even(w / (2 s_n) + 7.5), 0, 15)       a nibble
    q = 2u - 15                                                odd, in [-15, 15]
    w' = q * s_n
The engine stores q in the int8 panel layout (`codes: "w4"`), with scale = s_n and
wsum = f32(sum_k q) * s_n, and runs it through the W4 kernel bit-exactly (see
`crates/ultra-engine/src/quant/w4.rs`). Inputs are fake-quantised per row with the engine's
centred int8 rule (`train.qat.fake_quant_rows`).

Gradients: straight-through for w; LSQ for s_n (d w'/d s = q), scaled by
1 / sqrt(K * 15) (Esser et al. 2020). The step is initialised to max_k |w[n, k]| / 15, the
round-to-nearest rule of `PackedW4::quantize_rtn`, so step 0 equals the PTQ model.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from train.qat import fake_quant_rows

UMAX = 15.0
EPS = 1e-8
# Post-nonlinearity GEMMs (largest W4 error in H51 A-R2) that a mixed plan may keep int8.
POST_NONLINEAR_TAILS = ("ff1.w2", "ff2.w2", "conv.pw2")


def w4_codes(w: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
    """Odd integer codes q in [-15, 15] (as float) of a (n, k) weight under per-row step (n, 1)."""
    u = torch.clamp(torch.round(w / (2.0 * step) + 7.5), 0.0, UMAX)
    return 2.0 * u - UMAX


def _grad_scale(x: torch.Tensor, g: float) -> torch.Tensor:
    return (x - x * g).detach() + x * g


def w4_weight_lsq(w: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
    """w' = q * s with an STE for w and the LSQ gradient (q, scaled) for s."""
    wf = w.float()
    s = _grad_scale(step.float().clamp(min=EPS), 1.0 / math.sqrt(wf.shape[1] * UMAX))
    q = w4_codes(wf.detach(), s.detach())
    return (wf - wf.detach()) + q * s


class W4Linear(nn.Linear):
    """nn.Linear trained as the engine's W4 GEMM. Adds one parameter, `w4_step` (n, 1); the
    weight and bias keys are nn.Linear's, so fp32 checkpoints warm-start after `apply_w4`."""

    w4_step: nn.Parameter

    def init_step(self) -> None:
        s = self.weight.detach().float().abs().amax(dim=1, keepdim=True) / UMAX
        self.w4_step = nn.Parameter(s.clamp(min=EPS).to(self.weight.device))

    def effective_weight(self) -> torch.Tensor:
        return w4_weight_lsq(self.weight, self.w4_step)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            b = None if self.bias is None else self.bias.float()
            return F.linear(fake_quant_rows(x), self.effective_weight().float(), b)


def w4_targets(model: nn.Module, keep_int8: tuple[str, ...] = ()) -> list[str]:
    """Encoder Linears (not the stem) whose input width is a multiple of 8, minus any whose
    name ends with one of `keep_int8`. The joiner stays int8 (H51: most sensitive)."""
    out = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear) or not name.startswith("encoder."):
            continue
        if name.startswith("encoder.stem.") or mod.in_features % 8 != 0:
            continue
        if any(name.endswith(t) for t in keep_int8):
            continue
        out.append(name)
    return out


def apply_w4(model: nn.Module, keep_int8: tuple[str, ...] = ()) -> list[str]:
    """Turn the target Linears into W4Linear in place (step initialised by the RTN rule)."""
    names = w4_targets(model, keep_int8)
    mods = dict(model.named_modules())
    for n in names:
        m = mods[n]
        m.__class__ = W4Linear
        m.init_step()
    return names


def export_w4_layer(lin: W4Linear) -> dict[str, torch.Tensor]:
    """Engine tensors of one W4 layer: odd int8 codes (n, k), scale (n,), wsum (n,) computed
    in float32 exactly as `PackedW4::from_nibbles` does (f32(sum q) * s)."""
    with torch.no_grad():
        s = lin.w4_step.detach().float().clamp(min=EPS)
        q = w4_codes(lin.weight.detach().float(), s)
        qsum = q.sum(dim=1).to(torch.float32)
        return {"codes": q.to(torch.int8), "scale": s.squeeze(1), "wsum": qsum * s.squeeze(1)}
