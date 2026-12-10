"""v6 W4A8 Quantization-Aware Training (LSQ), Offline FFN Channel Permutation & Exact INT8 Oracle.

Supports both 4-bit contracts discussed across the v6 program:
  - `midrise` (`ultra.n4/v1` / W1 default): 16 levels `u in 0..15`, `q = 2*u - 15 in {-15,-13,...,15}`,
    `w_hat = q * (delta / 2)`. Exact INT8 code (`|q| <= 15 <= 127`), so every midrise W4 model runs
    bit-identically on today's INT8 engine as a permanent 0-ULP accuracy oracle!
  - `sym7` (`w4a8g`): 15 levels `u in 1..15`, `q = u - 8 in {-7..+7}`, `w_hat = q * delta`.

Also implements:
  - Groupwise (`G = 128` or `64`) or per-row (`G = 0`) LSQ learned scales with optimal MSE init.
  - Zero-runtime-cost offline FFN hidden-channel permutation (`permute_ffn_pair`) that sorts hidden
    channels by outlier energy so groupwise `G=128` scales isolate heavy-tailed post-SiLU channels
    without changing the mathematical function (`W2 P^T sigma(P W1 x) == W2 sigma(W1 x)`).
  - Function-matching KD loss (`kd_qat_loss`) keeping joiner/LM/reranker calibration intact.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from train.qat import fake_quant_rows

UMAX = 15.0
EPS = 1e-8
# Post-nonlinearity GEMMs (largest W4 error in H51 A-R2) that a mixed plan may keep int8.
POST_NONLINEAR_TAILS = ("ff1.w2", "ff2.w2", "conv.pw2")


def w4_codes(w: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
    """Odd integer codes q in [-15, 15] (as float) of a (n, k) weight under per-row step (n, 1)."""
    u = torch.clamp(torch.round(w / (2.0 * step) + 7.5), 0.0, UMAX)
    return 2.0 * u - UMAX


def _grad_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    y = x
    y_grad = x * scale
    return (y - y_grad).detach() + y_grad


def w4_weight_lsq(w: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
    """w' = q * s with exact Esser et al. (ICLR 2020) mid-rise LSQ gradients.

    Forward: exact odd mid-rise W4 `w' = q * s` (`q in {-15,-13,...,15}`).
    Backward:
      - Interior (`|w| <= 15*s`): `dw'/dw = 1` (STE), `dw'/ds = q - w/s` (pure rounding-error
        gradient in `[-1, +1]`, preventing row-gain collapse to `s -> 0`).
      - Clipped  (`|w| >  15*s`): `dw'/dw = 0`, `dw'/ds = q` (`+-15`).
    """
    wf = w.float()
    s = _grad_scale(step.float().clamp(min=EPS), 1.0 / math.sqrt(wf.shape[1] * UMAX))
    v = (wf / s).clamp(-UMAX, UMAX)
    q = w4_codes(wf.detach(), s.detach())
    return s * ((v - v.detach()) + q)


class W4Linear(nn.Linear):
    """nn.Linear trained as the engine's exact per-row W4 GEMM (`codes: "w4"`).

    Adds one parameter, `w4_step` (n, 1); weight and bias keys stay identical to `nn.Linear`,
    so fp32 checkpoints warm-start cleanly via `load_init_state` (followed by `reinit_w4_steps`).
    """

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
    """Encoder Linears (not the stem) whose input width is a multiple of 8, minus `keep_int8`."""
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
    """Turn target encoder Linears into `W4Linear` in place (RTN step init matching `PackedW4`)."""
    names = w4_targets(model, keep_int8)
    mods = dict(model.named_modules())
    for n in names:
        m = mods[n]
        m.__class__ = W4Linear
        m.init_step()
    return names


def reinit_w4_steps(model: nn.Module) -> int:
    """Re-initialize every `W4Linear.w4_step` from its loaded FP32 weights (step-0 == exact RTN)."""
    count = 0
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, W4Linear):
                s = m.weight.detach().float().abs().amax(dim=1, keepdim=True) / UMAX
                m.w4_step.copy_(s.clamp(min=EPS).to(m.w4_step.device, dtype=m.w4_step.dtype))
                count += 1
    return count


def export_w4_layer(lin: W4Linear) -> dict[str, torch.Tensor]:
    """Engine tensors of one W4 layer: odd int8 codes (n, k), scale (n,), wsum (n,)."""
    with torch.no_grad():
        s = lin.w4_step.detach().float().clamp(min=EPS)
        q = w4_codes(lin.weight.detach().float(), s)
        qsum = q.sum(dim=1).to(torch.float32)
        return {"codes": q.to(torch.int8), "scale": s.squeeze(1), "wsum": qsum * s.squeeze(1)}


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return (x.round() - x).detach() + x


def _ste_floor(x: torch.Tensor) -> torch.Tensor:
    return (x.floor() - x).detach() + x


def quantize_activation_a8_ste(x: torch.Tensor) -> torch.Tensor:
    """Per-row centred symmetric INT8 activation STE matching `ultra-engine` (`|a| <= 127`)."""
    x_f = x.float()
    lo = x_f.amin(dim=-1, keepdim=True)
    hi = x_f.amax(dim=-1, keepdim=True)
    c = 0.5 * (hi + lo)
    half = (0.5 * (hi - lo)).clamp(min=1e-8)
    s = half / 127.0
    a = _ste_round(((x_f - c) / s).clamp(-127.0, 127.0))
    return (a * s + c).to(dtype=x.dtype)


def init_w4_delta_mse(
    w: torch.Tensor,
    group_size: int = 128,
    mode: str = "midrise",
    col_energy: torch.Tensor | None = None,
) -> torch.Tensor:
    """1-D grid search over `c in [0.5, 1.0]` minimising per-group/per-row W4 reconstruction MSE
    (optionally weighted by input channel energy `E[x_j^2]` for exact output-MSE optimality)."""
    out_f, in_f = w.shape
    w_f = w.detach().float()
    g = in_f if group_size <= 0 else group_size
    if in_f % g != 0:
        raise ValueError(f"in_features {in_f} not divisible by group_size {g}")
    n_g = in_f // g
    wg = w_f.view(out_f, n_g, g)
    ce = (
        col_energy.detach().float().to(w.device).view(1, n_g, g).clamp(min=1e-12)
        if col_energy is not None
        else None
    )
    amax = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
    best_delta = amax / (7.5 if mode == "midrise" else 7.0)
    best_err = torch.full((out_f, n_g, 1), float("inf"), device=w.device)

    for step in range(11):
        c = 0.5 + 0.05 * step
        delta = (c * amax) / (7.5 if mode == "midrise" else 7.0)
        if mode == "midrise":
            u = torch.floor(wg / delta + 8.0).clamp(0.0, 15.0)
            w_hat = (2.0 * u - 15.0) * (0.5 * delta)
        elif mode == "sym7":
            q = torch.round(wg / delta).clamp(-7.0, 7.0)
            w_hat = q * delta
        else:
            raise ValueError(f"unknown W4 mode {mode!r}")
        diff2 = (wg - w_hat).pow(2)
        err = (diff2 * ce).mean(dim=-1, keepdim=True) if ce is not None else diff2.mean(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_delta = torch.where(better, delta, best_delta)
    return best_delta.squeeze(-1)  # (out_f, n_g)


class W4A8Linear(nn.Module):
    """LSQ W4A8 linear layer with exact INT8 oracle export (`midrise` or `sym7`)."""

    def __init__(
        self,
        src: nn.Linear,
        *,
        group_size: int = 128,
        mode: str = "midrise",
        quant_act: bool = True,
        col_energy: torch.Tensor | None = None,
    ):
        super().__init__()
        if mode not in ("midrise", "sym7"):
            raise ValueError(f"unknown W4 mode {mode!r}")
        self.in_features = src.in_features
        self.out_features = src.out_features
        self.group_size = int(group_size)
        self.eff_group = self.in_features if self.group_size <= 0 else self.group_size
        if self.in_features % self.eff_group != 0:
            raise ValueError(f"in_features {self.in_features} not divisible by group_size {self.eff_group}")
        self.n_groups = self.in_features // self.eff_group
        self.mode = mode
        self.quant_act = bool(quant_act)

        self.weight = nn.Parameter(src.weight.detach().clone())
        self.bias = nn.Parameter(src.bias.detach().clone()) if src.bias is not None else None
        init_d = init_w4_delta_mse(
            self.weight, self.group_size, mode=self.mode, col_energy=col_energy,
        ).clamp(min=1e-7)
        self.log_delta = nn.Parameter(torch.log(init_d))

    def quantize_weight_codes(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(u_nibbles, q_int8_oracle, scale_oracle)` for exact export & oracle parity."""
        with torch.no_grad():
            delta = self.log_delta.detach().float().exp().clamp(min=1e-7)  # (N, G)
            wg = self.weight.detach().float().view(self.out_features, self.n_groups, self.eff_group)
            d = delta.unsqueeze(-1)
            if self.mode == "midrise":
                u = torch.floor(wg / d + 8.0).clamp(0.0, 15.0).to(torch.uint8)
                q_oracle = (2 * u.to(torch.int16) - 15).to(torch.int8)
                scale_oracle = 0.5 * delta
            else:
                q = torch.round(wg / d).clamp(-7.0, 7.0).to(torch.int8)
                u = (q.to(torch.int16) + 8).to(torch.uint8)
                q_oracle = q
                scale_oracle = delta
            return (
                u.view(self.out_features, self.in_features),
                q_oracle.view(self.out_features, self.in_features),
                scale_oracle,
            )

    def fake_quant_weight(self) -> torch.Tensor:
        qp = 7.5 if self.mode == "midrise" else 7.0
        gscale = 1.0 / math.sqrt(self.eff_group * qp)
        delta = _grad_scale(self.log_delta.float(), gscale).exp().clamp(min=1e-7).unsqueeze(-1)
        wg = self.weight.float().view(self.out_features, self.n_groups, self.eff_group)
        if self.mode == "midrise":
            u = _ste_floor(wg / delta + 8.0).clamp(0.0, 15.0)
            w_hat = (2.0 * u - 15.0) * (0.5 * delta)
        else:
            q = _ste_round(wg / delta).clamp(-7.0, 7.0)
            w_hat = q * delta
        return w_hat.view(self.out_features, self.in_features).to(dtype=self.weight.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = quantize_activation_a8_ste(x) if self.quant_act else x
        wq = self.fake_quant_weight()
        return F.linear(xq, wq, self.bias)


@torch.no_grad()
def permute_ffn_pair(w1: nn.Linear, w2: nn.Linear, channel_scores: torch.Tensor | None = None) -> torch.Tensor:
    """Zero-runtime-cost offline FFN channel permutation: `W1' = P W1`, `b1' = P b1`, `W2' = W2 P^T`.

    Groups high-energy/outlier hidden channels together so groupwise (`G=128`) W4 quantization of
    post-SiLU `w2` isolates heavy tails into dedicated scale groups with exact 0-ULP function
    preservation (and zero runtime overhead).
    Returns the applied permutation index tensor `perm`.
    """
    scores = (
        channel_scores.detach().float()
        if channel_scores is not None
        else w2.weight.detach().float().abs().amax(dim=0)
    )
    perm = torch.argsort(scores, descending=True)
    w1.weight.copy_(w1.weight[perm])
    if w1.bias is not None:
        w1.bias.copy_(w1.bias[perm])
    w2.weight.copy_(w2.weight[:, perm])
    return perm


@torch.no_grad()
def permute_conv_module(conv: nn.Module, channel_scores: torch.Tensor | None = None) -> torch.Tensor:
    """Zero-runtime-cost offline permutation of a Conformer `CausalConvModule` (`pw1 -> GLU -> dw -> dnorm -> SiLU -> pw2`).

    Because GLU, depthwise conv (`groups=d`), LayerNorm (`dnorm`), and SiLU are all permutation-equivariant
    across the `d` channels, permuting both halves of `pw1`, `dw`, `dnorm`, and columns of `pw2`
    preserves the exact function (`0` runtime overhead) while concentrating `pw2` outlier columns
    into dedicated `G=128/64` W4 scale groups.
    """
    pw1, dw, dnorm, pw2 = conv.pw1, conv.dw, conv.dnorm, conv.pw2
    d = pw2.in_features
    scores = (
        channel_scores.detach().float()
        if channel_scores is not None
        else pw2.weight.detach().float().abs().amax(dim=0)
    )
    perm = torch.argsort(scores, descending=True)
    perm2 = torch.cat((perm, perm + d), dim=0)
    pw1.weight.copy_(pw1.weight[perm2])
    if pw1.bias is not None:
        pw1.bias.copy_(pw1.bias[perm2])
    dw.weight.copy_(dw.weight[perm])
    if dw.bias is not None:
        dw.bias.copy_(dw.bias[perm])
    if getattr(dnorm, "weight", None) is not None:
        dnorm.weight.copy_(dnorm.weight[perm])
    if getattr(dnorm, "bias", None) is not None:
        dnorm.bias.copy_(dnorm.bias[perm])
    pw2.weight.copy_(pw2.weight[:, perm])
    return perm


@torch.no_grad()
def permute_attention_v(att: nn.Module, channel_scores: torch.Tensor | None = None) -> torch.Tensor:
    """Zero-runtime-cost offline permutation of `ChunkAttention` V channels & `att.out` columns.

    Permutes whole attention heads (sorting heads by max outlier energy for `G=128` grouping) and
    within-head V dimensions (sorting V dims inside each head of width `dh=64`). Keeps Q/K/RoPE
    pairs intact per head (only reordering whole heads together in Q, K, V, and `out`), so the
    attention function is preserved identically with 0 extra runtime ops.
    """
    h, kvh, dh = int(att.h), int(att.kvh), int(att.dh)
    d = h * dh
    out_w = att.out.weight
    scores = (
        channel_scores.detach().float()
        if channel_scores is not None
        else out_w.detach().float().abs().amax(dim=0)
    )
    scores_h = scores.view(h, dh)
    # 1. Reorder whole heads only when MHA (h == kvh) so Q/K/V stay aligned.
    if h == kvh:
        head_perm = torch.argsort(scores_h.amax(dim=-1), descending=True)
    else:
        head_perm = torch.arange(h, device=out_w.device)

    # 2. Within each head, permute V channels freely (softmax weights are scalar per head!).
    #    For GQA (kvh < h), skip within-head V perm unless shared across a KV group.
    full_v_perm = []
    if h == kvh:
        for hi in head_perm.tolist():
            inner = torch.argsort(scores_h[hi], descending=True)
            full_v_perm.append(hi * dh + inner)
        v_perm = torch.cat(full_v_perm, dim=0)
        # Q and K permute whole heads (keeping RoPE (2i, 2i+1) pairs untouched!).
        qk_perm = torch.cat([torch.arange(hi * dh, (hi + 1) * dh, device=out_w.device) for hi in head_perm.tolist()])
        # qkv layout in ChunkAttention when h == kvh: view(b, t, 3, h, dh) -> [Q(d), K(d), V(d)]
        qkv_perm = torch.cat((qk_perm, qk_perm + d, v_perm + 2 * d), dim=0)
        att.qkv.weight.copy_(att.qkv.weight[qkv_perm])
        if att.qkv.bias is not None:
            att.qkv.bias.copy_(att.qkv.bias[qkv_perm])
        if getattr(att, "qk_rmsnorm", False):
            att.q_scale.copy_(att.q_scale[:, head_perm])
            att.k_scale.copy_(att.k_scale[:, head_perm])
        att.out.weight.copy_(att.out.weight[:, v_perm])
        return v_perm
    return torch.arange(d, device=out_w.device)


@torch.no_grad()
def smooth_ln_linear(
    ln: nn.LayerNorm,
    linear: nn.Linear,
    calib_ln_out: torch.Tensor,
    *,
    group_size: int = 128,
    mode: str = "midrise",
    quant_act: bool = True,
    alphas: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
    s_min: float = 0.125,
    s_max: float = 8.0,
) -> tuple[torch.Tensor, float]:
    """Zero-runtime-cost AWQ/SmoothQuant diagonal absorption across `LayerNorm -> Linear`.

    Searches `alpha` in `alphas` (`0.0` included -> strictly non-degrading) to minimize actual
    `W4A8` output MSE `||Q_w4(W * diag(s)) Q_a8(x / s) - W x||^2` where `s = (act_rms^alpha)`
    normalized to unit geometric mean, then absorbs `s` into:
      `ln.weight /= s`, `ln.bias /= s`, `linear.weight[:, j] *= s_j`
    preserving exact FP32 equivalence with 0 runtime overhead.
    """
    d = linear.in_features
    dev = linear.weight.device
    if not ln.elementwise_affine or ln.weight is None:
        return torch.ones(d, device=dev), 0.0

    x = calib_ln_out.detach().float().to(dev).reshape(-1, d)
    w_orig = linear.weight.detach().float()
    b_orig = linear.bias.detach().float() if linear.bias is not None else None
    y_ref = F.linear(x, w_orig, b_orig)
    act_rms = x.abs().mean(dim=0).clamp(min=1e-5)

    best_alpha = 0.0
    best_s = torch.ones(d, device=dev)
    best_err = float("inf")

    for alpha in alphas:
        if alpha == 0.0:
            s = torch.ones(d, device=dev)
        else:
            raw = act_rms.pow(alpha)
            s = (raw / raw.log().mean().exp().clamp(min=1e-5)).clamp(min=s_min, max=s_max)
        xs = x / s.unsqueeze(0)
        ws = w_orig * s.unsqueeze(0)
        tmp = nn.Linear(d, linear.out_features, bias=(b_orig is not None), device=dev)
        tmp.weight.copy_(ws)
        if b_orig is not None:
            tmp.bias.copy_(b_orig)
        q_layer = W4A8Linear(
            tmp, group_size=group_size, mode=mode, quant_act=quant_act,
            col_energy=xs.pow(2).mean(dim=0),
        )
        y_q = q_layer(xs)
        err = float((y_q - y_ref).pow(2).mean().item())
        if err < best_err:
            best_err = err
            best_alpha = alpha
            best_s = s

    if best_alpha > 0.0:
        ln.weight.div_(best_s.to(ln.weight.dtype))
        if ln.bias is not None:
            ln.bias.div_(best_s.to(ln.bias.dtype))
        linear.weight.mul_(best_s.to(linear.weight.dtype).unsqueeze(0))
    return best_s, best_alpha


def apply_w4_qat(
    model: nn.Module,
    *,
    group_size: int = 128,
    mode: str = "midrise",
    skip_substrings: tuple[str, ...] = ("enc_proj", "joiner", "predictor", "ctc_head", "arpax_head", "simple_"),
    skip_post_act: bool = False,
) -> list[str]:
    """Replace encoder `nn.Linear` layers with [`W4A8Linear`], keeping sensitive heads in W8/FP32."""
    replaced: list[str] = []
    post_act_keys = ("ff1.w2", "ff2.w2", "conv.pw2")
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if any(s in name for s in skip_substrings):
            continue
        if skip_post_act and any(k in name for k in post_act_keys):
            continue
        if group_size > 0 and mod.in_features % group_size != 0:
            continue
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, W4A8Linear(mod, group_size=group_size, mode=mode))
        replaced.append(name)
    return replaced


def kd_qat_loss(
    enc_s: torch.Tensor,
    enc_t: torch.Tensor,
    ctc_lp_s: torch.Tensor,
    ctc_lp_t: torch.Tensor,
    enc_lens: torch.Tensor,
    *,
    lambda_enc: float = 1.0,
    lambda_ctc: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Function-matching KD loss for W4 QAT (preserves frozen joiner/LM/reranker calibration)."""
    valid = torch.arange(enc_s.shape[1], device=enc_s.device)[None] < enc_lens[:, None]
    v = valid.unsqueeze(-1).float()
    diff2 = ((enc_s.float() - enc_t.detach().float()) ** 2 * v).sum()
    ref2 = ((enc_t.detach().float()) ** 2 * v).sum().clamp(min=1e-8)
    enc_mse_rel = diff2 / ref2

    pt = ctc_lp_t.detach().float().exp()
    kl = (pt * (ctc_lp_t.detach().float() - ctc_lp_s.float())).sum(dim=-1)
    ctc_kl = (kl * valid).sum() / valid.sum().clamp(min=1)
    total = lambda_enc * enc_mse_rel + lambda_ctc * ctc_kl
    return {"total": total, "enc_mse_rel": enc_mse_rel, "ctc_kl": ctc_kl}
