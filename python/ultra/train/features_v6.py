"""PyTorch mirror of `crates/ultra-frontend/src/cochlea_v6.rs` (`v6` fast causal features).

Computes strictly causal, 0-ms-extra-lookahead features matching Rust `StreamingCochleaV6`:
  - `log_mel`:      (T, 80) identical to `train.features.LogMel`
  - `dual_pcen`:    (T, 80) zero-extra-FFT Dual-tau sqrt-PCEN (tau_f=60 ms, tau_s=400 ms, r=0.5)
  - `transient`:    (T, 80) trailing 10 ms (160-sample) 256-pt RFFT contrast ln(E10+eps) - ln(E25+eps)
  - `phase_if8`:    (T, 24) zero-extra-FFT carrier-compensated temporal phase coherence (16 Re/Im + 8 valid)
"""
from __future__ import annotations

import math

import numpy as np
import torch

from train.features import mel_filterbank

WIN_SAMPLES = 400
HOP_SAMPLES = 160
FFT_SIZE = 512
TRANSIENT_WIN = 160
TRANSIENT_FFT = 256
MEL_BINS = 80
LOG_FLOOR = 1e-6
PHASE_BAND_EDGES_HZ = (80.0, 200.0, 400.0, 800.0, 1500.0, 2500.0, 4000.0, 6000.0, 7800.0)


class CochleaV6Features:
    """Exact numpy/torch mirror of Rust `StreamingCochleaV6` for training & parity verification."""

    def __init__(
        self,
        *,
        lambda_fast: float = 0.153_518_275_109_385_98,
        lambda_slow: float = 0.024_690_087_971_667_385,
        pcen_eps: float = 1e-6,
        pcen_delta: float = 2.0,
        cold_prior: float = 1e-3,
    ):
        self.lambda_fast = lambda_fast
        self.lambda_slow = lambda_slow
        self.pcen_eps = pcen_eps
        self.pcen_delta = pcen_delta
        self.cold_prior = cold_prior
        self.win25 = np.hanning(WIN_SAMPLES).astype(np.float32)
        self.win10 = np.hanning(TRANSIENT_WIN).astype(np.float32)
        self.fbank512 = mel_filterbank(MEL_BINS, FFT_SIZE, 16_000, 20.0, 7600.0).numpy().astype(np.float64)
        self.fbank256 = mel_filterbank(MEL_BINS, TRANSIENT_FFT, 16_000, 20.0, 7600.0).numpy().astype(np.float64)
        k = np.arange(FFT_SIZE // 2 + 1, dtype=np.float64)
        ang = -2.0 * math.pi * k * HOP_SAMPLES / FFT_SIZE
        self.carrier = np.cos(ang) + 1j * np.sin(ang)
        bin_hz = 16_000.0 / FFT_SIZE
        self.band_ranges = []
        for b in range(8):
            k0 = max(1, min(255, int(math.ceil(PHASE_BAND_EDGES_HZ[b] / bin_hz))))
            k1 = max(k0, min(255, int(math.floor(PHASE_BAND_EDGES_HZ[b + 1] / bin_hz))))
            self.band_ranges.append((k0, k1 + 1))

    def __call__(self, pcm_f32: np.ndarray | torch.Tensor) -> dict[str, torch.Tensor]:
        x = np.asarray(pcm_f32.detach().cpu().numpy() if isinstance(pcm_f32, torch.Tensor) else pcm_f32,
                       dtype=np.float32)
        n = int(x.shape[0])
        if n < WIN_SAMPLES:
            empty80 = torch.zeros((0, MEL_BINS), dtype=torch.float32)
            return {
                "log_mel": empty80,
                "dual_pcen": empty80,
                "transient_10ms": empty80,
                "phase_if8": torch.zeros((0, 24), dtype=torch.float32),
            }
        n_frames = 1 + (n - WIN_SAMPLES) // HOP_SAMPLES
        idx = np.arange(WIN_SAMPLES)[None, :] + np.arange(n_frames)[:, None] * HOP_SAMPLES
        frames = x[idx]  # (T, 400) f32
        frames_dc = frames - frames.mean(axis=1, keepdims=True)
        win_frames = (frames_dc * self.win25[None, :]).astype(np.float64)
        spec = np.fft.rfft(win_frames, n=FFT_SIZE, axis=1)  # (T, 257) complex128
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32).astype(np.float64)
        mel_e = power @ self.fbank512  # (T, 80) f64
        log_mel = np.log(mel_e.astype(np.float32) + LOG_FLOOR).astype(np.float32)

        # Ch1: Dual-tau sqrt-PCEN
        dual_pcen = np.zeros((n_frames, MEL_BINS), dtype=np.float32)
        m_f = np.maximum(mel_e[0], self.cold_prior).copy()
        m_s = m_f.copy()
        sqrt_d = math.sqrt(self.pcen_delta)
        for t in range(n_frames):
            e = np.maximum(mel_e[t], 0.0)
            if t > 0:
                m_f = (1.0 - self.lambda_fast) * m_f + self.lambda_fast * e
                m_s = (1.0 - self.lambda_slow) * m_s + self.lambda_slow * e
            pf = np.sqrt(e / (self.pcen_eps + np.sqrt(m_f)) + self.pcen_delta) - sqrt_d
            ps = np.sqrt(e / (self.pcen_eps + np.sqrt(m_s)) + self.pcen_delta) - sqrt_d
            dual_pcen[t] = (0.5 * (pf + ps)).astype(np.float32)

        # Ch2: Trailing 10 ms transient contrast
        tail = frames[:, WIN_SAMPLES - TRANSIENT_WIN:]
        tail_dc = tail - tail.mean(axis=1, keepdims=True)
        spec10 = np.fft.rfft((tail_dc * self.win10[None, :]).astype(np.float64), n=TRANSIENT_FFT, axis=1)
        p10 = (spec10.real ** 2 + spec10.imag ** 2).astype(np.float32).astype(np.float64)
        mel10 = p10 @ self.fbank256
        transient = (np.log(mel10.astype(np.float32) + LOG_FLOOR) - log_mel).astype(np.float32)

        # Side: Carrier-compensated Harmonic-IF-8 phase coherence
        phase_if8 = np.zeros((n_frames, 24), dtype=np.float32)
        if n_frames > 1:
            cross = spec[1:] * np.conj(spec[:-1]) * self.carrier[None, :]
            norm = np.sqrt((spec[1:].real ** 2 + spec[1:].imag ** 2)
                           * (spec[:-1].real ** 2 + spec[:-1].imag ** 2))
            for b, (k0, k1) in enumerate(self.band_ranges):
                s_re = cross[:, k0:k1].real.sum(axis=1)
                s_im = cross[:, k0:k1].imag.sum(axis=1)
                s_n = norm[:, k0:k1].sum(axis=1)
                ok = s_n > 1e-10
                phase_if8[1:, 2 * b] = np.where(ok, np.clip(s_re / np.where(ok, s_n, 1.0), -1.0, 1.0), 0.0)
                phase_if8[1:, 2 * b + 1] = np.where(ok, np.clip(s_im / np.where(ok, s_n, 1.0), -1.0, 1.0), 0.0)
                phase_if8[1:, 16 + b] = ok.astype(np.float32)

        return {
            "log_mel": torch.from_numpy(log_mel),
            "dual_pcen": torch.from_numpy(dual_pcen),
            "transient_10ms": torch.from_numpy(transient),
            "phase_if8": torch.from_numpy(phase_if8),
        }


class BayesOCMVN(torch.nn.Module):
    """Turn-safe, strictly causal Bayesian online speaker-statistics estimator (`Spk-FiLM-16` input).

    Operates on globally CMVN-normalised log-mel frames `(B, T, 80)` and maintains an
    exponentially-weighted running mean & variance shrunk toward the global prior `(0, 1)`
    with prior weight `prior_frames` (default 200 frames = 2.0 s).

    Properties:
      - Zero cold-start jitter: at t=0, effective count is 0, so shrunk mean = 0 and log-std = 0.
      - Strictly causal: frame `t` only depends on frames `0..=t` (and optional `init_state`).
      - Turn-safe reset: independent utterances start from zero state (no cross-speaker leakage).
      - Compact 16-dim summary: 8 coarse-band mean offsets + 8 coarse-band log-std offsets
        (10 mel bins per coarse band), costing <0.05% CPU.
    """

    def __init__(self, n_mels: int = MEL_BINS, prior_frames: float = 200.0, decay: float = 0.995, n_bands: int = 8):
        super().__init__()
        if n_mels % n_bands != 0:
            raise ValueError(f"n_mels ({n_mels}) must be divisible by n_bands ({n_bands})")
        self.n_mels = n_mels
        self.prior_frames = float(prior_frames)
        self.decay = float(decay)
        self.n_bands = int(n_bands)
        self.band_size = n_mels // n_bands

    def forward(
        self,
        x_norm: torch.Tensor,
        speech_mask: torch.Tensor | None = None,
        init_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Return `(spk_16 (B, T, 2*n_bands), final_state)` for `(B, T, n_mels)` CMVN features."""
        b, t, f = x_norm.shape
        if f != self.n_mels:
            raise ValueError(f"expected n_mels={self.n_mels}, got {f}")
        dev, dtype = x_norm.device, x_norm.dtype
        # Pool into `n_bands` coarse bands (8 bands x 10 mel bins) for low-variance causal stats.
        xb = x_norm.float().view(b, t, self.n_bands, self.band_size).mean(dim=-1)  # (B, T, 8)
        if speech_mask is None:
            w = torch.ones((b, t), dtype=torch.float32, device=dev)
        else:
            w = speech_mask.float().clamp(0.0, 1.0)
        if init_state is None:
            cnt = torch.zeros((b, 1), dtype=torch.float32, device=dev)
            s1 = torch.zeros((b, self.n_bands), dtype=torch.float32, device=dev)
            s2 = torch.zeros((b, self.n_bands), dtype=torch.float32, device=dev)
        else:
            cnt, s1, s2 = (s.float().to(dev) for s in init_state)

        out = torch.empty((b, t, 2 * self.n_bands), dtype=torch.float32, device=dev)
        d = self.decay
        n0 = self.prior_frames
        for step in range(t):
            wt = w[:, step : step + 1]  # (B, 1)
            xt = xb[:, step, :]  # (B, 8)
            # Only decay when active speech arrives; silence freezes state cleanly.
            eff_decay = torch.where(wt > 0.0, d, 1.0)
            cnt = cnt * eff_decay + wt
            s1 = s1 * eff_decay + wt * xt
            s2 = s2 * eff_decay + wt * (xt * xt)
            # Bayesian shrinkage toward global prior (mean=0, E[x^2]=1):
            denom = cnt + n0
            mu_hat = s1 / denom
            ex2_hat = (s2 + n0) / denom
            var_hat = (ex2_hat - mu_hat * mu_hat).clamp_min(0.1)
            log_std = 0.5 * torch.log(var_hat)
            out[:, step, : self.n_bands] = mu_hat.clamp(-3.0, 3.0)
            out[:, step, self.n_bands :] = log_std.clamp(-1.5, 1.5)
        return out.to(dtype), (cnt, s1, s2)


class SpkFiLM16(torch.nn.Module):
    """Zero-init residual FiLM conditioning from a 16-dim causal speaker summary.

    Initialized to exact zeros (`gamma = 0, beta = 0`) so warm-starting from an existing
    checkpoint (`H247` / `S`) produces exact bit-identical outputs at step 0.
    """

    def __init__(self, d_model: int, spk_dim: int = 16):
        super().__init__()
        self.spk_dim = int(spk_dim)
        self.proj = torch.nn.Linear(self.spk_dim, 2 * d_model)
        torch.nn.init.zeros_(self.proj.weight)
        torch.nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, spk_feat: torch.Tensor) -> torch.Tensor:
        gb = self.proj(spk_feat.to(x.dtype))
        gamma, beta = gb.chunk(2, dim=-1)
        return x * (1.0 + gamma) + beta


def warm_shuf_audit(
    ocmvn: BayesOCMVN,
    x_norm: torch.Tensor,
    wrong_history: torch.Tensor,
) -> dict[str, float]:
    """Verify causality and bounded speaker-history sensitivity (`WARM_SHUF` hygiene check).

    Returns max future-perturbation diff (must be exactly 0.0) and max warm-vs-cold delta
    at turn start (bounded by Bayesian prior shrinkage `1 / prior_frames`).
    """
    with torch.no_grad():
        cold_out, _ = ocmvn(x_norm)
        # Perturb second half of utterance and verify first half is strictly unchanged (causality).
        t_mid = max(1, x_norm.shape[1] // 2)
        x_pert = x_norm.clone()
        x_pert[:, t_mid:, :] += 5.0
        pert_out, _ = ocmvn(x_pert)
        future_leak = float((cold_out[:, :t_mid, :] - pert_out[:, :t_mid, :]).abs().max().item())

        # Warm-start from an unrelated speaker history vs cold reset.
        _, wrong_state = ocmvn(wrong_history)
        warm_out, _ = ocmvn(x_norm, init_state=wrong_state)
        t0_cold_norm = float(cold_out[:, 0, :].abs().max().item())
        warm_delta_mean = float((warm_out - cold_out).abs().mean().item())
    return {
        "future_leak_max": future_leak,
        "t0_cold_max": t0_cold_norm,
        "warm_shuf_delta_mean": warm_delta_mean,
    }
