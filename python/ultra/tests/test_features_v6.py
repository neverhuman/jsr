"""Unit tests for `train.features_v6.CochleaV6Features` (causality, finite bounds, validity mask)."""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from train.features import LogMel  # noqa: E402
from train.features_v6 import BayesOCMVN, CochleaV6Features, SpkFiLM16, warm_shuf_audit  # noqa: E402
from train.model import Encoder, EncoderConfig  # noqa: E402


def test_cochlea_v6_matches_logmel_and_is_strictly_causal():
    t = np.arange(4800, dtype=np.float32) / 16_000.0
    pcm = 0.4 * np.sin(2.0 * np.pi * 220.0 * t) + 0.2 * np.sin(2.0 * np.pi * 1100.0 * t)

    fe = CochleaV6Features()
    out = fe(pcm)
    base = LogMel()(torch.from_numpy(pcm))

    assert out["log_mel"].shape == base.shape
    # float64 FFT (matching Rust TrainerLogMel) vs float32 torch.fft differs only at -13.8 noise floor
    assert torch.max(torch.abs(out["log_mel"] - base)).item() < 1e-3
    assert torch.max(torch.abs(out["log_mel"][:, :10] - base[:, :10])).item() < 1e-4
    assert out["dual_pcen"].shape == base.shape and torch.isfinite(out["dual_pcen"]).all()
    assert out["transient_10ms"].shape == base.shape and torch.isfinite(out["transient_10ms"]).all()
    assert out["phase_if8"].shape == (base.shape[0], 24) and torch.isfinite(out["phase_if8"]).all()

    # Frame 0 validity mask must be 0; harmonic frames > 0 must have valid phase coherence in [-1, 1]
    assert torch.all(out["phase_if8"][0, 16:] == 0.0)
    assert torch.any(out["phase_if8"][5, 16:] == 1.0)
    assert float(out["phase_if8"][:, :16].abs().max()) <= 1.0 + 1e-6

    # Strict causality: mutating future samples after frame 10's window (10*160 + 400 = 2000)
    # MUST NOT alter frames 0..=10 in any channel.
    pcm_mut = pcm.copy()
    pcm_mut[2000:] = 0.0
    out_mut = fe(pcm_mut)
    for k in ("log_mel", "dual_pcen", "transient_10ms", "phase_if8"):
        assert torch.equal(out[k][:11], out_mut[k][:11]), f"causality violation in {k}"


def test_bayes_ocmvn_spk_film_and_encoder_causality():
    torch.manual_seed(11)
    ocmvn = BayesOCMVN(n_mels=80, prior_frames=200.0)
    x = torch.randn(2, 64, 80)
    wrong = torch.randn(2, 100, 80) + 2.5

    audit = warm_shuf_audit(ocmvn, x, wrong)
    assert audit["future_leak_max"] == 0.0
    assert audit["t0_cold_max"] < 0.05  # shrunk tightly to prior at cold start

    film = SpkFiLM16(d_model=32, spk_dim=16)
    h = torch.randn(2, 16, 32)
    spk, _ = ocmvn(x)
    assert torch.equal(film(h, spk[:, :16, :]), h)  # exact step-0 zero-init identity

    # Full v6 Encoder (3-ch + 24-dim side + 16-dim SpkFiLM) strict chunk causality
    cfg = EncoderConfig(
        d_model=32, n_blocks=2, n_heads=2, stem_channels=8, conv_kernel=5,
        chunk=2, left_context=4, dropout=0.0, post_block_norm=False,
        in_channels=3, side_dim=24, spk_film_dim=16,
    )
    enc = Encoder(cfg).eval()
    # Non-zero side_proj and spk_film weights to actually exercise causal dataflow
    torch.nn.init.normal_(enc.side_proj.weight, std=0.1)
    torch.nn.init.normal_(enc.spk_film.proj.weight, std=0.1)

    feats = torch.randn(1, 3, 32, 80)
    side = torch.randn(1, 32, 24)
    lens = torch.tensor([32])
    with torch.no_grad():
        y0, _ = enc(feats, lens, side=side)
        # Mutate frames >= 4 * chunk (= 8): encoder frames < chunk (= 2) MUST be unchanged!
        feats_mut = feats.clone()
        feats_mut[:, :, 8:, :] += 10.0
        side_mut = side.clone()
        side_mut[:, 8:, :] += 10.0
        y1, _ = enc(feats_mut, lens, side=side_mut)
    assert torch.max(torch.abs(y0[:, :2, :] - y1[:, :2, :])).item() < 1e-6
