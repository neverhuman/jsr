"""Unit and end-to-end smoke tests for multi-rate personal ASR fine-tuning & export."""
from __future__ import annotations

import json
import hashlib
import os
import sys
import wave

import numpy as np
import pytest
import torch

_ULTRA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ULTRA_DIR not in sys.path:
    sys.path.insert(0, _ULTRA_DIR)

from personal.dataset import (  # noqa: E402
    DurationReplaySampler,
    PersonalUtterance,
    read_wav_pcm16_mono,
    select_utterances_for_rate,
    speed_perturb_pcm,
)
from personal.finetune import (  # noqa: E402
    PersonalTrainConfig,
    configure_trainable_params,
    enforce_frozen_eval,
    finetune_personal,
    weighted_ctc_safe_loss,
)
from personal.lora import LoRALinear, inject_lora, merge_lora  # noqa: E402
from tools.r1_to_safetensors import convert as export_safetensors  # noqa: E402
from train.asr import ASRModel, PRESETS  # noqa: E402


def _write_test_wav(path: str, duration_s: float = 1.2, freq_hz: float = 260.0) -> None:
    n = int(round(duration_s * 16000))
    t = np.arange(n, dtype=np.float32) / 16000.0
    pcm = (np.sin(2.0 * np.pi * freq_hz * t) * 8000.0).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm.tobytes())


def test_duration_replay_sampler_hits_target_audio_second_share_and_no_replay(tmp_path):
    w_long = str(tmp_path / "long.wav")
    w_short = str(tmp_path / "short.wav")
    _write_test_wav(w_long, 4.0)
    _write_test_wav(w_short, 1.0)

    personal = [
        PersonalUtterance("p1", w_short, "hello world", "train", "turbo", 1.0, 1.2, 1.75, True),
        PersonalUtterance("p2", w_short, "fast speech", "train", "turbo", 1.0, 1.2, 1.0, False),
    ]
    replay = [
        PersonalUtterance("r1", w_long, "general anchor", "train", "normal", 4.0, 4.2, 1.0, False, True),
    ]
    sampler = DurationReplaySampler(
        personal,
        replay=replay,
        rate_profile="turbo",
        personal_share=0.75,
        batch_sec=12.0,
        seed=7,
    )
    for _ in range(25):
        batch = sampler.next_batch()
        assert len(batch) >= 1
    share = sampler.realized_personal_share()
    assert 0.65 <= share <= 0.85, f"realized personal audio-second share {share:.3f} drifted from 0.75"

    # --no-replay cleanly yields 100% personal without empty-base zero draws.
    no_rep = DurationReplaySampler(personal, replay=(), rate_profile="turbo", seed=7)
    assert len(no_rep.next_batch()) >= 1
    assert no_rep.realized_personal_share() == pytest.approx(1.0)


def test_turbo_rate_selection_bridges_slower_captures_and_speed_perturbs(tmp_path):
    w = str(tmp_path / "u.wav")
    _write_test_wav(w, 2.0)
    utts = [
        PersonalUtterance("n1", w, "normal pace", "train", "normal", 2.0, 2.2),
        PersonalUtterance("t1", w, "very fast pace", "train", "turbo", 1.0, 1.2),
    ]
    primary, bridge = select_utterances_for_rate(utts, "turbo")
    assert [u.utt_id for u in primary] == ["t1"]
    assert [u.utt_id for u in bridge] == ["n1"]
    assert bridge[0].is_speed_bridge is True

    wav = np.linspace(-0.5, 0.5, 16000, dtype=np.float32)
    faster = speed_perturb_pcm(wav, 1.25)
    assert abs(faster.size - 12800) <= 2


def test_lora_inject_and_exact_fp32_merge_parity():
    torch.manual_seed(0)
    model = ASRModel(PRESETS["TINY"])
    model.eval()
    replaced = inject_lora(model, rank=4, alpha=8.0)
    assert len(replaced) >= 4
    # Give lora_b non-zero weights so the adapter produces a real residual.
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.lora_b.normal_(std=0.05)

    feats = torch.randn(2, 24, 80)
    feat_lens = torch.tensor([24, 20])
    with torch.no_grad():
        before, _ = model.encode(feats, feat_lens)
    merged = merge_lora(model)
    assert merged == replaced
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    with torch.no_grad():
        after, _ = model.encode(feats, feat_lens)
    assert float((before - after).abs().max()) < 1e-5


def test_ctc_infeasible_turbo_utterance_preserves_rnnt_loss():
    torch.manual_seed(1)
    model = ASRModel(PRESETS["TINY"])
    model.train()
    # Very short 20-frame (~0.2s -> ~5 encoder frames @ 25 Hz) input with 10 target tokens -> L_ctc > T_enc!
    feats = torch.randn(2, 20, 80)
    feat_lens = torch.tensor([20, 20])
    rnnt_tgt = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 1], [1, 2, 3, 0, 0, 0, 0, 0, 0, 0]])
    rnnt_lens = torch.tensor([10, 3])
    ctc_tgt = torch.tensor([[1, 2, 3, 4, 5, 6, 1, 2, 3, 4], [1, 2, 3, 0, 0, 0, 0, 0, 0, 0]])
    ctc_lens = torch.tensor([10, 3])
    weights = torch.tensor([1.75, 1.0])

    out = weighted_ctc_safe_loss(
        model, feats, feat_lens, rnnt_tgt, rnnt_lens, ctc_tgt, ctc_lens, weights
    )
    assert out["ctc_masked"] >= 1
    assert torch.isfinite(out["loss"])
    assert torch.isfinite(out["rnnt"])
    out["loss"].backward()


def test_end_to_end_finetune_frozen_invariance_wise_ft_and_native_ema_export(tmp_path):
    torch.manual_seed(2)
    base_model = ASRModel(PRESETS["TINY"])
    base_ckpt = str(tmp_path / "base.pt")
    torch.save(
        {
            "model": base_model.state_dict(),
            "model_config": PRESETS["TINY"].to_dict(),
            "step": 100,
        },
        base_ckpt,
    )

    # Create a minimal native ultra.r1-weights/v1 asset dir for --assets-from-native export test.
    native_dir = tmp_path / "native_base"
    native_dir.mkdir()
    (native_dir / "tokens.txt").write_text("<blk> 0\na 1\nb 2\n", encoding="utf-8")
    (native_dir / "bpe.model").write_bytes(b"fake-bpe")
    (native_dir / "mel_fbank.f32").write_bytes(b"\x00" * 64)
    (native_dir / "arch.json").write_text(
        json.dumps(
            {
                "schema": "ultra.r1-weights/v1",
                "files": {
                    "tokens": {"path": "tokens.txt"},
                    "bpe": {"path": "bpe.model"},
                    "mel_fbank": {"path": "mel_fbank.f32"},
                },
                "features": {"sample_rate": 16000, "n_mels": 80},
            }
        ),
        encoding="utf-8",
    )

    w1 = str(tmp_path / "u1.wav")
    w2 = str(tmp_path / "u2.wav")
    _write_test_wav(w1, 0.8, 220.0)
    _write_test_wav(w2, 0.9, 310.0)
    utts = [
        PersonalUtterance("u1", w1, "fast read one", "train", "turbo", 0.8, 0.8, 1.75, True),
        PersonalUtterance("u2", w2, "fast read two", "train", "turbo", 0.9, 0.9, 1.0, False),
    ]

    # Verify both `light` and `lora` modes pass step-1 frozen-invariance + WiSE-FT + EMA export!
    for mode in ("light", "lora"):
        sampler = DurationReplaySampler(utts, rate_profile="turbo", batch_sec=4.0, seed=3)
        out_ckpt = str(tmp_path / f"tuned_{mode}.pt")
        cfg = PersonalTrainConfig(
            mode=mode,
            rate_profile="turbo",
            steps=3,
            warmup_steps=1,
            batch_sec=4.0,
            max_batch=2,
            device="cpu",
        )
        progress = []
        summary = finetune_personal(
            base_ckpt,
            sampler,
            lambda _t: [1, 2, 3],
            lambda _t: [1, 2, 3],
            out_ckpt,
            cfg,
            wise_alphas=(0.5,),
            progress=progress.append,
        )
        assert summary["steps"] == 3
        assert [row["step"] for row in progress] == [1, 2, 3]
        assert all(row["steps"] == 3 and row["device"] == "cpu" and np.isfinite(row["loss"])
                   for row in progress)
        assert progress[-1]["elapsed_sec"] >= progress[0]["elapsed_sec"] >= 0
        assert os.path.isfile(out_ckpt)
        assert "a050" in summary["wise_checkpoints"]

        fp32_out = str(tmp_path / f"fp32_{mode}")
        arch = export_safetensors(
            out_ckpt,
            fp32_out,
            bundle=None,
            assets_from_native=str(native_dir),
            use_ema=True,
        )
        assert arch["schema"] == "ultra.r1-weights/v1"
        assert os.path.isfile(os.path.join(fp32_out, "weights.safetensors"))
        assert os.path.isfile(os.path.join(fp32_out, "tokens.txt"))
        assert os.path.isfile(os.path.join(fp32_out, "arch.json"))

    # Verify enforce_frozen_eval puts frozen submodules in eval mode.
    m = ASRModel(PRESETS["TINY"])
    configure_trainable_params(m, PersonalTrainConfig(mode="light", upper_blocks=1))
    m.train()
    enforce_frozen_eval(m)
    assert not m.predictor.training
    assert m.joiner.training


def test_seed_reproduces_lora_and_records_actual_batch_and_replay_policy(tmp_path):
    model = ASRModel(PRESETS["TINY"])
    base = str(tmp_path / "base.pt")
    torch.save({"model": model.state_dict(), "model_config": model.cfg.to_dict()}, base)
    wav = str(tmp_path / "u.wav")
    _write_test_wav(wav, 0.4)
    utterances = [PersonalUtterance("u1", wav, "short read", "train", "normal", 0.4, 0.4)]
    outputs = []
    for run in range(2):
        torch.manual_seed(500 + run)
        sampler = DurationReplaySampler(utterances, seed=900 + run)
        cfg = PersonalTrainConfig(mode="lora", steps=1, warmup_steps=1, seed=7,
                                  max_batch=1, batch_sec=1.0, device="cpu")
        output = str(tmp_path / f"tuned{run}.pt")
        summary = finetune_personal(base, sampler, lambda _: [1, 2], lambda _: [1, 2], output, cfg)
        assert summary["seed"] == 7 and summary["max_batch"] == 1
        assert summary["requested_personal_share"] == 1.0 and summary["replay_utterances"] == 0
        assert os.stat(output).st_mode & 0o777 == 0o600
        outputs.append(torch.load(output, map_location="cpu", weights_only=False))
    for source in ("model", "ema"):
        assert outputs[0][source].keys() == outputs[1][source].keys()
        assert all(torch.equal(value, outputs[1][source][name]) for name, value in outputs[0][source].items())
    assert all(torch.equal(value, outputs[0]["model"]["predictor." + name])
               for name, value in model.predictor.state_dict().items())


@pytest.mark.parametrize("fault", ("blank_token", "long_utterance"))
def test_bad_training_inputs_stop_before_optimizer(tmp_path, monkeypatch, fault):
    model = ASRModel(PRESETS["TINY"])
    base = str(tmp_path / "base.pt")
    torch.save({"model": model.state_dict(), "model_config": model.cfg.to_dict()}, base)
    wav = str(tmp_path / "u.wav")
    _write_test_wav(wav, 0.4)
    sampler = DurationReplaySampler([PersonalUtterance("u1", wav, "short read", "train", "normal", 0.4, 0.4)])
    cfg = PersonalTrainConfig(steps=1, max_utterance_sec=0.1 if fault == "long_utterance" else 1.0)
    monkeypatch.setattr(torch.optim, "AdamW", lambda *args, **kwargs: pytest.fail("invalid input reached optimizer"))
    with pytest.raises(ValueError):
        finetune_personal(base, sampler, lambda _: [0] if fault == "blank_token" else [1],
                          lambda _: [1], str(tmp_path / "never.pt"), cfg)
    assert not (tmp_path / "never.pt").exists()


@pytest.mark.parametrize("mutation", ("after_snapshot_admission", "after_training_admission"))
def test_changed_admitted_pcm_stops_before_optimizer_use(tmp_path, monkeypatch, mutation):
    """An unchanged manifest cannot certify a WAV replaced after admission."""
    model = ASRModel(PRESETS["TINY"])
    base = str(tmp_path / "base.pt")
    torch.save({"model": model.state_dict(), "model_config": model.cfg.to_dict()}, base)
    audio = str(tmp_path / "admitted.wav")
    _write_test_wav(audio, 0.4, 260.0)
    with wave.open(audio, "rb") as stream:
        expected = hashlib.sha256(stream.readframes(stream.getnframes())).hexdigest()
    admitted = PersonalUtterance("admitted", audio, "short read", "train", "normal", 0.4, 0.4,
                                audio_sha256=expected)
    original = read_wav_pcm16_mono(audio, expected_pcm_sha256=expected)
    assert original.size == 6400
    sampler = DurationReplaySampler([admitted], batch_sec=1.0, max_batch=1)
    cfg = PersonalTrainConfig(mode="light", steps=1, max_batch=1, batch_sec=1.0, device="cpu")
    if mutation == "after_snapshot_admission":
        _write_test_wav(audio, 0.4, 390.0)  # same duration/format; different owned PCM
        monkeypatch.setattr(torch.optim, "AdamW", lambda *a, **k: pytest.fail("changed PCM reached optimizer"))
    else:
        next_batch = sampler.next_batch

        def changed_batch():
            _write_test_wav(audio, 0.4, 390.0)
            return next_batch()

        sampler.next_batch = changed_batch

        class UnusedOptimizer:
            def __init__(self, groups, **kwargs):
                self.param_groups = groups

            def zero_grad(self, **kwargs):
                pytest.fail("changed batch reached optimizer zero_grad")

            def step(self):
                pytest.fail("changed batch reached optimizer step")

        monkeypatch.setattr(torch.optim, "AdamW", UnusedOptimizer)
    output = tmp_path / "never.pt"
    with pytest.raises(ValueError, match="admitted PCM SHA256 mismatch"):
        finetune_personal(base, sampler, lambda _: [1], lambda _: [1], str(output), cfg)
    assert not output.exists()
    assert not list(tmp_path.glob("never*")), "no candidate or summary may be published"


def test_verified_read_owns_exact_pcm_before_later_file_mutation(tmp_path):
    audio = str(tmp_path / "owned.wav")
    _write_test_wav(audio, 0.4, 260.0)
    with wave.open(audio, "rb") as stream:
        raw = stream.readframes(stream.getnframes())
    expected = hashlib.sha256(raw).hexdigest()
    owned = read_wav_pcm16_mono(audio, expected_pcm_sha256=expected)
    _write_test_wav(audio, 0.4, 390.0)
    assert np.array_equal(owned, np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0)
    with pytest.raises(ValueError, match="admitted PCM SHA256 mismatch"):
        read_wav_pcm16_mono(audio, expected_pcm_sha256=expected)
