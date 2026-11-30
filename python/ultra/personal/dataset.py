"""Multi-rate personal snapshot dataset loader, directional speed-bridging, and
duration-aware audio-second replay sampler (fixes row-group vs audio-second skew).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import random
from typing import Sequence
import wave

import numpy as np

SAMPLE_RATE = 16000

# Per-rate training policies (controls real-capture filtering + upward speed-bridging + decode hints).
RATE_POLICIES: dict[str, dict] = {
    "normal": {
        "primary_buckets": ("normal",),
        "bridge_buckets": (),
        "native_speeds": (0.95, 1.0, 1.05),
        "bridge_speeds": (),
        "bridge_max_share": 0.0,
        "decode_policy": {
            "rate_profile": "normal",
            "max_sym_per_frame": 3,
            "completion_hangover_ms": 400,
            "blank_penalty": 0.0,
        },
    },
    "fast": {
        "primary_buckets": ("fast",),
        "bridge_buckets": ("normal",),
        "native_speeds": (0.97, 1.0, 1.05),
        "bridge_speeds": (1.08, 1.12),
        "bridge_max_share": 0.30,
        "decode_policy": {
            "rate_profile": "fast",
            "max_sym_per_frame": 4,
            "completion_hangover_ms": 280,
            "blank_penalty": -0.05,
        },
    },
    "turbo": {
        "primary_buckets": ("turbo",),
        "bridge_buckets": ("fast", "normal"),
        "native_speeds": (0.97, 1.0, 1.03),
        "bridge_speeds": (1.12, 1.18, 1.25),
        "bridge_max_share": 0.45,
        "decode_policy": {
            "rate_profile": "turbo",
            "max_sym_per_frame": 5,
            "completion_hangover_ms": 200,
            "blank_penalty": -0.10,
        },
    },
    "all": {
        "primary_buckets": ("normal", "fast", "turbo"),
        "bridge_buckets": (),
        "native_speeds": (0.97, 1.0, 1.03),
        "bridge_speeds": (),
        "bridge_max_share": 0.0,
        "decode_policy": {
            "rate_profile": "all",
            "max_sym_per_frame": 4,
            "completion_hangover_ms": 350,
            "blank_penalty": 0.0,
        },
    },
}


@dataclass(frozen=True)
class PersonalUtterance:
    utt_id: str
    audio_path: str
    text: str
    split: str
    measured_rate: str
    voiced_sec: float
    total_sec: float
    label_weight: float = 1.0
    high_value_error: bool = False
    is_replay: bool = False
    is_speed_bridge: bool = False


def read_wav_pcm16_mono(path: str) -> np.ndarray:
    """Read 16 kHz mono PCM16 WAV into float32 numpy array in [-1, 1]."""
    with wave.open(path, "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        if ch != 1 or sr != SAMPLE_RATE or sw != 2:
            raise ValueError(f"{path}: expected 16kHz mono PCM16, got ch={ch} sr={sr} sw={sw}")
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def speed_perturb_pcm(wav: np.ndarray, factor: float) -> np.ndarray:
    """Linearly resample 16 kHz audio by `factor` (>1.0 = faster speech, shorter duration)."""
    if abs(factor - 1.0) < 1e-4 or wav.size < 32:
        return wav
    out_len = max(32, int(round(wav.size / factor)))
    src_x = np.linspace(0.0, float(wav.size - 1), num=out_len, dtype=np.float64)
    return np.interp(src_x, np.arange(wav.size, dtype=np.float64), wav).astype(np.float32)


def load_snapshot_utterances(
    snapshot_dir: str,
    split: str = "train",
) -> list[PersonalUtterance]:
    """Load utterances from a Rust-exported `snapshots/<id>/meta.jsonl`."""
    meta_path = os.path.join(snapshot_dir, "meta.jsonl")
    if not os.path.isfile(meta_path):
        raise FileNotFoundError(f"snapshot meta.jsonl not found: {meta_path}")
    out: list[PersonalUtterance] = []
    with open(meta_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("split") != split:
                continue
            out.append(
                PersonalUtterance(
                    utt_id=str(row["utt_id"]),
                    audio_path=str(row["audio_path"]),
                    text=str(row["text"]),
                    split=str(row["split"]),
                    measured_rate=str(row.get("measured_rate", "normal")),
                    voiced_sec=float(row.get("voiced_sec", row.get("total_sec", 1.0))),
                    total_sec=float(row.get("total_sec", row.get("voiced_sec", 1.0))),
                    label_weight=float(row.get("label_weight", 1.0)),
                    high_value_error=bool(row.get("high_value_error", False)),
                )
            )
    return out


def select_utterances_for_rate(
    utterances: Sequence[PersonalUtterance],
    rate_profile: str,
) -> tuple[list[PersonalUtterance], list[PersonalUtterance]]:
    """Partition utterances into `(primary, bridge)` lists for a target rate profile.

    For `fast` and `turbo`, real captures at the target rate always lead; slower clean takes
    are returned as `bridge` candidates for directional upward speed-bridging when real target
    hours are still small (< 3600 s).
    """
    if rate_profile not in RATE_POLICIES:
        raise ValueError(f"unknown rate_profile '{rate_profile}'; expected {sorted(RATE_POLICIES)}")
    pol = RATE_POLICIES[rate_profile]
    primary = [u for u in utterances if u.measured_rate in pol["primary_buckets"]]
    bridge = [
        PersonalUtterance(
            utt_id=u.utt_id,
            audio_path=u.audio_path,
            text=u.text,
            split=u.split,
            measured_rate=u.measured_rate,
            voiced_sec=u.voiced_sec,
            total_sec=u.total_sec,
            label_weight=u.label_weight * 0.85,
            high_value_error=u.high_value_error,
            is_replay=False,
            is_speed_bridge=True,
        )
        for u in utterances
        if u.measured_rate in pol["bridge_buckets"]
    ]
    # Fallback: if user has 0 real takes in `turbo` yet, allow bridging from slower captures.
    if not primary and bridge:
        return bridge, []
    return primary, bridge


class DurationReplaySampler:
    """Yields batches packed by voiced audio seconds while hitting exact target personal/replay
    audio-second proportions (solving `data.py`'s row-group vs seconds skew and empty-replay bug).
    """

    def __init__(
        self,
        primary: Sequence[PersonalUtterance],
        bridge: Sequence[PersonalUtterance] = (),
        replay: Sequence[PersonalUtterance] = (),
        *,
        rate_profile: str = "normal",
        personal_share: float = 0.75,
        batch_sec: float = 30.0,
        max_batch: int = 8,
        seed: int = 42,
    ) -> None:
        if not primary:
            raise ValueError("DurationReplaySampler requires at least one primary personal utterance")
        if rate_profile not in RATE_POLICIES:
            raise ValueError(f"unknown rate_profile '{rate_profile}'")
        self.primary = list(primary)
        self.bridge = list(bridge)
        self.replay = list(replay)
        self.rate_profile = rate_profile
        self.policy = RATE_POLICIES[rate_profile]
        self.personal_share = 1.0 if not self.replay else max(0.1, min(1.0, float(personal_share)))
        self.batch_sec = max(2.0, float(batch_sec))
        self.max_batch = max(1, int(max_batch))
        self.rng = random.Random(seed)

        primary_sec = sum(max(0.2, u.voiced_sec) for u in self.primary)
        # Decay directional speed-bridging automatically as real target-rate speech grows toward 1 h.
        decay = max(0.0, 1.0 - primary_sec / 3600.0)
        self.bridge_share = (
            float(self.policy["bridge_max_share"]) * decay if self.bridge else 0.0
        )

        self.consumed_personal_sec = 0.0
        self.consumed_replay_sec = 0.0
        self.consumed_bridge_sec = 0.0

    def realized_personal_share(self) -> float:
        total = self.consumed_personal_sec + self.consumed_replay_sec
        return 1.0 if total <= 0.0 else self.consumed_personal_sec / total

    def _pick_one(self) -> tuple[PersonalUtterance, float]:
        # Deterministic closed-loop duration balancing (avoids variance of Bernoulli coin flips).
        need_replay = (
            bool(self.replay)
            and (self.consumed_personal_sec + self.consumed_replay_sec) > 0.0
            and self.realized_personal_share() > self.personal_share
        )
        if need_replay:
            u = self.rng.choice(self.replay)
            self.consumed_replay_sec += max(0.2, u.voiced_sec)
            return u, 1.0

        use_bridge = (
            bool(self.bridge)
            and self.bridge_share > 0.0
            and self.rng.random() < self.bridge_share
        )
        if use_bridge:
            u = self.rng.choice(self.bridge)
            spd = self.rng.choice(self.policy["bridge_speeds"])
            eff_sec = max(0.2, u.voiced_sec / spd)
            self.consumed_personal_sec += eff_sec
            self.consumed_bridge_sec += eff_sec
            return u, float(spd)

        # Upsample high-value errors with 1.75x draw probability inside primary personal pool.
        weights = [1.75 if u.high_value_error else 1.0 for u in self.primary]
        u = self.rng.choices(self.primary, weights=weights, k=1)[0]
        speeds = self.policy["native_speeds"]
        spd = float(self.rng.choice(speeds)) if speeds else 1.0
        eff_sec = max(0.2, u.voiced_sec / spd)
        self.consumed_personal_sec += eff_sec
        return u, spd

    def next_batch(self) -> list[tuple[PersonalUtterance, float]]:
        batch: list[tuple[PersonalUtterance, float]] = []
        acc_sec = 0.0
        while len(batch) < self.max_batch and (not batch or acc_sec < self.batch_sec):
            u, spd = self._pick_one()
            batch.append((u, spd))
            acc_sec += max(0.2, u.voiced_sec / spd)
        return batch
