"""Multi-rate, microphone-locked personal ASR fine-tuning and export for Isosyll / JSR.

Lives under `python/ultra/` per `agent/boundaries.toml` (produces model bundles only;
Rust `ultra-engine-prepare` and `ultra-eval` own quantization, scoring, and promotion gates).
"""
from __future__ import annotations

from .dataset import (
    DurationReplaySampler,
    PersonalUtterance,
    RATE_POLICIES,
    load_snapshot_utterances,
    select_utterances_for_rate,
    speed_perturb_pcm,
)
from .finetune import (
    PersonalTrainConfig,
    assert_frozen_invariance,
    configure_trainable_params,
    enforce_frozen_eval,
    finetune_personal,
    wise_ft_interpolate,
)
from .lora import LoRALinear, inject_lora, merge_lora

__all__ = [
    "DurationReplaySampler",
    "LoRALinear",
    "PersonalTrainConfig",
    "PersonalUtterance",
    "RATE_POLICIES",
    "assert_frozen_invariance",
    "configure_trainable_params",
    "enforce_frozen_eval",
    "finetune_personal",
    "inject_lora",
    "load_snapshot_utterances",
    "merge_lora",
    "select_utterances_for_rate",
    "speed_perturb_pcm",
    "wise_ft_interpolate",
]
