"""Explicit short-run adaptation settings shared by admission and execution."""
from dataclasses import dataclass


@dataclass
class PersonalTrainConfig:
    mode: str = "light"
    rate_profile: str = "normal"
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
    max_utterance_sec: float = 30.0
    max_runtime_sec: float = 0.0
    personal_share: float = 0.75
    specaug_enabled: bool = True
    seed: int = 42
    device: str = "cpu"
    base_weights: str = "model"
    base_checkpoint_sha256: str | None = None
