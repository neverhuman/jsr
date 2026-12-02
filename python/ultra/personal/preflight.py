"""Checkpoint/tokenizer admission before adapter injection or optimizer creation."""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from train.asr import ASRModel, ModelConfig
from train.tokenizer import Tokenizer
from .lora import DEFAULT_LORA_TARGETS
from .snapshot import sha256_file

H247_MASTER = "/mnt/xbabe3-external/jsr/wer-push/H247/step450/step450_ema.pt"
H247_SHA256 = "6f892e05beb69aac4d857eaac9087bfc5bc9b8ddfad162b267bf73f3a9c6b600"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("personal training requires an explicit cpu or cuda[:INDEX] device")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable; CPU fallback is forbidden")
        index = device.index if device.index is not None else torch.cuda.current_device()
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {index} unavailable")
    return device


def validate_train_config(cfg) -> None:
    if cfg.steps < 1 or cfg.max_batch < 1 or cfg.warmup_steps < 0:
        raise ValueError("steps/max_batch must be positive; warmup_steps must be nonnegative")
    for name in ("batch_sec", "max_utterance_sec", "grad_clip", "encoder_lr", "heads_lr", "lora_lr"):
        value = getattr(cfg, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if cfg.mode not in ("light", "lora", "full"):
        raise ValueError(f"unknown adaptation mode: {cfg.mode}")
    if cfg.lora_rank < 1 or not math.isfinite(cfg.lora_alpha) or cfg.lora_alpha <= 0:
        raise ValueError("LoRA rank/alpha must be positive")
    if not math.isfinite(cfg.max_runtime_sec) or cfg.max_runtime_sec < 0:
        raise ValueError("max_runtime_sec must be finite and nonnegative")


def load_training_checkpoint(path: str, *, expected_sha256: str | None = None,
                             weights_source: str = "model") -> tuple[dict, ASRModel, dict]:
    """Load strictly; only pruned-loss helper keys may be omitted for exact RNNT."""
    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"checkpoint SHA256 {digest} != expected {expected_sha256}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not {"model", "model_config"} <= checkpoint.keys():
        raise ValueError("checkpoint requires model and model_config")
    if weights_source not in ("model", "ema") or not isinstance(checkpoint.get(weights_source), dict):
        raise ValueError(f"checkpoint has no requested {weights_source} state")
    config = replace(ModelConfig.from_dict(checkpoint["model_config"]), rnnt_loss="exact")
    model = ASRModel(config)
    state = {key: value.clone() for key, value in checkpoint[weights_source].items()
             if not key.startswith(("simple_am.", "simple_lm."))}
    model.load_state_dict(state, strict=True)
    for name, value in state.items():
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(f"non-finite checkpoint tensor: {name}")
    if model.joiner.out.out_features != config.vocab_rnnt or model.ctc_head.out_features != config.vocab_ctc:
        raise ValueError("checkpoint output dimensions disagree with configuration")
    return checkpoint, model, {"checkpoint_sha256": digest, "base_weights": weights_source,
                                "vocab_rnnt": config.vocab_rnnt, "vocab_ctc": config.vocab_ctc}


def lora_target_matches(model: nn.Module) -> dict[str, list[str]]:
    matches = {suffix: [] for suffix in DEFAULT_LORA_TARGETS}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            for suffix in matches:
                if name == suffix or name.endswith("." + suffix):
                    matches[suffix].append(name)
    missing = [suffix for suffix, names in matches.items() if not names]
    if missing:
        raise ValueError(f"LoRA targets matched no linear modules: {missing}")
    return matches


def validate_token_table(path: str, tokenizer: Tokenizer) -> None:
    rows = Path(path).read_text(encoding="utf-8").splitlines()
    want = [("<blk>", 0)] + [(tokenizer.sp.id_to_piece(i), i + 1) for i in range(tokenizer.vocab)]
    try:
        got = [(line.rsplit(maxsplit=1)[0], int(line.rsplit(maxsplit=1)[1])) for line in rows]
    except (ValueError, IndexError) as error:
        raise ValueError(f"invalid token table: {path}") from error
    if got != want:
        raise ValueError("token table differs from canonical blank-zero piece_id+1 mapping")


def load_tokenizers(checkpoint: dict, model: ASRModel, native_dir: str, *,
                    ctc_tokenizer_path: str | None = None,
                    ctc_tokenizer_sha256: str | None = None) -> tuple[Tokenizer, Tokenizer]:
    rnnt = Tokenizer(str(Path(native_dir) / "bpe.model"))
    if checkpoint.get("tokenizer_sha256") != rnnt.sha256:
        raise ValueError("checkpoint RNNT tokenizer hash missing or mismatched")
    if rnnt.num_outputs != model.cfg.vocab_rnnt:
        raise ValueError("canonical RNNT tokenizer dimension disagrees with checkpoint")
    validate_token_table(str(Path(native_dir) / "tokens.txt"), rnnt)
    if ctc_tokenizer_path is None:
        if model.cfg.vocab_ctc != model.cfg.vocab_rnnt:
            raise ValueError("different CTC/RNNT vocabularies require --ctc-tokenizer and its verified SHA256")
        ctc = rnnt
    else:
        ctc = Tokenizer(ctc_tokenizer_path)
        expected = ctc_tokenizer_sha256 or checkpoint.get("ctc_tokenizer_sha256")
        if expected is None or ctc.sha256 != expected:
            raise ValueError("CTC tokenizer requires a matching explicit or checkpoint hash")
    if ctc.num_outputs != model.cfg.vocab_ctc:
        raise ValueError("canonical CTC tokenizer dimension disagrees with checkpoint")
    return rnnt, ctc


def validate_encodings(utterances, encode_rnnt, encode_ctc, model: ASRModel) -> None:
    """Admission checks run on every training text before constructing the optimizer."""
    for utt in utterances:
        for name, encode, vocab in (("RNNT", encode_rnnt, model.cfg.vocab_rnnt),
                                     ("CTC", encode_ctc, model.cfg.vocab_ctc)):
            tokens = encode(utt.text)
            if not tokens or any(type(token) is not int or not 0 < token < vocab for token in tokens):
                raise ValueError(f"{name} encoding empty, blank, or out of range for {utt.utt_id}")
