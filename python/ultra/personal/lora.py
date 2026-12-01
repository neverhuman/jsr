"""Pure-PyTorch FP32 LoRA injection and exact weight merging for Isosyll R1 Conformer-RNNT.

Merges `W' = W + (alpha / r) * B @ A` back into standard `nn.Linear` layers before export so
`r1_to_safetensors.py` and Rust `ultra-engine-prepare` (INT8) require zero schema changes.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
from torch import nn

DEFAULT_LORA_TARGETS = ("att.qkv", "att.out", "w1", "w2", "joiner.enc_proj")


class LoRALinear(nn.Module):
    """Drop-in wrapper adding low-rank FP32 residual `x @ A^T @ B^T * (alpha / r)` to an `nn.Linear`."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be >= 1")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)

        # Freeze base weights & bias while training only low-rank adapters A, B.
        for p in self.base.parameters():
            p.requires_grad = False

        self.lora_a = nn.Parameter(torch.empty(self.rank, base.in_features, dtype=base.weight.dtype, device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, self.rank, dtype=base.weight.dtype, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = (x @ self.lora_a.t()) @ self.lora_b.t()
        return base_out + delta * self.scale

    @torch.no_grad()
    def to_merged_linear(self) -> nn.Linear:
        """Return a fresh standard `nn.Linear` containing `W + (alpha / r) * B @ A`."""
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        delta_w = (self.lora_b @ self.lora_a) * self.scale
        merged.weight.copy_(self.base.weight + delta_w)
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


def inject_lora(
    model: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    target_suffixes: Iterable[str] = DEFAULT_LORA_TARGETS,
) -> list[str]:
    """Replace matching `nn.Linear` submodules inside `model` with `LoRALinear` adapters."""
    suffixes = tuple(target_suffixes)
    replaced: list[str] = []

    def _walk(parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear) and any(
                child_name == s or full_name == s or full_name.endswith(f".{s}") for s in suffixes
            ):
                setattr(parent, child_name, LoRALinear(child, rank=rank, alpha=alpha))
                replaced.append(full_name)
            else:
                _walk(child, full_name)

    _walk(model, "")
    return replaced


@torch.no_grad()
def merge_lora(model: nn.Module) -> list[str]:
    """Fold every `LoRALinear` back into a plain `nn.Linear` (restoring exact base state_dict keys)."""
    merged_names: list[str] = []

    def _walk(parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, LoRALinear):
                setattr(parent, child_name, child.to_merged_linear())
                merged_names.append(full_name)
            else:
                _walk(child, full_name)

    _walk(model, "")
    return merged_names
