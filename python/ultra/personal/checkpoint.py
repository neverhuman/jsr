"""Unevaluated interpolation candidates and private, durable run artifact writes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

import torch


def checked_output_path(path: str | Path) -> Path:
    """Refuse links in output paths without following or repairing them."""
    path = Path(path).absolute()
    if ".." in path.parts or any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("personal output path contains a symlink or parent escape")
    return path


def sync_directory(path: str | Path) -> None:
    directory = os.open(path, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def write_json(payload: dict, path: str | Path, *, replace: bool = False) -> None:
    """Publish complete private JSON, syncing file and directory before acknowledgment.

    Final artifacts use create-new publication. Only an owned run's mutable status
    receipt may use replacement. Failed staging files remain available for diagnosis.
    """
    path = checked_output_path(path)
    if not replace and os.path.lexists(path):
        raise FileExistsError(path)
    data = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".personal-json-", dir=path.parent)
    published = False
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
        published = True
        sync_directory(path.parent)
    finally:
        if published and os.path.exists(temporary):
            os.unlink(temporary)


def ensure_checkpoint_outputs_fresh(path: str, wise_alphas: tuple[float, ...] = ()) -> None:
    """Admit all checkpoint and summary destinations before creating an optimizer."""
    paths = [path, path + ".summary.json"]
    for alpha in wise_alphas:
        tag = f"a{int(round(alpha * 100)):03d}"
        candidate = os.path.splitext(path)[0] + f".wise_{tag}.pt"
        paths.extend((candidate, candidate + ".summary.json"))
    for candidate in paths:
        checked_output_path(candidate)
        if os.path.lexists(candidate):
            raise FileExistsError(candidate)


@torch.no_grad()
def wise_ft_interpolate(base_sd: dict[str, torch.Tensor], tuned_sd: dict[str, torch.Tensor],
                        alpha: float) -> dict[str, torch.Tensor]:
    """WiSE-FT interpolation; creating a candidate conveys no evaluation result."""
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("WiSE alpha must be finite and in [0,1]")
    out = {}
    for key, base in base_sd.items():
        if key in tuned_sd and base.is_floating_point():
            out[key] = ((1.0 - alpha) * base.float() + alpha * tuned_sd[key].float()).to(base.dtype)
        else:
            out[key] = base.clone()
    return out


def save_checkpoint(payload: dict, path: str) -> None:
    """Publish a private checkpoint without overwriting an existing candidate."""
    ensure_checkpoint_outputs_fresh(path)
    parent = str(checked_output_path(path).parent)
    os.makedirs(parent, mode=0o700, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".personal-", suffix=".pt", dir=parent)
    published = False
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        published = True
        sync_directory(parent)
    finally:
        if published:
            os.unlink(temporary)
