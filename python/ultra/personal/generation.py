"""Assemble an explicit candidate from a complete verified native baseline."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

from .dataset import RATE_POLICIES
from .checkpoint import checked_output_path, sync_directory, write_json
from .snapshot import confined_path, sha256_file

PREPARED_FILES = {"arch.json", "weights.int8.safetensors", "tokens.txt", "bpe.model", "mel_fbank.f32"}
ROOT_WEIGHT_FILES = {"weights.safetensors", "weights.int8.safetensors"}


def verify_model_inventory(model_dir: str) -> dict[str, str]:
    root = Path(model_dir).absolute()
    if any(path.is_symlink() for path in (root, *root.parents)):
        raise ValueError("model root contains a symlink")
    manifest = confined_path(root, "MANIFEST")
    entries: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        try:
            digest, relative = line.split("  ", 1)
        except ValueError as error:
            raise ValueError("invalid model MANIFEST line") from error
        if relative in entries or relative == "MANIFEST" or len(digest) != 64:
            raise ValueError("duplicate or invalid model MANIFEST identity")
        path = confined_path(root, relative)
        if sha256_file(path) != digest:
            raise ValueError(f"model asset hash mismatch: {relative}")
        entries[relative] = digest
    actual: set[str] = set()
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("model contains a symlink or special file")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    if actual != entries.keys() | {"MANIFEST"}:
        raise ValueError("model MANIFEST does not cover the complete bundle")
    required = {"arch.json", "tokens.txt", "bpe.model", "mel_fbank.f32", "final/arch.json",
                "lm/live.ulm", "lm/final.ulm", "lm/t2.utfr"}
    if not required <= entries.keys():
        raise ValueError("native baseline lacks required live/final/LM/tokenizer assets")
    return entries


def write_manifest(model_dir: str) -> str:
    root = Path(model_dir)
    entries = []
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("cannot manifest a symlink")
        if path.is_file() and path != root / "MANIFEST":
            entries.append((path.relative_to(root).as_posix(), sha256_file(path)))
    manifest = root / "MANIFEST"
    manifest.write_text("".join(f"{digest}  {name}\n" for name, digest in sorted(entries)), encoding="utf-8")
    manifest.chmod(0o600)
    return str(manifest)


def _run(command: list[str], *, timeout: int, receipts: Path | None = None,
         stage: str = "command"):
    """Retain subprocess diagnostics inside an already-private generation attempt."""
    def text(value):
        return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value

    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True,
                                timeout=timeout)
    except BaseException as error:
        if receipts is not None:
            write_json({"command": command, "state": "failed", "error_type": type(error).__name__,
                        "message": str(error), "stdout": text(getattr(error, "stdout", None)),
                        "stderr": text(getattr(error, "stderr", None))}, receipts / f"{stage}.json")
        raise
    if receipts is not None:
        write_json({"command": command, "state": "completed",
                    "stdout": text(getattr(result, "stdout", None)),
                    "stderr": text(getattr(result, "stderr", None))}, receipts / f"{stage}.json")
    return result


def rust_verify(isosyll_bin: str, model_dir: str, *, receipts: Path | None = None,
                stage: str = "model-verify") -> None:
    _run([isosyll_bin, "model", "verify", "--model", model_dir], timeout=120,
         receipts=receipts, stage=stage)


def smoke_model_load(isosyll_bin: str, model_dir: str, wav_path: str, *,
                     receipts: Path | None = None) -> None:
    """Both product decoding paths must load; silence is an isolated synthetic fixture."""
    for mode in ("live", "final"):
        _run([isosyll_bin, "transcribe", "--model", model_dir, "--mode", mode,
              "--threads", "1", "--json", wav_path], timeout=120,
             receipts=receipts, stage=f"load-{mode}")


def verify_prepared(prepared: Path, fp32_dir: str, baseline: dict[str, str]) -> None:
    if {path.name for path in prepared.iterdir()} != PREPARED_FILES:
        raise ValueError("prepared export inventory differs from known root acoustic assets")
    if any(path.is_symlink() or not path.is_file() for path in prepared.iterdir()):
        raise ValueError("prepared export contains a link or nested directory")
    arch = json.loads((prepared / "arch.json").read_text(encoding="utf-8"))
    source_arch = json.loads((Path(fp32_dir) / "arch.json").read_text(encoding="utf-8"))
    if arch.get("schema") != "ultra.r1-weights/v1" or arch.get("int8", {}).get("self_contained") is not True:
        raise ValueError("prepared export must be a self-contained native INT8 architecture")
    specs = arch.get("files", {})
    if set(specs) != {"weights_int8", "tokens", "bpe", "mel_fbank"}:
        raise ValueError("prepared architecture contains unexpected root acoustic references")
    for key, name in (("weights_int8", "weights.int8.safetensors"), ("tokens", "tokens.txt"),
                      ("bpe", "bpe.model"), ("mel_fbank", "mel_fbank.f32")):
        if specs[key].get("path") != name or specs[key].get("sha256") != sha256_file(prepared / name):
            raise ValueError(f"prepared architecture has an invalid asset hash/path: {key}")
        if name in baseline and name not in ROOT_WEIGHT_FILES and specs[key]["sha256"] != baseline[name]:
            raise ValueError(f"prepared export changed protected asset {name}")
    source = arch.get("source", {})
    if (not source.get("checkpoint_sha256")
            or source != source_arch.get("source")
            or source.get("tokenizer_sha256") != baseline["bpe.model"]):
        raise ValueError("prepared architecture does not identify the requested FP32 checkpoint/tokenizer")


def sync_tree(root: Path) -> None:
    paths = list(root.rglob("*"))
    for path in paths:
        if path.is_file():
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
    for path in [*sorted((p for p in paths if p.is_dir()), key=lambda p: len(p.parts), reverse=True), root]:
        directory = os.open(path, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def assemble_generation_bundle(fp32_dir: str, native_base_dir: str, out_gen_dir: str, *,
                               rate_profile: str, prepare_bin: str, isosyll_bin: str) -> dict:
    """Replace only root acoustics; preserve every final/LM/tokenizer byte and run Rust gates."""
    if rate_profile not in RATE_POLICIES:
        raise ValueError("unknown rate profile")
    out = checked_output_path(out_gen_dir)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"generation destination already exists: {out}")
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".generation-{out.name}-", dir=out.parent))
    sync_directory(out.parent)
    stage = "baseline-verification"
    published = False

    def status(state: str, error: BaseException | None = None) -> None:
        receipt = {"schema": "isosyll.personal-generation-status.v1", "state": state,
                   "stage": stage, "work_dir": str(work), "generation_dir": str(out),
                   "published": published, "evaluated": False, "activated": False}
        if error is not None:
            receipt.update(error_type=type(error).__name__, message=str(error))
        write_json(receipt, work / "STATUS.json", replace=True)

    try:
        status("running")
        baseline = verify_model_inventory(native_base_dir)
        rust_verify(isosyll_bin, native_base_dir, receipts=work, stage="baseline-verify")
        stage = "preparation"
        status("running")
        prepared = work / "prepared"
        _run([prepare_bin, "--weights", fp32_dir, "--out", str(prepared)], timeout=180,
             receipts=work, stage="prepare")
        verify_prepared(prepared, fp32_dir, baseline)
        stage = "assembly"
        status("running")
        candidate = work / "candidate"
        shutil.copytree(native_base_dir, candidate)
        base_arch = json.loads((candidate / "arch.json").read_text(encoding="utf-8"))
        for key in ("weights", "weights_int8"):
            old_name = base_arch.get("files", {}).get(key, {}).get("path")
            if old_name is not None:
                if old_name not in ROOT_WEIGHT_FILES:
                    raise ValueError("baseline root architecture references an unexpected weight path")
                (candidate / old_name).unlink()
        protected = {name for name in baseline if name.startswith(("final/", "lm/"))
                     or name in ("tokens.txt", "bpe.model", "mel_fbank.f32")}
        # A prepared root must contain no nested directories or unexpected publication metadata.
        replaced = []
        for source in sorted(prepared.iterdir()):
            if source.is_symlink() or not source.is_file():
                raise ValueError("prepared acoustics contain a link or nested directory")
            name = source.name
            if name in protected:
                if sha256_file(source) != baseline[name]:
                    raise ValueError(f"prepared export changed protected asset {name}")
                continue
            if name == "MANIFEST" or name == "POLICY.json":
                raise ValueError("unexpected metadata in prepared acoustic assets")
            shutil.copyfile(source, candidate / name)
            replaced.append(name)
        if "arch.json" not in replaced or not any("weights" in name for name in replaced):
            raise ValueError("prepared export lacks root acoustic architecture/weights")
        for name in protected:
            if sha256_file(candidate / name) != baseline[name]:
                raise ValueError(f"generation changed protected baseline asset {name}")
        policy = {"informational_only": True, "activation": "explicit --model selection",
                  "evaluated": False, **RATE_POLICIES[rate_profile]["decode_policy"]}
        (candidate / "POLICY.json").write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
        write_manifest(str(candidate))
        verify_model_inventory(str(candidate))
        stage = "candidate-verification"
        status("running")
        rust_verify(isosyll_bin, str(candidate), receipts=work, stage="candidate-verify")
        silence = work / "load-smoke.wav"
        with wave.open(str(silence), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\0\0" * 8000)
        stage = "model-load-smoke"
        status("running")
        smoke_model_load(isosyll_bin, str(candidate), str(silence), receipts=work)
        for path in candidate.rglob("*"):
            path.chmod(0o700 if path.is_dir() else 0o600)
        candidate.chmod(0o700)
        sync_tree(candidate)
        stage = "publication"
        status("running")
        # Atomic publication under a parent owned by this training workflow.
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"generation destination already exists: {out}")
        os.rename(candidate, out)
        published = True
        sync_directory(out.parent)
        stage = "completed"
        status("completed")
        sync_tree(work)
    except BaseException as error:
        try:
            status("publication_uncertain" if published else "failed", error)
        except (OSError, ValueError) as receipt_error:
            error.add_note(f"Generation work retained at {work}; status write failed: {receipt_error}")
        raise
    return {"generation_dir": str(out), "manifest": str(out / "MANIFEST"), "policy": policy,
            "manifest_sha256": sha256_file(out / "MANIFEST"),
            "protected_assets": len(protected), "model_load_smoke": ["live", "final"],
            "work_dir": str(work), "status_receipt": str(work / "STATUS.json"),
            "evaluated": False, "activated": False}
