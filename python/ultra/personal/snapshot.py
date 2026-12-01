"""Read-only portable snapshot checks before Python may consume personal audio.

Rust owns the ledger schema and authoritative snapshot verification. These checks
also confine every Python read to the transferred, inventoried snapshot root.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import wave

SNAPSHOT_VERSION = 1


def assign_family_split(family_id: str) -> str:
    """Mirror Rust bank::assign_split without rewriting a stored family identity."""
    bucket = int(hashlib.sha256(family_id.encode("utf-8")).hexdigest()[:2], 16) * 100 // 256
    return "dev" if bucket < 15 else "seal" if bucket < 25 else "train"


def valid_prompt_split(tier: str, family_id: str, split: str) -> bool:
    """Mirror Rust's existing ErrorDrill-only training override, including v1 history."""
    if (tier not in ("CorePhonetic", "FastStress", "PersonalDomain", "ErrorDrill")
            or not isinstance(family_id, str) or split not in ("train", "dev", "seal")):
        return False
    return (split == assign_family_split(family_id)
            or (tier == "ErrorDrill" and split == "train"))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def read_json(text: str):
    return json.loads(text, object_pairs_hook=_unique_object,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def confined_path(root: Path, relative: str) -> Path:
    """Only single-root, relative POSIX paths without links are admissible."""
    path = PurePosixPath(relative)
    if (not relative or path.is_absolute() or "\\" in relative
            or any(part in ("", ".", "..") for part in relative.split("/"))):
        raise ValueError(f"unsafe snapshot path: {relative!r}")
    candidate = root
    for part in path.parts:
        candidate = candidate / part
        if candidate.is_symlink():
            raise ValueError(f"snapshot symlink: {relative!r}")
    if not candidate.is_file() or not candidate.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"snapshot file missing or escaped root: {relative!r}")
    return candidate


def _verify_ledger(root: Path, manifest: dict) -> dict[str, dict]:
    ledger_path = root / "ledger.jsonl"
    if sha256_file(ledger_path) != manifest["ledger_sha256"]:
        raise ValueError("snapshot ledger hash mismatch")
    previous = "0" * 64
    captures: dict[str, dict] = {}
    family_splits: dict[str, str] = {}
    undone: set[str] = set()
    data = ledger_path.read_text(encoding="utf-8")
    if data and not data.endswith("\n"):
        raise ValueError("incomplete snapshot ledger")
    for sequence, line in enumerate(data.splitlines(), 1):
        entry = read_json(line)
        if entry["seq"] != sequence or entry["prev_sha256"] != previous:
            raise ValueError(f"snapshot ledger sequence/link mismatch at {sequence}")
        # Preserve Rust's existing payload serialization, including float spelling.
        marker = re.search(r'"payload"\s*:\s*', line)
        if marker is None:
            raise ValueError("ledger payload missing")
        _, end = json.JSONDecoder().raw_decode(line, marker.end())
        payload_text = line[marker.end():end]
        computed = hashlib.sha256(f"{sequence}:{previous}:".encode() + payload_text.encode()).hexdigest()
        if computed != entry["entry_sha256"]:
            raise ValueError(f"snapshot ledger payload hash mismatch at {sequence}")
        previous = computed
        payload = entry["payload"]
        kind = payload["kind"]
        if kind == "capture_commit":
            identity = payload["utt_id"]
            if identity in captures or payload["profile_id"] != manifest["profile_id"]:
                raise ValueError("duplicate capture identity or mismatched profile")
            # Validate every historical capture before applying Undo. A withdrawal
            # cannot hide an invalid family partition from snapshot admission.
            if not valid_prompt_split(payload.get("tier"), payload["family_id"], payload["split"]):
                raise ValueError("snapshot capture tier/family partition mismatch")
            previous_split = family_splits.setdefault(payload["family_id"], payload["split"])
            if previous_split != payload["split"]:
                raise ValueError("prompt family changes its stored partition")
            captures[identity] = payload
        elif kind == "undo":
            undone.add(payload["target_utt_id"])
        elif kind not in ("skip", "eval_receipt"):
            raise ValueError(f"unknown ledger payload kind: {kind}")
    return {identity: value for identity, value in captures.items() if identity not in undone}


def verify_snapshot(snapshot_dir: str) -> tuple[Path, list[dict]]:
    """Verify inventory, both audio hashes, strict WAV format, and ledger provenance."""
    root = Path(snapshot_dir).absolute()
    if not root.is_dir() or any(p.is_symlink() for p in (root, *root.parents)):
        raise ValueError("snapshot root must be a real directory without symlinks")
    manifest_path = confined_path(root, "MANIFEST.json")
    manifest = read_json(manifest_path.read_text(encoding="utf-8"))
    if type(manifest.get("version")) is not int or manifest["version"] != SNAPSHOT_VERSION:
        raise ValueError("unsupported portable snapshot version")
    declared: set[str] = set()
    for spec in manifest["files"]:
        name = spec["path"]
        if name == "MANIFEST.json" or name in declared:
            raise ValueError("duplicate or recursive manifest identity")
        declared.add(name)
        path = confined_path(root, name)
        if path.stat().st_size != spec["bytes"] or sha256_file(path) != spec["sha256"]:
            raise ValueError(f"snapshot file hash/size mismatch: {name}")
    actual: set[str] = set()
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("snapshot contains a link or special file")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    if actual != declared | {"MANIFEST.json"} or not {"meta.jsonl", "ledger.jsonl", "summary.json"} <= declared:
        raise ValueError("snapshot inventory differs from manifest")
    captures = _verify_ledger(root, manifest)
    identities: set[str] = set()
    audio_paths: set[str] = set()
    rows: list[dict] = []
    for line in (root / "meta.jsonl").read_text(encoding="utf-8").splitlines():
        row = read_json(line)
        identity, audio = row["utt_id"], row["audio_path"]
        if identity in identities or audio in audio_paths or audio not in declared:
            raise ValueError("duplicate or undeclared utterance identity/audio")
        identities.add(identity)
        audio_paths.add(audio)
        rec = captures.get(identity)
        if rec is None or rec.get("acoustic_drift"):
            raise ValueError("snapshot utterance is not an active eligible ledger capture")
        for key in ("session_id", "profile_id", "chain_revision_id", "prompt_id", "family_id", "split", "audio_sha256", "target_rate"):
            if row[key] != rec[key]:
                raise ValueError(f"snapshot ledger provenance mismatch: {key}")
        if row["text"] != rec["spoken_text"] or audio != rec["audio_relpath"]:
            raise ValueError("snapshot text/audio provenance mismatch")
        if row["measured_rate"] != rec["rate"]["measured_bucket"]:
            raise ValueError("snapshot rate provenance mismatch")
        if any(not math.isclose(row[key], rec["rate"][key], rel_tol=1e-6, abs_tol=1e-7)
               for key in ("voiced_sec", "total_sec")):
            raise ValueError("snapshot duration provenance mismatch")
        if row["label_weight"] != (1.75 if rec["high_value_error"] else 1.0):
            raise ValueError("snapshot label weight provenance mismatch")
        if row["split"] not in ("train", "dev", "seal"):
            raise ValueError("invalid snapshot split")
        for key in ("voiced_sec", "total_sec", "label_weight"):
            if not math.isfinite(float(row[key])) or float(row[key]) <= 0:
                raise ValueError(f"invalid snapshot numeric field: {key}")
        path = confined_path(root, audio)
        with wave.open(str(path), "rb") as wav:
            if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth(), wav.getcomptype()) != (1, 16000, 2, "NONE"):
                raise ValueError("snapshot WAV must be 16 kHz mono PCM16")
            frames = wav.getnframes()
            raw = wav.readframes(frames)
            if not frames or len(raw) != frames * 2:
                raise ValueError("empty or truncated snapshot WAV")
        if sha256_file(path) != row["wav_sha256"] or hashlib.sha256(raw).hexdigest() != row["audio_sha256"]:
            raise ValueError("snapshot WAV-file or decoded-PCM hash mismatch")
        rows.append(row)
    return root, rows
