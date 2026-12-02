"""Portable data admission: relocation, provenance, partitions, and corruption."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys
import wave

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from personal.dataset import DurationReplaySampler, load_snapshot_utterances  # noqa: E402
from personal.snapshot import assign_family_split, sha256_file, verify_snapshot  # noqa: E402


def write_inventory(root: Path) -> None:
    files = [{"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path),
              "bytes": path.stat().st_size}
             for path in sorted(root.rglob("*")) if path.is_file() and path.name != "MANIFEST.json"]
    manifest = {"version": 1, "snapshot_id": "fixture", "profile_id": "test-mic",
                "ledger_sha256": sha256_file(root / "ledger.jsonl"), "files": files}
    (root / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")


def family_for_split(split: str, *, prefix="fixture-family-") -> str:
    return next(f"{prefix}{index}" for index in range(1024)
                if assign_family_split(f"{prefix}{index}") == split)


def write_capture_snapshot(root: Path, records: list[dict], undone=()) -> None:
    """Build complete Rust-v1-compatible synthetic ledger, tables, and inventory."""
    ledger = []
    previous = "0" * 64
    payloads = [*records, *({"kind": "undo", "target_utt_id": identity,
                           "target_prompt_id": next(rec["prompt_id"] for rec in records
                                                    if rec["utt_id"] == identity),
                           "reason": "synthetic Undo", "at_ms": 6000}
                          for identity in undone)]
    for sequence, record in enumerate(payloads, 1):
        payload = json.dumps(record, separators=(",", ":"))
        digest = hashlib.sha256(f"{sequence}:{previous}:{payload}".encode()).hexdigest()
        ledger.append(f'{{"seq":{sequence},"prev_sha256":"{previous}","entry_sha256":"{digest}","payload":{payload}}}')
        previous = digest
    (root / "ledger.jsonl").write_text("\n".join(ledger) + "\n", encoding="utf-8")
    rows = []
    tables = {name: "" for name in ("train.tsv", "dev_all.tsv", "dev_normal.tsv", "dev_fast.tsv",
                                    "dev_turbo.tsv", "seal.tsv")}
    counts_split, counts_rate = {}, {}
    for record in records:
        if record["utt_id"] in undone or record["acoustic_drift"]:
            continue
        rate = record["rate"]
        row = {key: record[key] for key in ("utt_id", "session_id", "profile_id", "chain_revision_id",
                                            "attempt_id", "prompt_id", "family_id", "split", "audio_sha256",
                                            "display_text", "live_hyp", "final_hyp", "high_value_error", "target_rate")}
        row.update(text=record["spoken_text"], audio_path=record["audio_relpath"],
                   wav_sha256=sha256_file(root / record["audio_relpath"]),
                   label_weight=1.75 if record["high_value_error"] else 1.0,
                   measured_rate=rate["measured_bucket"])
        row.update({key: rate[key] for key in ("wpm", "syllables_per_sec", "bpe_tokens_per_sec",
                                              "voiced_sec", "total_sec", "ctc_feasible_25hz")})
        rows.append(row)
        line = f'{record["utt_id"]}\t{record["audio_relpath"]}\t{record["spoken_text"]}\t{rate["measured_bucket"]}\n'
        table = {"train": "train.tsv", "dev": "dev_all.tsv", "seal": "seal.tsv"}[record["split"]]
        tables[table] += line
        if record["split"] == "dev":
            tables[f'dev_{rate["measured_bucket"]}.tsv'] += line
        counts_split[record["split"]] = counts_split.get(record["split"], 0) + 1
        counts_rate[rate["measured_bucket"]] = counts_rate.get(rate["measured_bucket"], 0) + 1
    (root / "meta.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    for name, table in tables.items():
        (root / name).write_text(table, encoding="utf-8")
    summary = {"snapshot_id": "fixture", "snapshot_dir": str(root), "total_captures": len(rows),
               "total_voiced_sec": sum(row["voiced_sec"] for row in rows),
               "counts_by_split": counts_split, "counts_by_rate": counts_rate}
    (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    write_inventory(root)


def make_snapshot(root: Path) -> Path:
    root.mkdir()
    (root / "audio" / "pcm16k").mkdir(parents=True)
    records = []
    for index, split in enumerate(("train", "dev", "seal"), 1):
        identity = f"u{index}"
        audio = f"audio/pcm16k/{identity}.wav"
        raw = int(index * 500).to_bytes(2, "little") * 8000
        with wave.open(str(root / audio), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(raw)
        records.append({"kind": "capture_commit", "utt_id": identity, "session_id": "session1",
                        "profile_id": "test-mic", "chain_revision_id": "chain1", "attempt_id": index,
                        "prompt_id": f"p{index}", "family_id": family_for_split(split), "tier": "CorePhonetic",
                        "split": split, "sampling": None, "spoken_text": "HELLO WORLD",
                        "display_text": "HELLO WORLD", "live_hyp": "HELLO WORLD", "final_hyp": None,
                        "word_sim": 1.0, "char_sim": 1.0, "committed_at_ms": 5000,
                        "audio_relpath": audio, "audio_sha256": hashlib.sha256(raw).hexdigest(),
                        "target_rate": "normal", "high_value_error": False, "acoustic_drift": False,
                        "rate": {"words": 2, "syllables": 2, "est_bpe_tokens": 2, "wpm": 180.0,
                                 "syllables_per_sec": 4.0, "bpe_tokens_per_sec": 4.0,
                                 "measured_bucket": "normal", "voiced_sec": 0.5, "total_sec": 0.5,
                                 "ctc_feasible_25hz": True}})
    write_capture_snapshot(root, records)
    return root


def test_portable_snapshot_relocates_without_changing_source_or_holdouts(tmp_path):
    original = make_snapshot(tmp_path / "original")
    ledger_hash = sha256_file(original / "ledger.jsonl")
    relocated = tmp_path / "relocated"
    shutil.copytree(original, relocated)
    train = load_snapshot_utterances(str(relocated))
    assert [utt.utt_id for utt in train] == ["u1"]
    assert Path(train[0].audio_path).is_relative_to(relocated)
    assert [utt.utt_id for utt in load_snapshot_utterances(str(relocated), "dev")] == ["u2"]
    sealed = load_snapshot_utterances(str(relocated), "seal")
    assert [utt.utt_id for utt in sealed] == ["u3"]
    with pytest.raises(ValueError, match="split=train"):
        DurationReplaySampler(train, replay=sealed)
    assert sha256_file(original / "ledger.jsonl") == ledger_hash


@pytest.mark.parametrize("attack", ("escape", "absolute", "symlink", "extra", "pcm", "ledger", "split", "duplicate"))
def test_snapshot_rejects_corrupt_or_unconfined_transfers(tmp_path, attack):
    root = make_snapshot(tmp_path / "snapshot")
    meta = root / "meta.jsonl"
    rows = [json.loads(line) for line in meta.read_text().splitlines()]
    if attack in ("escape", "absolute"):
        rows[0]["audio_path"] = "../foreign.wav" if attack == "escape" else "/foreign.wav"
    elif attack == "symlink":
        audio = root / rows[0]["audio_path"]
        audio.unlink()
        audio.symlink_to(root / rows[1]["audio_path"])
    elif attack == "extra":
        (root / "undeclared.txt").write_text("foreign")
        with pytest.raises(ValueError, match="inventory"):
            verify_snapshot(str(root))
        return
    elif attack == "pcm":
        rows[0]["audio_sha256"] = "0" * 64
    elif attack == "ledger":
        path = root / "ledger.jsonl"
        path.write_text(path.read_text().replace("HELLO WORLD", "CHANGED TEXT", 1))
    elif attack == "split":
        rows[1]["split"] = "train"
    elif attack == "duplicate":
        rows.append(rows[0])
    meta.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_inventory(root)
    with pytest.raises(ValueError):
        verify_snapshot(str(root))


def test_wav_file_hash_and_pcm_hash_have_distinct_meanings(tmp_path):
    root = make_snapshot(tmp_path / "snapshot")
    _, rows = verify_snapshot(str(root))
    assert rows[0]["wav_sha256"] != rows[0]["audio_sha256"]
    rows[0]["wav_sha256"] = rows[0]["audio_sha256"]
    (root / "meta.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_inventory(root)
    with pytest.raises(ValueError, match="WAV-file"):
        verify_snapshot(str(root))
