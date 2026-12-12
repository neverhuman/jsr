#!/usr/bin/env python3
"""Build H308's deterministic speaker-disjoint TRAIN-holdout monitor and TRAIN reranker CV folds.

Selects ~300 utterances per domain strictly from TRAIN splits (zero DEV/O15 overlap):
  - LibriSpeech train-other-500 (disjoint speakers)
  - parquet_v2/ami_ihm (disjoint speakers, zero overlap with held-out lists)
  - parquet_v2/voxpopuli_en (disjoint speakers, zero overlap with held-out lists)

Also writes deterministic 2-fold speaker-clustered CV lists over the remaining TRAIN
speakers (excluding all holdout speakers) for the H308 TRAIN-only content-fit.json
reranker refit.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import os
import zlib
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf


def stable_rank(key: str, salt: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{salt}:{key}".encode()).digest()[:8], "little")


def collect_domain(
    name: str,
    parquet_files: list[str],
    target_utts: int,
    max_per_speaker: int,
    wav_dir: Path,
    salt: str,
) -> tuple[list[dict], list[str], list[str]]:
    """Scan metadata to pick disjoint holdout speakers (~target_utts) and materialize WAVs."""
    spk_counts: dict[str, int] = {}
    for fp in parquet_files:
        pf = pq.ParquetFile(fp)
        has_spk = "speaker" in pf.schema_arrow.names
        cols = ["id", "speaker"] if has_spk else ["id"]
        for batch in pf.iter_batches(batch_size=4096, columns=cols):
            d = batch.to_pydict()
            ids = d["id"]
            spks = d["speaker"] if has_spk else [str(u).split("-")[0] for u in ids]
            for s in spks:
                ss = str(s)
                spk_counts[ss] = spk_counts.get(ss, 0) + 1

    all_speakers = sorted(spk_counts.keys(), key=lambda s: stable_rank(s, salt))
    holdout_speakers: set[str] = set()
    est = 0
    for s in all_speakers:
        if est >= target_utts:
            break
        holdout_speakers.add(s)
        est += min(spk_counts[s], max_per_speaker)

    train_speakers = sorted(s for s in spk_counts if s not in holdout_speakers)

    out_dir = wav_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    per_spk_taken: dict[str, int] = {}
    rows: list[dict] = []

    for fp in parquet_files:
        pf = pq.ParquetFile(fp)
        has_spk = "speaker" in pf.schema_arrow.names
        cols = ["id", "text", "audio"] + (["speaker"] if has_spk else [])
        for batch in pf.iter_batches(batch_size=512, columns=cols):
            for r in batch.to_pylist():
                uid = str(r["id"])
                spk = str(r["speaker"]) if has_spk else uid.split("-")[0]
                if spk not in holdout_speakers:
                    continue
                if per_spk_taken.get(spk, 0) >= max_per_speaker:
                    continue
                text = str(r["text"]).strip()
                if not text:
                    continue
                raw = r["audio"]["bytes"] if isinstance(r["audio"], dict) else r["audio"]
                pcm, sr = sf.read(io.BytesIO(raw), dtype="int16")
                if sr != 16000 or pcm.ndim != 1 or len(pcm) < 8000 or len(pcm) > 16000 * 20:
                    continue
                idx = len(rows)
                wav_path = out_dir / f"{idx:04d}.wav"
                sf.write(wav_path, pcm, 16000, subtype="PCM_16")
                per_spk_taken[spk] = per_spk_taken.get(spk, 0) + 1
                rows.append({
                    "id": uid,
                    "speaker": spk,
                    "dataset": name,
                    "ref": text,
                    "wav": str(wav_path),
                    "duration_s": round(len(pcm) / 16000.0, 4),
                })

    return rows, sorted(holdout_speakers), train_speakers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ls-other-dir", required=True)
    ap.add_argument("--ami-dir", required=True)
    ap.add_argument("--vox-dir", required=True)
    ap.add_argument("--wav-out", required=True)
    ap.add_argument("--repo-out", required=True)
    ap.add_argument("--target-per-domain", type=int, default=300)
    args = ap.parse_args()

    wav_out = Path(args.wav_out)
    repo_out = Path(args.repo_out)
    wav_out.mkdir(parents=True, exist_ok=True)
    repo_out.mkdir(parents=True, exist_ok=True)

    domains = [
        ("ls_train_other", sorted(glob.glob(os.path.join(args.ls_other_dir, "*.parquet"))), 20),
        ("ami_train", sorted(glob.glob(os.path.join(args.ami_dir, "*.parquet"))), 30),
        ("voxpopuli_train", sorted(glob.glob(os.path.join(args.vox_dir, "*.parquet"))), 20),
    ]

    summary: dict[str, dict] = {}
    all_holdout_speakers: dict[str, list[str]] = {}
    all_holdout_ids: dict[str, list[str]] = {}
    cv_folds: dict[str, dict[str, list[str]]] = {}

    for name, files, max_per_spk in domains:
        assert files, f"No parquet files for {name}"
        rows, h_spks, t_spks = collect_domain(
            name, files, args.target_per_domain, max_per_spk, wav_out, salt=f"H308_HOLDOUT_V1:{name}"
        )
        refs_path = wav_out / f"{name}.refs.jsonl"
        with refs_path.open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

        id_list_path = repo_out / f"holdout_ids_{name}.txt"
        id_list_path.write_text("\n".join(r["id"] for r in rows) + "\n")
        id_sha = hashlib.sha256(id_list_path.read_bytes()).hexdigest()

        all_holdout_speakers[name] = h_spks
        all_holdout_ids[name] = [r["id"] for r in rows]

        fold0 = [s for s in t_spks if zlib.crc32(f"{name}:{s}".encode()) % 2 == 0]
        fold1 = [s for s in t_spks if zlib.crc32(f"{name}:{s}".encode()) % 2 == 1]
        cv_folds[name] = {"fold0": fold0, "fold1": fold1}

        summary[name] = {
            "utterances": len(rows),
            "total_audio_s": round(sum(r["duration_s"] for r in rows), 2),
            "holdout_speakers": len(h_spks),
            "remaining_train_speakers": len(t_spks),
            "cv_fold0_speakers": len(fold0),
            "cv_fold1_speakers": len(fold1),
            "holdout_ids_sha256": id_sha,
        }
        print(f"{name}: {summary[name]}")

    excl_path = repo_out / "holdout_excluded_speakers.json"
    excl_path.write_text(json.dumps(all_holdout_speakers, indent=2, sort_keys=True) + "\n")
    excl_sha = hashlib.sha256(excl_path.read_bytes()).hexdigest()

    cv_path = repo_out / "reranker_cv_speaker_folds.json"
    cv_path.write_text(json.dumps(cv_folds, indent=2, sort_keys=True) + "\n")
    cv_sha = hashlib.sha256(cv_path.read_bytes()).hexdigest()

    manifest = {
        "schema": "h308.train-holdout-manifest.v1",
        "domains": summary,
        "holdout_excluded_speakers_sha256": excl_sha,
        "reranker_cv_speaker_folds_sha256": cv_sha,
    }
    (repo_out / "train_holdout_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
