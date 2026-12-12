#!/usr/bin/env python3
"""Evaluate a candidate (or v6.1.0 baseline) model dir on H308's speaker-disjoint TRAIN-holdout monitor.

Uses the exact shipped isosyll binary + ultra-score (pinned whisper_normalizer 1.0.1) so
baseline (H247/F3) and H308 step-500/1000/1500/2000 holdout WERs are 100% comparable on
the exact same decoder and normalization scale.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
from pathlib import Path

from whisper_normalizer.english import EnglishTextNormalizer


def transcribe_batch(
    isosyll_bin: str,
    model_dir: str,
    mode: str,
    wavs: list[str],
) -> dict[str, str]:
    cmd = [isosyll_bin, "transcribe", "--model", model_dir, "--mode", mode, "--json", *wavs]
    p = subprocess.run(cmd, check=True, capture_output=True, text=True)
    out: dict[str, str] = {}
    for line in p.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        key = obj.get("path") or obj.get("file") or obj.get("wav")
        text = obj.get("text", "")
        if key:
            out[str(key)] = str(text)
    return out


def eval_domain(
    name: str,
    refs_path: Path,
    isosyll_bin: str,
    model_dir: str,
    mode: str,
    ultra_score: str,
    out_dir: Path,
    jobs: int,
    norm: EnglishTextNormalizer,
) -> dict:
    refs = [json.loads(l) for l in refs_path.read_text().splitlines() if l.strip()]
    wavs = [r["wav"] for r in refs]
    chunk_sz = max(1, (len(wavs) + jobs - 1) // jobs)
    chunks = [wavs[i:i + chunk_sz] for i in range(0, len(wavs), chunk_sz)]

    hyps: dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(transcribe_batch, isosyll_bin, model_dir, mode, ch) for ch in chunks]
        for f in futs:
            hyps.update(f.result())

    score_in = out_dir / f"{name}.{mode}.whisper.jsonl"
    with score_in.open("w") as fh:
        for r in refs:
            raw_hyp = hyps.get(r["wav"], "")
            fh.write(json.dumps({
                "id": r["id"],
                "speaker": r["speaker"],
                "dataset": name,
                "ref": norm(r["ref"]),
                "hyp": norm(raw_hyp),
                "duration_s": r["duration_s"],
            }) + "\n")

    p = subprocess.run([ultra_score, str(score_in)], check=True, capture_output=True, text=True)
    res = json.loads(p.stdout)
    (out_dir / f"{name}.{mode}.score.json").write_text(json.dumps(res, indent=2) + "\n")
    ds = res["system_a"]["datasets"][name]
    c = ds["counts"]
    return {
        "utterances": ds["utterances"],
        "speakers": ds["speakers"],
        "words": c["ref_words"],
        "wer_pct": round(ds["wer"] * 100.0, 4),
        "S": c["substitutions"],
        "D": c["deletions"],
        "I": c["insertions"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--isosyll", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--mode", choices=["live", "final"], required=True)
    ap.add_argument("--holdout-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ultra-score", default="/home/ubuntu/jsr-data/wer-push-agy/bin/ultra-score")
    ap.add_argument("--jobs", type=int, default=32)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    holdout_dir = Path(args.holdout_dir)
    norm = EnglishTextNormalizer()

    results = {"mode": args.mode, "model_dir": args.model_dir, "domains": {}}
    for name in ("ls_train_other", "ami_train", "voxpopuli_train"):
        refs_path = holdout_dir / f"{name}.refs.jsonl"
        results["domains"][name] = eval_domain(
            name, refs_path, args.isosyll, args.model_dir, args.mode,
            args.ultra_score, out_dir, args.jobs, norm,
        )

    (out_dir / f"summary.{args.mode}.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
