"""H309 K4: pinned single-core ABBA CPU screen, B (defaults) vs S (--session-bias).

First N S-half utterances by uid, grouped into chapters (PREREG section 3), one process per chapter,
all pinned to one core with --threads 1; CPU = user+sys from wait4. Order per round: AB, BA, AB, BA.
Prints the per-round S/B ratios and their median (gate: <= 1.03).

    python3 cpu_screen.py --isosyll BIN --model DIR --mode live|final --refs REFS --wav-dir DIR --core C
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sessions import group_sessions  # noqa: E402


def run(isosyll, model, mode, core, sessions, bias):
    cpu = 0.0
    for wavs in sessions:
        cmd = ["taskset", "-c", str(core), isosyll, "transcribe", "--json", "--threads", "1",
               "--mode", mode, "--model", model, *(["--session-bias"] if bias else []), *wavs]
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        _, status, ru = os.wait4(p.pid, 0)
        if os.waitstatus_to_exitcode(status):
            raise SystemExit(f"isosyll failed: {cmd[:8]}")
        cpu += ru.ru_utime + ru.ru_stime
    return cpu


def main():
    ap = argparse.ArgumentParser()
    for k in ("--isosyll", "--model", "--refs", "--wav-dir"):
        ap.add_argument(k, required=True)
    ap.add_argument("--mode", required=True, choices=("live", "final"))
    ap.add_argument("--core", type=int, required=True)
    ap.add_argument("--utts", type=int, default=96)
    ap.add_argument("--rounds", type=int, default=4)
    a = ap.parse_args()
    rows = sorted((json.loads(l) for l in open(a.refs) if l.strip()), key=lambda r: r["uid"])[: a.utts]
    groups = group_sessions(rows, "librispeech")
    sessions = [[str(Path(a.wav_dir) / f"{r['uid']}.wav") for r in groups[s]] for s in sorted(groups)]
    ratios = []
    for i in range(a.rounds):
        order = (False, True) if i % 2 == 0 else (True, False)
        t = {bias: run(a.isosyll, a.model, a.mode, a.core, sessions, bias) for bias in order}
        ratios.append(t[True] / t[False])
        print(json.dumps({"round": i, "order": "AB" if i % 2 == 0 else "BA", "B_cpu": round(t[False], 3),
                          "S_cpu": round(t[True], 3), "ratio": round(ratios[-1], 4)}), flush=True)
    print(json.dumps({"mode": a.mode, "core": a.core, "utterances": len(rows), "sessions": len(sessions),
                      "median_ratio": round(statistics.median(ratios), 4), "ratios": [round(r, 4) for r in ratios]}))


if __name__ == "__main__":
    main()
