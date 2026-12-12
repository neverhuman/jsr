"""H313 K4: pinned single-core live decode CPU, R (--live-rerank FIT) vs B (defaults).

Each arm runs `isosyll transcribe --mode live --threads 1` on one core over the first N files (sorted). CPU
(user+sys) comes from wait4, minus the same arm's load-only CPU (one file, minimum of 3), so the extra model
load is reported separately and not counted in the decode ratio. Three rounds, order reversed on odd rounds
(ABBA); medians are reported. Prints one JSON object.

    python3 cpu_screen.py BIN MODEL_DIR FIT WAV_GLOB CORE N_FILES
"""
import glob
import json
import os
import statistics
import subprocess
import sys

BIN, MODEL, FIT, GLOB, CORE, N = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6])
ALL = sorted(glob.glob(GLOB))
ARMS = {"B": [], "R": ["--live-rerank", FIT]}


def run(arm, wavs):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    p = subprocess.Popen(["taskset", "-c", CORE, BIN, "transcribe", "--mode", "live", "--model", MODEL,
                          "--threads", "1", *ARMS[arm], *wavs],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    _, _, ru = os.wait4(p.pid, 0)
    return ru.ru_utime + ru.ru_stime, ru.ru_maxrss


load = {a: min(run(a, ALL[:1])[0] for _ in range(3)) for a in ARMS}
cpu = {a: [] for a in ARMS}
rss = {}
for r in range(3):
    for a in (("B", "R") if r % 2 == 0 else ("R", "B")):
        c, m = run(a, ALL[:N])
        cpu[a].append(round(c - load[a], 3))
        rss[a] = m
med = {a: statistics.median(x) for a, x in cpu.items()}
print(json.dumps({
    "files": N, "core": CORE,
    "decode_cpu_s": cpu, "median": med, "ratio_R_over_B": round(med["R"] / med["B"], 4),
    "load_cpu_s": load, "maxrss_kb": rss,
}))
