"""H312 screen: pinned single-core decode CPU of live W4 post-training-quantised (PTQ) arms vs their INT8 oracles.

Each arm runs the shipped isosyll (v6.1.0) on one core with --threads 1. CPU (user+sys) comes from wait4,
minus the load-only CPU of the same arm (one file, minimum of 3), so the load-time W4 conversion is excluded.
`<arm>-oracle` runs the same W4 codes through the INT8 kernel, so it gives identical transcripts and the
ratio isolates the kernel. Three rounds, with the arm order reversed on odd rounds; medians are reported.

    python3 w4_cpu_screen.py BIN MODEL_DIR WAV_GLOB CORE N_FILES
"""
import glob
import os
import statistics
import subprocess
import sys

BIN, MODEL, GLOB, CORE, N = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
ALL = sorted(glob.glob(GLOB))


def cpu(v, wavs):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("ISOSYLL_W4_PTQ", None)
    if v:
        env["ISOSYLL_W4_PTQ"] = v
    p = subprocess.Popen(["taskset", "-c", CORE, BIN, "transcribe", "--mode", "live", "--model", MODEL,
                          "--threads", "1", *wavs], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    _, _, ru = os.wait4(p.pid, 0)
    return ru.ru_utime + ru.ru_stime


arms = ("", "pre-oracle", "pre", "all-oracle", "all")
load = {v: min(cpu(v, ALL[:1]) for _ in range(3)) for v in arms}
res = {v: [] for v in arms}
for r in range(3):
    for v in (arms if r % 2 == 0 else arms[::-1]):
        res[v].append(cpu(v, ALL[:N]) - load[v])
med = {v: statistics.median(x) for v, x in res.items()}
for v, x in res.items():
    ref = med[v + "-oracle"] if v in ("pre", "all") else med[""]
    print(f"{v or 'I8':11s} decode-cpu {med[v]:.2f}s  vs I8 {med[v] / med['']:.3f}  "
          f"vs own oracle {med[v] / ref:.3f}  {[round(y, 2) for y in x]}")
