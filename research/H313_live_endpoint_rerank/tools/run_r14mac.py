#!/usr/bin/env python3
"""R14-mac (v6.2.0 H313 live-rerank Mac energy gate): 8 counterbalanced AB/BA blocks of
v6.1.0 release aarch64 binary + shipped model vs f70694bb aarch64 release build +
shipped model + lm/live-content-fit.json (5a36e403), both live and final modes,
730-utt panel, proc_pid_rusage RUSAGE_INFO_V6."""
import ctypes, glob, hashlib, json, os, subprocess, time

lib = ctypes.CDLL("/usr/lib/libproc.dylib")

class RU(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("v", ctypes.c_uint64 * 56)]

def ru(pid):
    r = RU()
    return None if lib.proc_pid_rusage(pid, 6, ctypes.byref(r)) != 0 else (r.v[0] + r.v[1], r.v[40], r.v[28])

V = os.path.expanduser("~/jsr-engine-data/v6")
M_BASE = V + "/r11models/model/isosyll-model"
M_CAND = V + "/r14mac_v620/v620-model"
B_BASE = V + "/install-v610/bin/isosyll"
B_CAND = V + "/r14mac_v620/isosyll-v620-f70694bb"

ARMS = {
    "v610-live":  (B_BASE, M_BASE, "live"),
    "v620-live":  (B_CAND, M_CAND, "live"),
    "v610-final": (B_BASE, M_BASE, "final"),
    "v620-final": (B_CAND, M_CAND, "final"),
}
names = list(ARMS)
wavs = sorted(glob.glob(V + "/panel730/*.wav"))
assert len(wavs) == 730, f"expected 730 wavs, got {len(wavs)}"
audio_s = sum((os.path.getsize(w) - 44) / 32000 for w in wavs)
out = V + "/r14mac_v620"
os.makedirs(out + "/tx", exist_ok=True)
log_path = out + "/receipts.jsonl"

with open(log_path, "a") as log:
    for b in range(1, 9):
        k = (b - 1) % len(names)
        order = names[k:] + names[:k]
        if b % 2 == 0:
            order = order[::-1]
        for a in order:
            tx = f"{out}/tx/b{b}-{a}.jsonl"
            if os.path.exists(tx + ".done"):
                continue
            binp, model, mode = ARMS[a]
            p = subprocess.Popen(
                [binp, "transcribe", "--json", "--mode", mode, "--model", model] + wavs,
                stdout=open(tx, "w"),
                stderr=subprocess.DEVNULL,
            )
            t0 = time.time()
            last = None
            while p.poll() is None:
                s = ru(p.pid)
                if s:
                    last = s
                time.sleep(0.05)
            wall = time.time() - t0
            rec = {
                "block": b,
                "arm": a,
                "rc": p.returncode,
                "wall_s": round(wall, 3),
                "audio_s": round(audio_s, 2),
                "cpu_mach_per_audio_s": last[0] / audio_s,
                "energy_mJ_per_audio_s": last[1] / 1e6 / audio_s,
                "max_phys_footprint_MB": round(last[2] / 2**20, 1),
                "transcripts_sha256": hashlib.sha256(open(tx, "rb").read()).hexdigest(),
            }
            log.write(json.dumps(rec) + "\n")
            log.flush()
            open(tx + ".done", "w").close()
            print(json.dumps(rec), flush=True)
            time.sleep(10)
print("R14MAC-8BLOCK-DONE", flush=True)
