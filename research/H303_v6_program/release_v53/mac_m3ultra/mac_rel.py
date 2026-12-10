#!/usr/bin/env python3
"""R11-mac driver: 8 counterbalanced blocks of isosyll arms on the 730 panel, per-process energy via
proc_pid_rusage RUSAGE_INFO_V6 (ri_energy_nj), sampled every 50 ms until exit."""
import ctypes, glob, hashlib, json, os, subprocess, sys, time
lib = ctypes.CDLL('/usr/lib/libproc.dylib')
class RU(ctypes.Structure):
    _fields_ = [('uuid', ctypes.c_uint8 * 16), ('v', ctypes.c_uint64 * 56)]
def ru(pid):
    r = RU()
    return None if lib.proc_pid_rusage(pid, 6, ctypes.byref(r)) != 0 else (r.v[0] + r.v[1], r.v[40], r.v[28])
V = os.path.expanduser('~/jsr-engine-data/v6')
M = V + '/r11models'
ARMS = {
 "v52-live": ("v520mac/isosyll", "model/isosyll-model", "live"),
 "rel-live": ("isosyll-rel", "model/isosyll-model", "live"),
 "rel-final": ("isosyll-rel", "model/isosyll-model", "final"),
}
OLD = {
 'v52-final': ('v520mac/isosyll', 'model/isosyll-model', 'final'),
 'v60eng-final': ('isosyll-v60', 'model/isosyll-model', 'final'),
 'v60s20ffn-final': ('isosyll-v60', 'b_s20_final_v6_soup1_ffnw4', 'final'),
 'v60s20i8-final': ('isosyll-v60', 'b_i8_nvme600', 'final'),
 'v52-live': ('v520mac/isosyll', 'model/isosyll-model', 'live'),
 'v60eng-live': ('isosyll-v60', 'model/isosyll-model', 'live'),
 'v60w4-live': ('isosyll-v60', 'b_live_w4', 'live'),
}
names = list(ARMS)
wavs = sorted(glob.glob(V + '/panel730/*.wav'))
assert len(wavs) == 730
audio_s = sum((os.path.getsize(w) - 44) / 32000 for w in wavs)
out = V + '/r11mac-rel'; os.makedirs(out + '/tx', exist_ok=True)
log = open(out + '/receipts.jsonl', 'a')
for b in range(1, 5):
    k = (b - 1) % len(names)
    order = names[k:] + names[:k]
    if b % 2 == 0: order = order[::-1]
    for a in order:
        tx = f'{out}/tx/b{b}-{a}.jsonl'
        if os.path.exists(tx + '.done'): continue
        binp, model, mode = ARMS[a]
        p = subprocess.Popen([V + '/' + binp, 'transcribe', '--json', '--mode', mode, '--model', M + '/' + model] + wavs,
                             stdout=open(tx, 'w'), stderr=subprocess.DEVNULL, env=dict(os.environ, **({'MallocLargeCache': '1'} if a.endswith('-lc') else {})))
        t0 = time.time(); last = None
        while p.poll() is None:
            s = ru(p.pid)
            if s: last = s
            time.sleep(0.05)
        wall = time.time() - t0
        rec = {'block': b, 'arm': a, 'rc': p.returncode, 'wall_s': round(wall, 3), 'audio_s': round(audio_s, 2),
               'cpu_mach_per_audio_s': last[0] / audio_s, 'energy_mJ_per_audio_s': last[1] / 1e6 / audio_s,
               'max_phys_footprint_MB': round(last[2] / 2**20, 1),
               'transcripts_sha256': hashlib.sha256(open(tx, 'rb').read()).hexdigest()}
        log.write(json.dumps(rec) + '\n'); log.flush(); open(tx + '.done', 'w').close()
        print(json.dumps(rec), flush=True)
        time.sleep(10)
print('MAC-CAMPAIGN-DONE', flush=True)
