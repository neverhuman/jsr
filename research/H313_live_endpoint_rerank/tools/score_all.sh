#!/usr/bin/env bash
# H313 scoring (PREREG fa375468): void checks on B, then R vs B paired per set (live mode).
set -uo pipefail
O=/mnt/xbabe3-external/jsr/realworld_dev/hyps/h313
SC=/mnt/xbabe3-external/jsr/cargo-target/main/release/ultra-score
H=/mnt/xbabe3-external/jsr/realworld_dev/hyps
declare -A VOID=([ami]=$H/v600/ami.live.whisper.jsonl [voxpopuli]=$H/v600/voxpopuli.live.whisper.jsonl
                 [s_half]=$H/h309/s_half.live.B.jsonl [c_half]=$H/h309/c_half.live.B.jsonl)
for set in s_half ami voxpopuli c_half; do
  b=$O/$set.live.B.jsonl; r=$O/$set.live.R.jsonl
  [[ -s $b && -s $r ]] || { echo "SKIP $set (not decoded yet)"; continue; }
  python3 - "$b" "${VOID[$set]}" "$r" <<'PY'
import json, sys
load = lambda p: {json.loads(l)["id"]: json.loads(l)["hyp"] for l in open(p)}
b, v, r = load(sys.argv[1]), load(sys.argv[2]), load(sys.argv[3])
d = [k for k in b if b[k] != v.get(k)]
print(f"VOID-CHECK {sys.argv[1].split('/')[-1]}: rows {len(b)} vs {len(v)}, diffs {len(d)}", d[:3])
ch = sum(b[k] != r.get(k) for k in b)
print(f"CHANGED {sys.argv[3].split('/')[-1]}: {ch}/{len(b)} hyps differ from B")
PY
  $SC "$b" "$r" --seed 20260101 > $O/$set.live.R_vs_B.score.json 2>/dev/null
  python3 - $O/$set.live.R_vs_B.score.json $set <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); d = r["comparison"]["macro_delta"]
sa, sb = r["system_a"], r["system_b"]
print(f"{sys.argv[2]:9s} live  B {100*sa['macro_wer']:.3f}  R {100*sb['macro_wer']:.3f}  "
      f"delta {100*d['delta']:+.3f} pp  [{100*d['lower']:+.3f}, {100*d['upper']:+.3f}]")
PY
done
