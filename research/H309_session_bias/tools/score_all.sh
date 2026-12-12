#!/usr/bin/env bash
# H309 scoring: void check (B grouped vs per-file baseline) then S vs B paired per set x mode.
set -uo pipefail
O=/mnt/xbabe3-external/jsr/realworld_dev/hyps/h309
SC=/mnt/xbabe3-external/jsr/cargo-target/main/release/ultra-score
V=/mnt/xbabe3-external/jsr/realworld_dev/hyps/v600
QC=/mnt/xbabe3-external/jsr/qualify-cache/work
for set in ami voxpopuli s_half c_half; do for mode in live final; do
  b=$O/$set.$mode.B.jsonl; s=$O/$set.$mode.S.jsonl
  [[ -s $b && -s $s ]] || { echo "SKIP $set.$mode (not decoded yet)"; continue; }
  # Void check: grouped baseline must equal per-file decoding (stored v6.0.0 hyps, same model).
  ref=""; [[ $set == ami || $set == voxpopuli ]] && ref=$V/$set.$mode.whisper.jsonl
  if [[ -n $ref && -s $ref ]]; then
    python3 - "$b" "$ref" <<'PY'
import json,sys
a={json.loads(l)["id"]:json.loads(l)["hyp"] for l in open(sys.argv[1])}
b={json.loads(l)["id"]:json.loads(l)["hyp"] for l in open(sys.argv[2])}
d=[k for k in a if a[k]!=b.get(k)]
print(f"VOID-CHECK {sys.argv[1].split('/')[-1]}: rows {len(a)} vs {len(b)}, diffs {len(d)}", d[:3])
PY
  fi
  $SC "$b" "$s" --seed 20260101 > $O/$set.$mode.S_vs_B.score.json 2>/dev/null
  python3 - $O/$set.$mode.S_vs_B.score.json $set $mode <<'PY'
import json,sys
r=json.load(open(sys.argv[1])); d=r["comparison"]["macro_delta"]
print(f"{sys.argv[2]:9s} {sys.argv[3]:5s} B {100*r['system_a']['macro_wer']:.3f}  S {100*r['system_b']['macro_wer']:.3f}  delta {100*d['delta']:+.3f} pp  [{100*d['lower']:+.3f}, {100*d['upper']:+.3f}]")
PY
done; done
