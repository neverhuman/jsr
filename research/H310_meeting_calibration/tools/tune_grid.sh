#!/usr/bin/env bash
# H310 step 1 (PREREG section 3): decode the H308 TRAIN holdouts at each grid value, per mode. No DEV.
# usage: tune_grid.sh ISOSYLL MODEL_DIR OUT_DIR
set -euo pipefail
BIN=$1 MODEL=$2 OUT=$3
LANE=$(cd "$(dirname "$0")/../../.." && pwd)
PY=${PY:-/home/ubuntu/jsr/.venv/bin/python}
SCORE=${ULTRA_SCORE:-/mnt/xbabe3-external/jsr/cargo-target/main/release/ultra-score}
HOLD=${HOLDOUT_DIR:-/mnt/xbabe3-external/jsr/h308/holdout_wavs}
declare -A GRID=([live]="0.24 0.50 0.75 1.00 1.50" [final]="0.0 0.25 0.50 0.75 1.00")
mkdir -p "$OUT"
for mode in live final; do
  for bp in ${GRID[$mode]}; do
    d=$OUT/$mode.bp$bp
    [[ -s $d/summary.$mode.json ]] && continue
    mkdir -p "$d"
    printf '#!/bin/sh\nsub=$1; shift\nexec %s "$sub" --blank-penalty %s "$@"\n' "$BIN" "$bp" > "$d/isosyll.sh"
    chmod +x "$d/isosyll.sh"
    nice -n 10 "$PY" "$LANE/research/H308_early_multidomain/tools/eval_train_holdout.py" --isosyll "$d/isosyll.sh" \
      --model-dir "$MODEL" --mode "$mode" --holdout-dir "$HOLD" --out-dir "$d" --ultra-score "$SCORE" --jobs 32
  done
done
"$PY" - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
for mode in ("live", "final"):
    rows = []
    for d in out.glob(f"{mode}.bp*"):
        s = json.loads((d / f"summary.{mode}.json").read_text())["domains"]
        rows.append((float(d.name.split("bp")[1]), {k: v["wer_pct"] for k, v in s.items()},
                     {k: (v["S"], v["D"], v["I"]) for k, v in s.items()}))
    rows.sort(key=lambda r: r[0])
    base = rows[0][1]  # the shipped value is the smallest grid point in each mode
    print(f"\n{mode}: bp | ami_train (S,D,I) | voxpopuli_train | ls_train_other | eligible")
    best = None
    for bp, w, sdi in rows:
        ok = (w["ls_train_other"] <= base["ls_train_other"] + 0.10
              and w["voxpopuli_train"] <= base["voxpopuli_train"] + 0.10)
        print(f"  {bp:.2f} | {w['ami_train']:.3f} {sdi['ami_train']} | {w['voxpopuli_train']:.3f} "
              f"{sdi['voxpopuli_train']} | {w['ls_train_other']:.4f} {sdi['ls_train_other']} | {'yes' if ok else 'no'}")
        if ok and bp != rows[0][0] and (best is None or w["ami_train"] < best[1]):
            best = (bp, w["ami_train"])
    if best and best[1] <= base["ami_train"] * 0.97:
        print(f"SELECTED {mode} --blank-penalty {best[0]:.2f} (ami_train {best[1]:.3f} vs {base['ami_train']:.3f})")
    else:
        print(f"NULL {mode}: no eligible value beats the shipped one on ami_train by >= 3% relative")
PY
