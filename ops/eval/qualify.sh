#!/usr/bin/env bash
# One verdict per model candidate, through the shipped decoder (python/ultra/tools/qualify.py).
#
#   ops/eval/qualify.sh final EXPORT_DIR OUT_DIR      # export -> candidate bundle -> verdict
#   ops/eval/qualify.sh live  BUNDLE_DIR OUT_DIR --bundle
#
# OUT_DIR receives qualify.json and qualify.md only; put it in the wave's research/H<N>_*/ folder.
# Host paths come from the environment; the defaults are the integration host's (H0) layout:
#   QUALIFY_ISOSYLL   released isosyll binary           QUALIFY_BASELINE  released isosyll-model/ bundle
#   QUALIFY_SCORE     ultra-score                       QUALIFY_PREPARE   ultra-engine-prepare
#   QUALIFY_S_HALF    DEV selection half (refs.jsonl + wav/)
#   QUALIFY_C_HALF    DEV description half              QUALIFY_CACHE     bundles, decodes, baseline cache
#   QUALIFY_JOBS      parallel decode processes (default 32)
#   QUALIFY_PIN_CORE  if set, also run the pinned single-core ABBA CPU screen on this core
set -Eeuo pipefail
[[ $# -ge 3 ]] || { sed -n '2,13p' "$0"; exit 2; }
mode=$1 src=$2 out=$3
kind=--export
[[ ${4:-} == --bundle ]] && kind=--bundle
root=$(cd "$(dirname "$0")/../.." && pwd)
data=/mnt/xbabe3-external/jsr
isosyll=${QUALIFY_ISOSYLL:-$data/release-dl/v600-install/bin/isosyll}
baseline=${QUALIFY_BASELINE:-$data/release-dl/v600-install/share/isosyll/model}
for f in "$isosyll" "$baseline/MANIFEST"; do
	[[ -e $f ]] || { echo "qualify: missing $f; repair: install the latest release (install.sh --prefix) or set QUALIFY_*" >&2; exit 2; }
done
out=$(realpath -m "$out")
cd "$root/python/ultra"
exec python3 -m tools.qualify --mode "$mode" "$kind" "$(realpath "$src")" --out "$out" \
	--baseline "$baseline" --isosyll "$isosyll" \
	--ultra-score "${QUALIFY_SCORE:-${CARGO_TARGET_DIR:-$root/target}/release/ultra-score}" \
	--prepare "${QUALIFY_PREPARE:-${CARGO_TARGET_DIR:-$root/target}/release/ultra-engine-prepare}" \
	--set "s=${QUALIFY_S_HALF:-$data/wer-push/shared/s_half}" --set "c=${QUALIFY_C_HALF:-$data/rel41/c_half}" \
	--cache "${QUALIFY_CACHE:-$data/qualify-cache}" --jobs "${QUALIFY_JOBS:-32}" \
	${QUALIFY_PIN_CORE:+--pin-core "$QUALIFY_PIN_CORE"}
