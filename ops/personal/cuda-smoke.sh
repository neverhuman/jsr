#!/usr/bin/env bash
# One explicitly invoked smoke, under the shared trainer lease; never promotes weights.
set -euo pipefail
umask 077
fail() { echo "cuda-smoke: $*" >&2; exit 1; }
(($# == 4)) || fail 'usage: cuda-smoke.sh VERIFIED_SNAPSHOT VERIFIED_BASELINE FRESH_OUTPUT ISOSYLL_BINARY'
repo=$(cd "$(dirname "$0")/../.." && pwd -P)
root=/home/ubuntu/.local/share/isosyll/personal-training
prepare=${ISOSYLL_PREPARE_BIN:-/mnt/xbabe3-external/jsr/cargo-target/main/release/ultra-engine-prepare}
python3 "$repo/python/ultra/personal/workflow.py" local-path "$@" "$prepare"
[[ $(uname -s) == Linux ]] || fail 'run on the leased xbabe3 CUDA host'
[[ $1 == "$root/"* && $3 == "$root/"* && $1 != *'/../'* && $3 != *'/../'* ]] || fail 'snapshot/output must be in the private workspace'
[[ -d $root && ! -L $root && $(stat -c %a "$root") == 700 ]] || fail 'private workspace missing or not mode 0700'
[[ ! -e $3 && ! -L $3 ]] || fail 'output must be new'
[[ -x $prepare ]] || fail 'build ultra-engine-prepare with the pinned repository recipe first'
[[ -z $(git -C "$repo" status --porcelain --untracked-files=no) ]] || fail 'requires committed source under an exclusive checkout claim'
free=$(df -Pk "$root" | awk 'END {print $4}')
used=$(du -sk "$root" | awk '{print $1}')
# Reserve 2 GiB for optimizer/export and retain 22 GiB free throughout.
((free >= 24 * 1024 * 1024 && used <= 6 * 1024 * 1024)) || fail 'insufficient workspace/root budget for smoke'
exec 9>/mnt/xbabe3-external/jsr/BENCH_LEASE.trainer
flock -n 9 || fail 'trainer lease unavailable; GPU validation pending'
gpu_used=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits)
if [[ ! $gpu_used =~ ^[0-9]+$ ]] || ((gpu_used >= 512)); then
    fail 'GPU in use; do not interrupt jobs; validation pending'
fi
"$4" personal snapshot-verify "$1"
"$4" model verify --model "$2"
export CUDA_VISIBLE_DEVICES=0
cd "$repo/python/ultra"
# preflight happens before optimizer creation; timeout is an additional wall-clock bound.
# CUDA memory accounting and the 20 GiB process ceiling are enforced by the Python runner.
timeout --signal=TERM --kill-after=5s 180s "$repo/.venv/bin/python" -m personal.pipeline \
    --snapshot "$1" --native-base-dir "$2" --out-dir "$3" \
    --device cuda:0 --mode lora --rate-profile normal --no-replay \
    --base-weights ema --export-weights ema --export-wise-alpha 1.0 \
    --max-batch 1 --batch-sec 5 --max-utterance-sec 5 --max-runtime-sec 170 \
    --steps 1 --seed 42 --max-vram-gib 20 --isosyll-bin "$4" --prepare-bin "$prepare"
free=$(df -Pk "$root" | awk 'END {print $4}')
used=$(du -sk "$root" | awk '{print $1}')
((free >= 22 * 1024 * 1024 && used <= 8 * 1024 * 1024)) || fail 'postflight resource gate failed; preserve evidence'
echo 'Smoke export completed. Weights remain an unpromoted fixture; return and load-test explicitly.'
