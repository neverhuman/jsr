#!/usr/bin/env bash
# Explicit bounded adaptation; outputs remain private, immutable and unactivated.
set -euo pipefail
umask 077
fail() { echo "personal-train: $*" >&2; exit 1; }
usage() { fail 'usage: train.sh DATASET_ID RUN_ID --steps N --runtime-sec N --baseline ABS --binary ABS --prepare-bin ABS [--rate normal|fast|turbo|all]'; }
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'usage: train.sh DATASET_ID RUN_ID --steps N --runtime-sec N --baseline ABS --binary ABS --prepare-bin ABS [--rate normal|fast|turbo|all]'
    exit 0
fi
(($# >= 2)) || usage
dataset_id=$1; run_id=$2; shift 2
repo=$(cd "$(dirname "$0")/../.." && pwd -P)
helper=$repo/python/ultra/personal/workflow.py
root=/home/ubuntu/.local/share/isosyll/personal-training
steps=; runtime=; baseline=; binary=; prepare=; rate=normal
while (($#)); do
    (($# >= 2)) || usage
    case "$1" in
        --steps) steps=$2 ;;
        --runtime-sec) runtime=$2 ;;
        --baseline) baseline=$2 ;;
        --binary) binary=$2 ;;
        --prepare-bin) prepare=$2 ;;
        --rate) rate=$2 ;;
        *) usage ;;
    esac
    shift 2
done
python3 "$helper" local-path "$baseline" "$binary" "$prepare"
[[ $(uname -s) == Linux ]] || fail 'run explicitly on the leased xbabe3 CUDA host'
[[ $steps =~ ^[1-9][0-9]{0,5}$ && $runtime =~ ^[1-9][0-9]{0,5}$ ]] || fail 'positive finite steps/runtime are required'
((runtime >= 30 && runtime <= 86400)) || fail 'runtime must be between 30 and 86400 seconds'
case "$rate" in normal|fast|turbo|all) ;; *) fail 'unknown rate profile' ;; esac
for path in "$baseline" "$binary" "$prepare"; do
    [[ $path == /* ]] || fail 'baseline, binary and prepare-bin must be explicit absolute paths'
done
[[ -x $binary && -x $prepare && -x $repo/.venv/bin/python ]] || fail 'required binary or existing Python environment missing'
if ! git -C "$repo" diff --quiet || ! git -C "$repo" diff --cached --quiet; then
    fail 'committed clean source required'
fi
[[ -z $(git -C "$repo" ls-files --others --exclude-standard crates python/ultra/personal ops/personal Cargo.toml Cargo.lock Justfile) ]] || fail 'uncommitted source files exist'
dataset=$(python3 "$helper" resolve "$root" "$dataset_id")
"$binary" personal snapshot-verify "$dataset"
"$binary" model verify --model "$baseline"
python3 "$helper" check-build "$repo" "$binary" "$baseline" "$prepare" >/dev/null
exec 9>/mnt/xbabe3-external/jsr/BENCH_LEASE.trainer
flock -n 9 || fail 'trainer lease unavailable; no job started'
gpu_used=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits)
if [[ ! $gpu_used =~ ^[0-9]+$ ]] || ((gpu_used >= 512)); then
    fail 'GPU busy; no job started and no existing job interrupted'
fi
reservation=$(python3 "$helper" reserve-run "$root" "$run_id")
output=$(printf '%s\n' "$reservation" | python3 "$helper" field output)
receipts=$(printf '%s\n' "$reservation" | python3 "$helper" field receipt_dir)
python3 "$helper" run-info "$root" "$run_id" "$repo" "$binary" "$dataset" "$baseline" "$prepare" "$steps" "$runtime" "$rate" >"$receipts/provenance.json"
export CUDA_VISIBLE_DEVICES=0
cd "$repo/python/ultra"
timeout --signal=TERM --kill-after=5s "${runtime}s" "$repo/.venv/bin/python" -m personal.pipeline \
    --snapshot "$dataset" --native-base-dir "$baseline" --out-dir "$output" \
    --base-ckpt /mnt/xbabe3-external/jsr/wer-push/H247/step450/step450_ema.pt \
    --base-sha256 6f892e05beb69aac4d857eaac9087bfc5bc9b8ddfad162b267bf73f3a9c6b600 \
    --device cuda:0 --mode lora --rate-profile "$rate" --no-replay \
    --base-weights ema --export-weights ema --export-wise-alpha 1.0 \
    --steps "$steps" --max-runtime-sec "$((runtime - 10))" --max-vram-gib 20 \
    --max-batch 1 --batch-sec 10 --max-utterance-sec 30 --seed 42 \
    --isosyll-bin "$binary" --prepare-bin "$prepare" >"$receipts/training.log" 2>&1 &
trainer_pid=$!
watch_budget() {
    while kill -0 "$trainer_pid" 2>/dev/null; do
        if ! python3 "$helper" guard "$root" >"$receipts/storage.json" 2>"$receipts/storage-error.txt"; then
            printf 'storage admission failed\n' >"$receipts/storage-failed.txt"
            kill -TERM "$trainer_pid" 2>/dev/null || true
            return
        fi
        sleep 2
    done
}
watch_budget & watcher_pid=$!
stop_owned_workers() {
    kill -TERM "$trainer_pid" "$watcher_pid" 2>/dev/null || true
    wait "$trainer_pid" 2>/dev/null || true
    wait "$watcher_pid" 2>/dev/null || true
}
trap stop_owned_workers EXIT INT TERM
status=0
wait "$trainer_pid" || status=$?
kill -TERM "$watcher_pid" 2>/dev/null || true
wait "$watcher_pid" 2>/dev/null || true
trap - EXIT INT TERM
[[ ! -e $receipts/storage-failed.txt ]] || status=1
python3 "$helper" guard "$root" >"$receipts/storage-final.json" || status=1
python3 "$helper" finish-run "$root" "$run_id" "$status"
((status == 0)) || fail "run failed (exit $status); all data/output/receipts retained at $receipts"
echo "Candidate retained at $output; unevaluated and unactivated. Receipts: $receipts"
