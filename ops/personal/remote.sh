#!/usr/bin/env bash
# Explicit durable export/transfer stages. No capture, training, deletion or activation.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd -P)
helper=$repo/python/ultra/personal/workflow.py
fail() { echo "personal-remote: $*" >&2; exit 1; }
usage() {
    echo 'usage: remote.sh export PROFILE_ID [SAFE_ID] | push SNAPSHOT SAFE_ID | preflight SAFE_ID | pull RUN_ID FRESH_LOCAL_DIR [normal|fast|turbo|all]' >&2
    exit 2
}
(($# >= 2)) || usage
stage=$1; shift
host=${ISOSYLL_TRAIN_HOST:-xbabe3}
host=$(python3 "$helper" ssh-host "$host")
# Personal bytes travel only over SSH; never honor alternate rsync transports.
unset RSYNC_RSH RSYNC_CONNECT_PROG RSYNC_PROXY
remote_root=/home/ubuntu/.local/share/isosyll/personal-training
remote_repo=/home/ubuntu/jsr
remote_bin=${ISOSYLL_REMOTE_BIN:-/home/ubuntu/.local/bin/isosyll}
local_bin=${ISOSYLL_BIN:-$repo/target/aarch64-apple-darwin/release/isosyll}
python3 "$helper" local-path "$local_bin" "$remote_bin"
[[ $local_bin == /* && -x $local_bin ]] || fail 'ISOSYLL_BIN must be an absolute current native executable'
[[ $remote_bin =~ ^/[a-zA-Z0-9_./-]+$ && $remote_bin != */../* && $remote_bin != */.. ]] || fail 'unsafe remote binary path'
safe_id() { [[ $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$ && $1 != *..* ]] || fail 'ID must be one safe name'; }
field() { python3 "$helper" field "$1"; }
remote() {
    # Arguments are fixed paths, validated safe identifiers, hashes or integers.
    ssh -o BatchMode=yes "$host" "python3 - $*" <"$helper"
}
guard() { remote guard "$remote_root"; }
case "$stage" in
    export)
        (($# == 1 || $# == 2)) || usage
        profile=$1; safe_id "$profile"
        id=${2:-$(python3 -c 'import secrets; print("snap_" + secrets.token_hex(16))')}
        safe_id "$id"
        personal_root=${ISOSYLL_PERSONAL_DIR:-$HOME/Library/Application Support/isosyll/personal}
        python3 "$helper" export "$repo" "$local_bin" "$personal_root" "$profile" "$id"
        ;;
    push)
        (($# == 2)) || usage
        snapshot=$1; id=$2; safe_id "$id"
        python3 "$helper" local-path "$snapshot"
        "$local_bin" personal snapshot-verify "$snapshot"
        facts=$(python3 "$helper" identity "$snapshot" "$id")
        snapshot=$(printf '%s\n' "$facts" | field snapshot_dir)
        profile=$(printf '%s\n' "$facts" | field profile_id); safe_id "$profile"
        digest=$(printf '%s\n' "$facts" | field manifest_sha256)
        size=$(printf '%s\n' "$facts" | field file_bytes)
        reservation=$(remote reserve "$remote_root" "$profile" "$id" "$digest" "$size")
        incoming=$(printf '%s\n' "$reservation" | field incoming)
        destination=$(printf '%s\n' "$reservation" | field destination)
        [[ $incoming == "$remote_root/.incoming-$digest" && $destination == "$remote_root/datasets/$profile/$id" ]] || fail 'unexpected remote reservation paths'
        rsync -a -e 'ssh -o BatchMode=yes' --chmod=Du=rwx,Dgo=,Fu=rw,Fgo= -- "$snapshot/" "$host:$incoming/"
        remote incoming "$remote_root" "$profile" "$id" "$digest"
        ssh -o BatchMode=yes "$host" "$remote_bin personal snapshot-verify $incoming"
        ssh -o BatchMode=yes "$host" "$remote_bin personal snapshot-import $incoming --out $destination"
        remote finish "$remote_root" "$profile" "$id" "$digest" "$remote_bin"
        "$local_bin" personal snapshot-verify "$snapshot"
        python3 "$helper" identity "$snapshot" "$id" "$digest" >/dev/null
        echo "Verified immutable dataset: $host:$destination; source and incoming copy retained"
        ;;
    preflight)
        (($# == 1)) || usage
        id=$1; safe_id "$id"
        guard
        dataset=$(remote resolve "$remote_root" "$id")
        [[ $dataset =~ ^/home/ubuntu/\.local/share/isosyll/personal-training/[a-zA-Z0-9_./-]+$ && $dataset != *..* ]] || fail 'unexpected dataset path'
        ssh -o BatchMode=yes "$host" "$remote_bin personal snapshot-verify $dataset"
        # CUDA validation also respects the shared lease and existing GPU jobs.
        ssh -o BatchMode=yes "$host" bash -s -- "$remote_repo" "$remote_bin" "$remote_root" "$dataset" "$id" <<'REMOTE'
set -euo pipefail
exec 9>/mnt/xbabe3-external/jsr/BENCH_LEASE.trainer
flock -n 9 || { echo 'trainer lease unavailable; preflight pending' >&2; exit 1; }
used=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits)
[[ $used =~ ^[0-9]+$ ]] && ((used < 512)) || { echo 'GPU busy; preflight pending' >&2; exit 1; }
cd "$1/python/ultra"
"$1/.venv/bin/python" -m personal.pipeline --snapshot "$4" --native-base-dir "$3/baseline" \
    --out-dir "$3/preflight-$5" --device cuda:0 --mode lora --rate-profile normal \
    --no-replay --base-weights ema --export-weights ema --export-wise-alpha 1.0 \
    --isosyll-bin "$2" --preflight-only
REMOTE
        guard
        ;;
    pull)
        (($# == 2 || $# == 3)) || usage
        id=$1; out=$2; safe_id "$id"
        rate=${3:-normal}
        case "$rate" in normal|fast|turbo|all) ;; *) fail 'unknown rate profile' ;; esac
        out=$(python3 "$helper" path "$out" "$repo")
        [[ ! -e $out && ! -L $out ]] || fail 'local destination must be new'
        generation="$remote_root/generations/$id/gen_$rate"
        guard
        ssh -o BatchMode=yes "$host" "test -d $generation && test ! -L $generation && $remote_bin model verify --model $generation"
        digest=$(remote file-hash "$generation/MANIFEST")
        [[ $digest =~ ^[0-9a-f]{64}$ ]] || fail 'invalid remote model manifest identity'
        python3 "$helper" fresh-model-dir "$out" "$repo" >/dev/null
        rsync -a -e 'ssh -o BatchMode=yes' --chmod=Du=rwx,Dgo=,Fu=rw,Fgo= -- "$host:$generation/" "$out/"
        python3 "$helper" returned-model "$out" "$digest" "$local_bin"
        echo "Verified generation at $out; select explicitly with isosyll tui --model DIR"
        ;;
    *) usage ;;
esac
