#!/usr/bin/env bash
# Run directly from Terminal: a capture proxy removes the required TTY.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd -P)
helper=$repo/python/ultra/personal/workflow.py
binary=${ISOSYLL_BIN:-$repo/target/aarch64-apple-darwin/release/isosyll}
[[ $binary == /* && -x $binary ]] || { echo 'Build first: rtk just mac-tui-build (or set absolute ISOSYLL_BIN)' >&2; exit 1; }
for argument in "$@"; do
    [[ $argument != -- ]] || break
    if [[ $argument == --help || $argument == -h ]]; then
        exec "$binary" tui "$@"
    fi
done
personal_root=${ISOSYLL_PERSONAL_DIR:-$HOME/Library/Application Support/isosyll/personal}
model=${ISOSYLL_MODEL:-$HOME/.local/share/isosyll/model}
model_explicit=
forward=()
while (($#)); do
    case "$1" in
        --personal-dir)
            (($# >= 2)) || { echo '--personal-dir requires an absolute directory' >&2; exit 2; }
            personal_root=$2; shift 2 ;;
        --personal-dir=*) personal_root=${1#*=}; shift ;;
        --model)
            (($# >= 2)) || { echo '--model requires an absolute directory' >&2; exit 2; }
            model=$2; model_explicit=1; shift 2 ;;
        --model=*) model=${1#*=}; model_explicit=1; shift ;;
        --) forward+=("$@"); break ;;
        *) forward+=("$1"); shift ;;
    esac
done
personal_root=$(python3 "$helper" path "$personal_root" "$repo")
if [[ -z $model_explicit && -z ${ISOSYLL_MODEL:-} && ! -f $model/MANIFEST ]]; then
    # Existing verified fallback stays usable; print its exact location below.
    model="$repo/target/host-tune/mac-20261129/download/isosyll-model"
fi
[[ $model == /* ]] || { echo 'Model path must be absolute' >&2; exit 1; }
[[ -t 0 && -t 1 ]] || { echo 'Run this launcher directly in Terminal, without piping its output.' >&2; exit 1; }
"$binary" model verify --model "$model" >/dev/null
printf 'Executable: %s\nBaseline: %s\nPersonal data: %s\n' "$binary" "$model" "$personal_root" >&2
model_flag=--baseline-model
[[ -z $model_explicit ]] || model_flag=--model
exec "$binary" tui "$model_flag" "$model" --personal-dir "$personal_root" ${forward[@]+"${forward[@]}"}
