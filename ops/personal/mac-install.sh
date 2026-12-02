#!/usr/bin/env bash
# Install an already validated native build. Never opens an audio device.
set -euo pipefail
umask 077
fail() { echo "mac-install: $*" >&2; exit 1; }
[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] || fail 'requires Apple Silicon macOS'
repo=$(cd "$(dirname "$0")/../.." && pwd -P)
binary="$repo/target/aarch64-apple-darwin/release/isosyll"
model=''
receipt=''
rollback=''
while (($#)); do
    case "$1" in
        --binary|--model|--receipts|--rollback-binary)
            (($# >= 2)) || fail "$1 needs a value"
            case "$1" in
                --binary) binary=$2 ;;
                --model) model=$2 ;;
                --receipts) receipt=$2 ;;
                --rollback-binary) rollback=$2 ;;
            esac
            shift 2 ;;
        *) fail "unknown argument: $1" ;;
    esac
done
[[ -n $model && -n $receipt ]] || fail '--model VERIFIED_BASELINE --receipts FRESH_DIR required'
command -v jq >/dev/null || fail 'jq is required to verify embedded build identity'
[[ ! -e $receipt && ! -L $receipt ]] || fail 'receipt destination already exists'
[[ -x $binary && ! -L $binary ]] || fail 'binary must be a regular executable'
[[ -d $model && ! -L $model ]] || fail 'model must be a regular directory'
[[ -z $(git -C "$repo" status --porcelain --untracked-files=normal) ]] || fail 'commit and validate the source before installation'
free_kib=$(df -Pk "$repo" | awk 'END {print $4}')
((free_kib >= 24 * 1024 * 1024)) || fail 'requires 24 GiB free on the Mac'
target_kib=$(du -sk "$repo/target" | awk '{print $1}')
((target_kib <= 8 * 1024 * 1024)) || fail 'target tree exceeds 8 GiB; preserve artifacts and stop'
mkdir -m 700 "$receipt"
"$binary" build-info >"$receipt/build-info.json"
commit=$(git -C "$repo" rev-parse HEAD)
# Field names follow isosyll's embedded build-info contract.
jq -e --arg commit "$commit" '
  .build.git_commit == $commit and .build.git_dirty == "false" and
  (.build.compiler | startswith("rustc 1.95.0 ")) and .build.llvm == "22.1.2" and
  .build.target == "aarch64-apple-darwin" and
  (.build.flags | contains("target-cpu=native")) and .build.lto == "thin" and
  .build.pgo == "none" and .build.profile == "release"
' "$receipt/build-info.json" >/dev/null || fail 'embedded source/compiler/flags mismatch; inspect build-info receipt'
"$binary" model verify --model "$model" >"$receipt/model-verify.txt"
# Reject links and preserve a complete baseline, including final/, lm/, tokenizer.
[[ -z $(find "$model" -type l -print -quit) ]] || fail 'model contains a symbolic link'
for asset in arch.json bpe.model tokens.txt final/arch.json lm/live.ulm lm/final.ulm lm/t2.utfr MANIFEST; do
    [[ -f $model/$asset ]] || fail "missing baseline asset $asset"
done
binroot="$HOME/.local/bin"
dataroot="$HOME/.local/share/isosyll"
mkdir -p "$binroot" "$dataroot/versions" "$dataroot/models"
chmod 700 "$dataroot" "$dataroot/versions" "$dataroot/models"
hash=$(shasum -a 256 "$binary" | awk '{print $1}')
modelhash=$(shasum -a 256 "$model/MANIFEST" | awk '{print $1}')
installed="$dataroot/versions/isosyll-${commit:0:12}-${hash:0:12}"
[[ ! -e $installed ]] || fail "version already installed: $installed"
if [[ -n $rollback ]]; then
    [[ -x $rollback && ! -L $rollback ]] || fail 'rollback binary must be a regular executable'
    oldhash=$(shasum -a 256 "$rollback" | awk '{print $1}')
    old="$dataroot/versions/isosyll-rollback-${oldhash:0:12}"
    if [[ ! -e $old ]]; then install -m 700 "$rollback" "$old"; fi
    printf '%s\n' "$old" >"$receipt/rollback-target.txt"
elif [[ -e $binroot/isosyll || -L $binroot/isosyll ]]; then
    oldhash=$(shasum -a 256 "$binroot/isosyll" | awk '{print $1}')
    old="$dataroot/versions/isosyll-rollback-${oldhash:0:12}"
    if [[ ! -e $old ]]; then install -m 700 "$binroot/isosyll" "$old"; fi
    printf '%s\n' "$old" >"$receipt/rollback-target.txt"
fi
baseline="$dataroot/models/baseline-${modelhash:0:12}"
if [[ ! -e $baseline ]]; then
    staging=$(mktemp -d "$dataroot/models/.baseline.XXXXXX")
    # Only an owned staging directory is removed on failure.
    trap '[[ -z ${staging:-} ]] || rm -rf "$staging"' EXIT
    cp -Rp "$model/." "$staging/"
    chmod -R go-rwx "$staging"
    "$binary" model verify --model "$staging" >"$receipt/installed-model-verify.txt"
    mv "$staging" "$baseline"
    staging=''
fi
"$binary" model verify --model "$baseline" >/dev/null
install -m 700 "$binary" "$installed"
[[ $(shasum -a 256 "$installed" | awk '{print $1}') == "$hash" ]] || fail 'installed executable hash differs'
if [[ -e $dataroot/model && ! -L $dataroot/model ]]; then fail 'existing model directory preserved; move it explicitly before installation'; fi
model_link="$dataroot/.model.$$"
bin_link="$binroot/.isosyll.$$"
[[ ! -e $model_link && ! -L $model_link && ! -e $bin_link && ! -L $bin_link ]] || fail 'temporary link collision'
ln -s "$baseline" "$model_link"
mv -fh "$model_link" "$dataroot/model"
ln -s "$installed" "$bin_link"
mv -fh "$bin_link" "$binroot/isosyll"
"$binroot/isosyll" build-info >"$receipt/installed-build-info.json"
"$binroot/isosyll" --version >"$receipt/version.txt"
printf '%s  %s\n' "$hash" "$installed" >"$receipt/SHA256SUMS"
printf '%s\n' "$baseline" >"$receipt/baseline-target.txt"
printf 'Installed %s\nBaseline %s\nReceipts %s\n' "$installed" "$baseline" "$receipt"
