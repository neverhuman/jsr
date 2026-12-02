#!/usr/bin/env bash
# Explicit native teacher operations; never opens the microphone or activates a model.
set -euo pipefail
umask 077

usage() {
    cat <<'USAGE'
usage: teacher-mac.sh build
       teacher-mac.sh list [--models-dir ABS] [--binary ABS]
       teacher-mac.sh verify [--models-dir ABS] [--binary ABS] [--model ALIAS]
       teacher-mac.sh watch PROFILE_ID [--personal-dir ABS] [--models-dir ABS]
             [--binary ABS] [--model ALIAS] [--precision int8|f32]
             [--threads 1..128] [--poll-ms 200..60000]

No arguments or --help prints this text without building, loading, or watching.
build uses Rust 1.95.0 and the checkout's existing target directory on Apple silicon.
list reports registry/cache presence; verify hashes the retained pinned model assets.
watch explicitly starts CPU teacher checks of active Train recordings only. Ctrl-C stops it.
PROFILE_ID resolves to PERSONAL_ROOT/profiles/PROFILE_ID, never an exported snapshot.
The personal root defaults to ~/Library/Application Support/isosyll/personal.
The preferred model root is ~/.local/share/isosyll/teacher-models.
Existing caches in macOS Application Support are discovered automatically.
ISOSYLL_PERSONAL_DIR, JSR_TEACHER_MODELS_DIR, and ULTRA_TEACHER_BIN override defaults.
No download, benchmark, playback, training, capture, cleanup, or activation is implicit.
USAGE
}
fail() { printf 'teacher-mac: %s\n' "$*" >&2; exit 1; }
for argument in "$@"; do
    case "$argument" in -h|--help|help) usage; exit 0 ;; esac
done
if (($# == 0)); then usage; exit 0; fi

repo=$(cd "$(dirname "$0")/../.." && pwd -P)
action=$1; shift
profile_id=
case "$action" in
    build|list|verify) ;;
    watch)
        (($# >= 1)) || fail 'watch requires a native profile ID'
        profile_id=$1; shift
        [[ $profile_id =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$ ]] || fail 'invalid profile ID'
        ;;
    *) usage >&2; fail "unknown action: $action" ;;
esac
[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] || fail 'this helper requires an Apple silicon Mac'
[[ ${HOME:-} == /* ]] || fail 'an absolute HOME is required'
binary=${ULTRA_TEACHER_BIN:-$repo/target/aarch64-apple-darwin/release/ultra-teacher}
models=${JSR_TEACHER_MODELS_DIR:-}
personal=${ISOSYLL_PERSONAL_DIR:-$HOME/Library/Application Support/isosyll/personal}
model=thewhisper-large-v3-turbo
precision=int8
threads=4
poll=1500
if [[ $action == build && $# != 0 ]]; then fail 'build accepts no options'; fi
while (($#)); do
    (($# >= 2)) || fail "missing value for $1"
    case "$1" in
        --binary) binary=$2 ;;
        --models-dir) models=$2 ;;
        --personal-dir) [[ $action == watch ]] || fail '--personal-dir is for watch'; personal=$2 ;;
        --model) model=$2 ;;
        --precision) precision=$2 ;;
        --threads) threads=$2 ;;
        --poll-ms) poll=$2 ;;
        *) fail "unknown option: $1" ;;
    esac
    shift 2
done

absolute_path() {
    local candidate=$1 current
    [[ $candidate == /* && $candidate != / ]] || fail 'paths must be absolute directories/files below root'
    case "$candidate/" in *'/../'*|*'/./'*|*'//'*) fail 'use a normalized absolute path' ;; esac
    current=$candidate
    while [[ $current != / ]]; do
        [[ ! -L $current ]] || fail "symlink path is not accepted: $current"
        current=$(dirname "$current")
    done
}
outside_checkout() {
    absolute_path "$1"
    [[ $1 != "$repo" && $1 != "$repo/"* ]] || fail 'teacher weights and personal data must stay outside the checkout'
}
storage_budget() {
    local free_kib target_kib=0
    free_kib=$(df -Pk "$repo" | awk 'NR==2 {print $4}')
    [[ $free_kib =~ ^[0-9]+$ ]] || fail 'cannot determine free storage'
    if [[ -d $repo/target ]]; then target_kib=$(du -sk "$repo/target" | awk '{print $1}'); fi
    [[ $target_kib =~ ^[0-9]+$ ]] || fail 'cannot determine target storage'
    ((free_kib >= 24 * 1024 * 1024)) || fail 'build requires at least 24 GiB free; no files removed'
    ((target_kib <= 8 * 1024 * 1024)) || fail 'existing target exceeds 8 GiB; no files removed'
}

if [[ $action == build ]]; then
    storage_budget
    printf 'Building native CPU teacher in %s/target with Rust 1.95.0\n' "$repo" >&2
    cd "$repo"
    env -u CARGO_ENCODED_RUSTFLAGS CARGO_TARGET_DIR="$repo/target" CARGO_INCREMENTAL=0 \
        CARGO_PROFILE_RELEASE_OPT_LEVEL=3 CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 \
        CARGO_PROFILE_RELEASE_LTO=thin RUSTFLAGS='-C target-cpu=native' \
        just pinned-cargo 1.95.0 build --locked --release --target aarch64-apple-darwin \
        -p ultra-teachers --bin ultra-teacher
    storage_budget
    printf 'Built: %s\n' "$repo/target/aarch64-apple-darwin/release/ultra-teacher"
    shasum -a 256 "$repo/target/aarch64-apple-darwin/release/ultra-teacher"
    exit 0
fi

absolute_path "$binary"
[[ -f $binary && -x $binary ]] || fail 'native binary missing; run teacher-mac.sh build in the coordinated build slot'
models_args=()
if [[ -n $models ]]; then
    outside_checkout "$models"
    models_args=(--models-dir "$models")
fi
[[ $model =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || fail 'use a registry model alias'
case "$precision" in int8|f32) ;; *) fail 'precision must be int8 or f32' ;; esac
[[ $threads =~ ^[1-9][0-9]{0,2}$ ]] || fail 'threads must be 1..128'
((threads <= 128)) || fail 'threads must be 1..128'
[[ $poll =~ ^[1-9][0-9]{0,4}$ ]] || fail 'poll-ms must be 200..60000'
((poll >= 200 && poll <= 60000)) || fail 'poll-ms must be 200..60000'
printf 'Executable: %s\nTeacher models: %s\n' "$binary" "${models:-automatic discovery (preferred ~/.local/share/isosyll/teacher-models)}" >&2
case "$action" in
    list) exec "$binary" list ${models_args[@]+"${models_args[@]}"} ;;
    verify) exec "$binary" verify-model "$model" ${models_args[@]+"${models_args[@]}"} ;;
    watch)
        outside_checkout "$personal"
        profile=$personal/profiles/$profile_id
        absolute_path "$profile"
        [[ -f $profile/ledger.jsonl && -d $profile/audio/pcm16k ]] || fail 'native profile ledger/audio directory missing; portable datasets are not queue inputs'
        for marker in MANIFEST.json meta.jsonl UNCERTAIN.json; do
            [[ ! -e $profile/$marker && ! -L $profile/$marker ]] || fail 'portable or uncertain profiles are not queue inputs'
        done
        printf 'Native profile: %s\nExplicit Train-only CPU watch; Ctrl-C stops it.\n' "$profile" >&2
        exec "$binary" queue --profile "$profile" --model "$model" ${models_args[@]+"${models_args[@]}"} \
            --precision "$precision" --threads "$threads" --poll-ms "$poll" --watch
        ;;
esac
