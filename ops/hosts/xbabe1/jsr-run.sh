#!/usr/bin/env bash
# xbabe1 shared-host budget for jsr work (owner, 2026-12-11: "xbabe1 is back online, careful to not overload it").
# xbabe1 went unreachable for ~2 h after unbounded parakeet workers plus another project's jobs exhausted its
# 62 GB (load 416). Every jsr job on xbabe1 runs in the user slice jsr-xb1.slice, which caps ALL jsr work
# together: MemoryHigh 20G / MemoryMax 24G / no swap (an overrun is OOM-killed inside the slice, never the
# host) and CPUQuota 4800% (48 of 128 CPUs).
#
#   jsr-run.sh install          write ~/.config/systemd/user/jsr-xb1.slice (idempotent)
#   jsr-run.sh NAME CMD...      run CMD in the slice as transient unit jsr-xb1-NAME (cwd kept)
#   jsr-run.sh status           slice usage and members
set -euo pipefail
SLICE=jsr-xb1.slice
unit_file=$HOME/.config/systemd/user/$SLICE
install_slice() {
    mkdir -p "$(dirname "$unit_file")"
    cat > "$unit_file" <<UNIT
[Unit]
Description=jsr work budget on xbabe1 (ops/hosts/xbabe1/jsr-run.sh)

[Slice]
MemoryHigh=20G
MemoryMax=24G
MemorySwapMax=0
CPUQuota=4800%
TasksMax=4096
UNIT
    systemctl --user daemon-reload
    systemctl --user start "$SLICE"
}
case ${1:-} in
    install) install_slice; systemctl --user show "$SLICE" -p MemoryMax -p MemoryHigh -p CPUQuotaPerSecUSec -p MemorySwapMax ;;
    status) systemctl --user status "$SLICE" --no-pager | sed -n '1,12p' ;;
    ''|-h|--help) sed -n '2,12p' "$0"; exit 2 ;;
    *) name=$1; shift; [[ -f $unit_file ]] || install_slice
       systemd-run --user --slice="$SLICE" --unit="jsr-xb1-$name" --collect --working-directory="$PWD" \
           -E HOME="$HOME" -E PATH="$PATH" -- "$@"
       echo "started jsr-xb1-$name in $SLICE (all jsr work shares 24G / 48 CPUs); journalctl --user -u jsr-xb1-$name -f" ;;
esac
