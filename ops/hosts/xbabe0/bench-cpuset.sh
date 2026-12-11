#!/usr/bin/env bash
# xbabe0 benchmark reservation: one whole Zen 2 CCX (4 cores + SMT siblings, one L3) kept free of
# every other process, so R-protocol core-energy blocks stop failing on foreign load.
#
# Owner-authorized 2026-12-10 ("reserve one physical core pair on xbabe0 for benchmarking (a cpuset
# that other jobs can't use)"). A single core pair is not enough on Zen 2: the 4 cores of a CCX share
# one L3, and a foreign job on core 53 or 55 evicts the benchmark's cache. So the reservation is the
# CCX of core 54: CPUs 52-55 and their siblings 116-119 (8 of 128 logical CPUs).
#
#   bench-cpuset.sh apply    persistent: system.slice and user.slice lose the reserved CPUs
#                            (systemctl set-property, /etc/systemd/system.control), jsr-bench.slice
#                            gets only them, jsr-bench-irq.service steers movable IRQs off them at boot.
#   bench-cpuset.sh status   effective cpusets, foreign tasks allowed on reserved CPUs, IRQs there.
#   bench-cpuset.sh run NAME CMD...
#                            run CMD as the calling user inside jsr-bench.slice (transient unit
#                            jsr-bench-NAME, cwd and HOME kept). Benchmarks must start this way:
#                            ordinary ssh sessions are in user.slice and cannot reach the reserved CPUs.
#   bench-cpuset.sh memlat [CPU]
#                            DRAM latency (ns/load, 1 GiB pointer chase) on a reserved CPU (default 53,
#                            idle sibling of the measured core's CCX). The cpuset cannot isolate memory:
#                            at host load ~85 xbabe0 (4 DIMMs at 2133 MT/s) reads 270-320 ns and a
#                            latency-bound decoder runs 2.45x slower at full clock. Gate arms on it.
#   bench-cpuset.sh remove   undo everything apply did.
#
# Protocol use (R12 onward): measured core 54 (sibling 118 idle), observer 52 (sibling 116 idle).
# Not done (needs a reboot): isolcpus/nohz_full. Kernel threads and managed (per-queue NVMe) IRQs
# can still run on reserved CPUs; status reports them.
set -euo pipefail

RESERVED=${BENCH_RESERVED:-52-55,116-119}
REST=${BENCH_REST:-0-51,56-115,120-127}
SLICES=(system.slice user.slice)
SLICE=jsr-bench.slice
IRQ_UNIT=jsr-bench-irq.service
ETC=/etc/systemd/system
HELPER=/usr/local/sbin/jsr-bench-irq

die() { echo "bench-cpuset: $*" >&2; exit 1; }

# Expand a cpulist ("0-3,8") into one number per line.
expand() {
    local part
    IFS=, read -ra parts <<< "$1"
    for part in "${parts[@]}"; do
        if [[ $part == *-* ]]; then seq "${part%-*}" "${part#*-}"; else echo "$part"; fi
    done
}

check_lists() {
    local n all
    n=$(nproc --all)
    all=$( { expand "$RESERVED"; expand "$REST"; } | sort -n | uniq -d | wc -l)
    [[ $all == 0 ]] || die "RESERVED and REST overlap"
    all=$( { expand "$RESERVED"; expand "$REST"; } | sort -nu | wc -l)
    [[ $all == "$n" ]] || die "RESERVED + REST cover $all CPUs, host has $n"
}

irq_helper() {
    cat <<EOF
#!/usr/bin/env bash
# Installed by jsr ops/hosts/xbabe0/bench-cpuset.sh: keep movable IRQs off the benchmark CPUs.
# Managed IRQs (per-CPU NVMe queues) refuse the write; they are skipped.
rest='$REST'
mask=\$(python3 -c 'import sys
cpus=set()
for p in sys.argv[1].split(","):
    a,_,b=p.partition("-"); cpus.update(range(int(a),int(b or a)+1))
m=sum(1<<c for c in cpus); n=(max(cpus)//32)+1
print(",".join("%08x"%((m>>(32*i))&0xffffffff) for i in reversed(range(n))))' "\$rest")
echo "\$mask" > /proc/irq/default_smp_affinity
moved=0 skipped=0
for d in /proc/irq/[0-9]*; do
    if echo "\$rest" > "\$d/smp_affinity_list" 2>/dev/null; then moved=\$((moved+1)); else skipped=\$((skipped+1)); fi
done
echo "jsr-bench-irq: default_smp_affinity=\$mask moved=\$moved skipped(managed)=\$skipped"
EOF
}

apply() {
    check_lists
    sudo -n true || die "needs passwordless sudo"
    sudo tee "$ETC/$SLICE" > /dev/null <<EOF
# jsr benchmark reservation (ops/hosts/xbabe0/bench-cpuset.sh). Only this slice may use $RESERVED.
[Unit]
Description=jsr benchmark CPUs ($RESERVED, one CCX)

[Slice]
AllowedCPUs=$RESERVED
EOF
    irq_helper | sudo tee "$HELPER" > /dev/null
    sudo chmod 755 "$HELPER"
    sudo tee "$ETC/$IRQ_UNIT" > /dev/null <<EOF
[Unit]
Description=Steer movable IRQs off the jsr benchmark CPUs ($RESERVED)
After=network-online.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=$HELPER

[Install]
WantedBy=multi-user.target
EOF
    sudo systemctl daemon-reload
    for s in "${SLICES[@]}"; do sudo systemctl set-property "$s" AllowedCPUs="$REST"; done
    sudo systemctl enable --now "$IRQ_UNIT" > /dev/null 2>&1
    sudo systemctl restart "$IRQ_UNIT"
    sudo systemctl start "$SLICE"
    status
}

remove() {
    sudo -n true || die "needs passwordless sudo"
    for s in "${SLICES[@]}"; do
        sudo rm -f "/etc/systemd/system.control/$s.d/50-AllowedCPUs.conf"
        sudo systemctl set-property --runtime "$s" AllowedCPUs=
    done
    sudo systemctl disable --now "$IRQ_UNIT" > /dev/null 2>&1 || true
    sudo rm -f "$ETC/$IRQ_UNIT" "$HELPER" "$ETC/$SLICE"
    sudo systemctl daemon-reload
    echo ffffffff,ffffffff,ffffffff,ffffffff | sudo tee /proc/irq/default_smp_affinity > /dev/null
    echo "removed; movable IRQs keep their current affinity until reboot"
}

status() {
    local s pid list c bad=0
    for s in "${SLICES[@]}" "$SLICE"; do
        printf '%-16s AllowedCPUs=%-24s effective=%s\n' "$s" \
            "$(systemctl show -p AllowedCPUs --value "$s")" \
            "$(cat "/sys/fs/cgroup$(systemctl show -p ControlGroup --value "$s")/cpuset.cpus.effective" 2>/dev/null || echo "- (no member yet)")"
    done
    mapfile -t res < <(expand "$RESERVED")
    # User-space tasks outside the bench slice whose allowed CPUs include a reserved CPU.
    for pid in $(ps -e -o pid= -o ppid= | awk '$2 != 2 && $1 != 2 {print $1}'); do
        [[ -r /proc/$pid/status ]] || continue
        grep -q "/$SLICE/" "/proc/$pid/cgroup" 2>/dev/null && continue
        [[ $(cat "/proc/$pid/cgroup" 2>/dev/null) == "0::/init.scope" ]] && continue
        list=$(awk '/^Cpus_allowed_list/{print $2}' "/proc/$pid/status" 2>/dev/null) || continue
        [[ -n $list ]] || continue
        for c in "${res[@]}"; do
            if expand "$list" | grep -qx "$c"; then
                bad=$((bad + 1))
                [[ $bad -le 5 ]] && echo "  foreign task allowed on reserved CPU $c: pid $pid $(cat /proc/"$pid"/comm 2>/dev/null) ($(cat /proc/"$pid"/cgroup 2>/dev/null))"
                break
            fi
        done
    done
    echo "foreign user-space tasks allowed on $RESERVED: $bad"
    echo "IRQ unit: $(systemctl is-active "$IRQ_UNIT" 2>/dev/null || true); default_smp_affinity=$(cat /proc/irq/default_smp_affinity)"
}

run() {
    local name=${1:?run NAME CMD...}
    shift
    [[ $# -gt 0 ]] || die "run NAME CMD..."
    sudo -n systemd-run --slice="$SLICE" --unit="jsr-bench-$name" --collect \
        --uid="$(id -u)" --gid="$(id -g)" --working-directory="$PWD" \
        --setenv=HOME="$HOME" --setenv=PATH="$PATH" --setenv=USER="$USER" -- "$@"
    echo "started jsr-bench-$name in $SLICE; follow with: journalctl -u jsr-bench-$name -f"
}

memlat() {
    local cpu=${1:-53} src bin
    src=$(dirname "$(readlink -f "$0")")/memlat.c
    bin=${XDG_CACHE_HOME:-$HOME/.cache}/jsr-memlat
    [[ -x $bin && $bin -nt $src ]] || gcc -O2 -o "$bin" "$src" || die "cannot build $src"
    if grep -q "/$SLICE/" /proc/self/cgroup; then
        taskset -c "$cpu" "$bin" 1024 | awk '{print $3}'
    else
        sudo -n systemd-run --quiet --scope --slice="$SLICE" --uid="$(id -u)" --gid="$(id -g)" \
            taskset -c "$cpu" "$bin" 1024 | awk '{print $3}'
    fi
}

case ${1:-} in
    apply) apply ;;
    remove) remove ;;
    status) status ;;
    run) shift; run "$@" ;;
    memlat) shift; memlat "$@" ;;
    *) sed -n '2,29p' "$0"; exit 2 ;;
esac
