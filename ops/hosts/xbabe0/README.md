# xbabe0 benchmark reservation

xbabe0 (Threadripper PRO 3995WX, Zen 2) is the energy-benchmark host for the R-protocol. It is shared
with other projects' CPU jobs and CI VMs. Since 2026-12-10, by owner decision, one CCX is reserved for
benchmarks: **CPUs 52-55 and their SMT siblings 116-119**, which share one L3.

| Piece | What it does |
|---|---|
| `system.slice`, `user.slice` `AllowedCPUs=0-51,56-115,120-127` | No other service, user session or CI VM can run on the reserved CPUs (persistent drop-ins in `/etc/systemd/system.control/`). |
| `jsr-bench.slice` `AllowedCPUs=52-55,116-119` | The only cgroup that may use them. |
| `jsr-bench-irq.service` | Steers movable IRQs (NIC queues) off the reserved CPUs at boot. |

Use [`bench-cpuset.sh`](bench-cpuset.sh) (installed at `~/jsr-data/ops/bench-cpuset.sh`):

- `bench-cpuset.sh status` shows the cpusets and any foreign task allowed on a reserved CPU (must be 0).
- `bench-cpuset.sh run NAME CMD...` starts a benchmark in the slice as transient unit `jsr-bench-NAME`. Plain
  ssh sessions sit in `user.slice` and cannot reach the reserved CPUs, so benchmarks must start this way.
- `bench-cpuset.sh remove` undoes the reservation.

Protocol assignment from R12 amendment 1: measured core **54** (sibling 118 idle), observer **52** (sibling
116 idle). Verified at install: all 8 reserved CPUs 100% idle at host load 80, no device IRQ on them in 10 s,
and a probe in the slice could pin to 54 but not to 30.

## The reservation does not isolate memory

Measured 2026-12-10 at host load ~85 (other projects' CPU jobs):

| Probe on reserved CPU 53 | xbabe0, load ~85 | H0 (same 3995WX), load ~21 |
|---|---:|---:|
| 8 MB chase (inside one CCX L3) | 12.7 ns | - |
| 1 GiB chase (DRAM), `bench-cpuset.sh memlat` | **265-322 ns** | 155-173 ns |

xbabe0 has 4 of 8 memory channels populated (4 x 32 GB, a 3200 MT/s kit running at 2133 MT/s), so
foreign jobs raise DRAM latency for every core. The R6 live anchor, run inside the reservation at
4.05 GHz with every other reserved CPU idle, took 2.45x the CPU (IPC 0.16) and read +28.7% J vs R6. The
R-protocol anchor gate caught it. Bus locks were ruled out (`ls_locks.bus_lock` = 0 host-wide), as were
the unit environment and speculation mitigations; four A/B decodes gave byte-identical text with wall times
that tracked host memory load, not the cgroup.

So energy campaigns gate every arm on `memlat` (R12 amendment 2: two consecutive probes <= 160 ns) and
still require the anchors to reproduce. Permanent fixes need the owner: populate all 8 channels / run the
kit at its rated speed, or throttle other jobs' memory bandwidth (resctrl MBA, supported here) during arms.

Still shared: kernel threads, per-CPU timer ticks, managed NVMe queue IRQs (they fire only for I/O issued
from that CPU), package power and memory bandwidth. Core-energy (per-core MSR) results are therefore
isolated, but package-domain numbers still see the rest of the host. `isolcpus`/`nohz_full` would need a
reboot and were not applied.
