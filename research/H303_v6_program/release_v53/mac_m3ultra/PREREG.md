# R11-mac: v6 engine cost on Apple silicon, 8 counterbalanced blocks (pre-registration)

Written 2026-12-10 10:20 AM MST, before any run. Host: xbabe4 (Apple M3 Ultra, macOS, AC power, headless, shared; other jobs at
load ~4 of 28 cores). Driver: mac_cost.py (sha256 in the receipt).

## Question
Per-process CPU time and energy per audio-second, and peak RSS (phys footprint), of the isosyll v6 engine against
published isosyll v5.2.0 (aarch64-macos), on the full 730-utterance DEV panel, final and live mode.

## Method
- One `isosyll transcribe --json --mode M --model DIR <730 wavs>` process per arm, default thread count (1).
- Energy = delta of the kernel's per-process estimate `ri_energy_nj` (proc_pid_rusage RUSAGE_INFO_V6), sampled
  every 50 ms until exit; CPU = ri_user_time + ri_system_time (mach units, ratio only); RSS =
  ri_lifetime_max_phys_footprint. This is an OS model of the process's own energy, not wall power.
- Arms: v52-final, v60eng-final, v60s20ffn-final (soup1_ffnw4), v60s20i8-final (nvme_s600 all-INT8),
  v52-live, v60eng-live, v60w4-live (S-16 W4 RTN, cost proxy). v52 = published v5.2.0 binary + shipped model;
  v60 = 71222dc2 aarch64 build (ab577c7c...). Shipped model MANIFEST verified against the signed v4.2.0 tarball.
- 8 blocks; odd blocks run the arm list forward and even blocks reversed, each block rotated by one more arm (AB/BA
  counterbalance); 10 s pause between arms.
- Reported: per arm the median over blocks; paired ratio v60*/v52 per mode = median of the 8 within-block ratios,
  with the one-sided 95% upper bound from a 10,000-replicate bootstrap over blocks (seed 20261122).
- Transcripts of every arm are kept; v60eng texts must equal v52 texts 730/730 in final mode (W0.1 exactness),
  and every block must reproduce block 1's text per arm (determinism). A mismatch voids that arm.

## What this does not claim
Not the registered G6/G7 measurement (that is the x86 Zen 2 pinned-core R-protocol on xbabe0). Shared host:
other processes' load can shift both arms of a block, so ratios are within-block.
