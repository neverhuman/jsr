# R12: v6.0.0 vs v5.2.0 x86 energy campaign. Result: VOID under the registered anchor rule

Xbabe0, Zen 2, per-core energy MSR. R8 protocol, with amendment 1 (run inside the owner-reserved CCX of core 54,
`ops/hosts/xbabe0/bench-cpuset.sh`) and amendment 2 (each arm waits for DRAM pointer-chase latency ≤ 160 ns).
The run had 8 rotated, alternately reversed blocks on the 730-utterance panel. All 48 arm runs were core-clean on
their first attempt. `receipts/` holds every `jsr.energy-bench/v1` record; `campaign.sh` and `campaign.log` are the
driver and its log.

## Verdict

**VOID.** The registered rule requires the block-1 anchors to reproduce R6 within ±5%
(`python/ultra/tools/paper_data/v60_rows.py`, `ANCHOR_TOL`). The Zipformer anchor read **+7.3%** in block 1.
`v60_rows` therefore refuses the campaign. These receipts are not used as paper evidence, and they are kept out of
`docs/paper/data/raw/release_v60/timing_interleaved/`. Only the owner can override a registered gate.

## The numbers (published as measured; they carry no protocol weight)

| block | v6.0.0/v5.2 final J | v6.0.0/v5.2 live J | anchor live vs R6 | anchor Zipformer vs R6 |
|---:|---:|---:|---:|---:|
| 1 | 0.580 | 0.894 | +1.9% | +7.3% |
| 2 | 0.560 | 0.792 | -17.6% | +9.0% |
| 3 | 0.554 | 1.035 | -11.2% | +7.7% |
| 4 | 0.561 | 0.990 | -2.5% | +8.6% |
| 5 | 0.512 | 1.016 | +3.0% | +7.0% |
| 6 | 0.493 | 1.124 | -7.4% | -0.4% |
| 7 | 0.501 | 1.111 | +1.7% | -0.3% |
| 8 | 0.545 | 1.034 | +3.4% | -3.4% |
| **median** | **0.550** | **1.025** | | |
- **Final:** v6.0.0 measured **0.55×** v5.2's energy. All 8 blocks fall between 0.49 and 0.58, the same direction as the
  Mac M3 Ultra campaign.
- **Live:** **1.025×**, with blocks from 0.79 to 1.12. This is parity, not a saving. Nothing may claim a live energy
  improvement for v6.0.0 on x86.

## Why it voided: DRAM, not CPU

The reservation isolates cores and L3, but not memory. Xbabe0 has 4 of 8 channels populated, and other projects'
jobs share them. The Zipformer anchor, the most memory-bound arm, ran +7 to +9% in blocks 1–5 and −3 to 0% in
blocks 6–8 as the host load changed. The live anchor swung from −17.6% to +3.4%. A 160 ns gate on two probes
before each arm is not enough to hold the host steady through a 10-minute arm.

R13, the v6.1.0 engine gate, runs the same protocol. Its PREREG (`xbabe0:~/jsr-data/opponents/energy/runs/r13/PREREG.md`)
judges main against v6.0.0 from within-block paired ratios, and reports anchor validity alongside them.
