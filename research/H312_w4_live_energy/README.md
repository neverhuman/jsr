# H312: can INT4 (W4) cut live energy on x86? CPU screen (2026-12-12)

**Status:** `SCREENED — W4 is not worth a QAT run for live energy at current kernels.` The planned xbabe0 energy campaign and the GPU QAT phase were **not run**: the screen alone shows they cannot clear the 0.85× bar.

## Why
The owner asked whether going below INT8 could cut energy with no WER loss.

The project's history (H51 Addendum A, H303/W1; ternary in H8/H9; 2-bit/1-bit PQ in H51-PQ; act7/U7 in H15) left one untested path: **W4 QAT on the live model, served on x86.** The microbenchmarks there showed 1.4–1.9× faster GEMMs, and GEMMs are 75–80% of live CPU on Zen 2 (H15).

The plan put a cheap ceiling measurement first. Proceed to QAT only if a W4 live model could save **≥ 15%** (≤ 0.85×).

## Method
- [`tools/w4_cpu_screen.py`](tools/w4_cpu_screen.py), using the shipped v6.1.0 `isosyll` and its `ISOSYLL_W4_PTQ` research hook (`crates/isosyll/src/decode.rs`).
- H0 (Threadripper PRO 3995WX, Zen 2, the same core family as xbabe0), core 124 at 99.5% idle, `--threads 1`.
- 150 LibriSpeech DEV S-half files. Live mode, the shipped live model.
- CPU from `wait4`, minus each arm's load-only CPU, so the load-time W4 conversion is excluded. Three rounds, order reversed on odd rounds.
- `-oracle` arms run the same W4 codes through the INT8 kernel. Their transcripts are identical (checked: `pre` vs `pre-oracle` gives the same text), so W4 vs its oracle is a pure kernel comparison. PTQ changes the transcripts, so comparing against I8 would confound the measurement.

## Result

Decode CPU, median of 3 rounds:

| Arm | W4 layers | CPU-s | vs I8 | **vs own oracle** | Rounds |
|---|---:|---:|---:|---:|---|
| I8 (shipped) | 0 | 29.51 | 1.000 | — | 30.05, 29.49, 29.51 |
| pre-oracle | 82 (INT8 kernel) | 29.50 | 1.000 | — | 30.05, 29.50, 29.24 |
| **pre** (the QAT target: post-nonlinearity layers stay INT8) | 82 | 30.75 | 1.042 | **1.042** | 31.08, 30.66, 30.75 |
| all-oracle | 132 (INT8 kernel) | 29.81 | 1.010 | — | 29.81, 29.82, 29.79 |
| **all** | 132 | 26.92 | 0.912 | **0.903** | 26.59, 26.99, 26.92 |

Rounds agree to within about 1%. An earlier, noisier screen on core 120 (40 and 200 files) gave the same direction: `all` about 0.88× and `pre` about 1.0×.

## Reading
- **The W4 kernels do not deliver their microbenchmark speedups inside the live engine.**
  - On the 82 layers QAT would target, W4 is **4% slower** than INT8.
  - Only converting all 132 layers, including the post-SiLU `ff*.w2` and `conv.pw2` that cause most of W4's WER loss (H51, H303/W1), saves about **10% CPU**.
- With R13, CPU-s per audio-s tracked core energy closely. Even the best case (all-W4, about 0.90×) is above the 0.85× bar, and it is the variant least likely to hold WER.
- **Decision:** do not spend GPU on live W4 QAT for energy. This screen replaces the planned 8-block xbabe0 campaign. A ~0.90–1.04× expected result cannot clear 0.85×.
- Below 4 bits (ternary, 2-bit, 1-bit, act7/U7) stays closed per H8/H9, H17, H51-PQ and H15.

## What could change this (not scheduled)
A per-shape profile of why W4 loses on the `pre` layers inside the engine. Those are mostly K = 384 projections at live chunk 4 (M ≈ 4), where per-call activation repacking may outweigh halved weight bytes; the K = 1536 `w2` layers are the ones that gain. If a kernel fix made W4 win on those shapes, re-run this screen first. It costs 10 minutes and needs no training.
