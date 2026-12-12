# H313 findings: live end-of-utterance H261 reranking

Pre-registration: [`PREREG.md`](PREREG.md) (`fa375468`, registered before any scored decode). Amendment 1 (`69ad96d2`) is
**void**: its precondition failed, because H308 `a2_ls80` step 2,000 did not qualify. Its LibriSpeech S-half result was
+0.138 [+0.035, +0.237] (`h308/qualify_a2_ls80_s2000/qualify.md`), so no AR/A arm was decoded.

## Verdict

| Gate | Rule | Result | |
|---|---|---|---|
| **K1** S-half | upper bound < 0 | −0.531 pp [−0.626, **−0.438**] | ✅ |
| **K2** AMI dev | upper bound ≤ +0.10 | −1.166 pp [−1.328, **−1.014**] | ✅ |
| **K3** VoxPopuli dev | upper bound ≤ +0.10 | −0.902 pp [−1.021, **−0.779**] | ✅ |
| **K4** pinned CPU screen | median ≤ 1.10× | **1.1059×** | ❌ by 0.006 (see below) |
| **K5** energy, Mac | 8-block median ≤ 1.20× | live **1.0773×** [1.0747, 1.0786], final 0.9968× | ✅ |
| **K5** energy, x86 | 8-block median ≤ 1.20× | see [x86 energy](#k5-x86-energy-r14) | |

- **K4 fails as registered.** It is a screen with a 1.10× bar set in this PREREG, stricter than the owner's 1.20×
  energy budget. Registered gates bind, so the default flip needs the **owner's explicit override** of K4 before any
  tag. The measured energy (K5) is the owner's criterion and is reported in full.

## WER (live, R vs B paired, 10,000 speaker-clustered replicates, seed 20260101)

Macro WER, with S/D/I in the score JSONs under [`results/`](results/).

| Set | Utts | B (v6.1.0 live) | R (reranked) | Δ [one-sided 95%] | Hyps changed |
|---|---:|---:|---:|---|---:|
| LibriSpeech S-half | 2,782 | 5.598 | 5.068 | −0.531 [−0.626, −0.438] | 585 |
| LibriSpeech C-half (descriptive) | 2,785 | 5.234 | 4.679 | −0.555 [−0.652, −0.457] | 610 |
| **LibriSpeech full DEV** | 5,567 | 5.405 (pooled **5.325**) | 4.861 (pooled **4.788**) | **−0.544 [−0.614, −0.475]** | 1,195 |
| AMI dev (whisper-normalised) | 12,207 | 44.805 | 43.639 | −1.166 [−1.328, −1.014] | 4,803 |
| VoxPopuli dev (whisper-normalised) | 1,753 | 20.801 | 19.899 | −0.902 [−1.021, −0.779] | 961 |

- **The C-half replicates the S-half**: −0.555 vs −0.531.
- **Size of the gain:** larger than H318's −0.356, because H318's baseline was the 27M-pair terminal. The shipped
  `isosyll` live path had no terminal at all. This matches H319's estimate of about −0.50.
- **Void checks:** B matches the stored per-file references with **0 diffs** on every set:
  - AMI and VoxPopuli: v6.0.0 per-file live hyps;
  - S-half and C-half: H309 live B.
- **Implementation fidelity (pre-scoring, unscored):** 40/40 S-half files equal H305's offline replay `curveLive/q100`.

## K4 CPU screen (pinned single core, 150 S-half files, `--threads 1`)

[`tools/cpu_screen.py`](tools/cpu_screen.py). Decode CPU excludes each arm's one-file load CPU. ABBA × 3; medians reported.

| Run | Core | B rounds (s) | R rounds (s) | Ratio | Status |
|---|---|---|---|---:|---|
| 1 | 123 | 313.7, 569.5, 443.4 | 398.4, 1245.0, 35.6 | 0.898 | **invalid**: H0 memory crunch (4 GB available); values are physically impossible |
| 2 | 124 | 143.7, 31.2, 30.3 | 101.9, 30.3, 30.0 | 0.970 | **invalid**: round 1 disturbed; load term contaminated |
| 3 (registered read) | 127 | 30.2, 32.7, 31.9 | 33.7, 35.2, 56.5 | **1.1059** | round 3 R disturbed; the median absorbs it |

- **Direct whole-process check** (core 124, 150 files, alternating, no subtraction):
  - B: 30.78 / 30.80 s; R: 33.87 / 34.72 s (**1.11×** including load);
  - load-only: 0.92 vs 1.82 s;
  - so decode alone is about **1.08×**.
- **Memory:**
  - peak RSS 321 → 645 MB on Linux. Live mode now also loads `lm/final.ulm` and `lm/t2.utfr`.
  - Mac footprint 370.9 → 831.6 MB.

All runs are kept in `results/k4*.json`.

## K5 Mac energy (R14-mac, Gemini, xbabe4 M3 Ultra)

8 counterbalanced AB/BA blocks, 32/32 runs, 730-utterance panel (5,259.6 audio-s), `proc_pid_rusage RUSAGE_INFO_V6`.

**Arms:**
- **Baseline:** v6.1.0 `aarch64-macos` binary, shipped model.
- **Candidate:** `f70694bb` (`ops/release/build.sh aarch64-apple-darwin`), with model MANIFEST `4998708b…` (shipped model plus
  `lm/live-content-fit.json`).

| Mode | Median energy | Range | CPU | Wall | Footprint | Text |
|---|---:|---|---:|---:|---|---|
| live | **1.0773×** | 1.0747–1.0786 | 1.0975× | 1.0963× | 370.9 → 831.6 MB | 148/730 changed by design |
| final | **0.9968×** | 0.9935–0.9988 | 1.0015× | 1.0015× | 446.7 → 446.6 MB | **730/730 identical** |

Receipts are in [`results/r14mac/`](results/r14mac/).

## Cross-ISA parity

Candidate transcripts on the 730 panel, x86-64 glibc (R14 block 1) vs aarch64 macOS (R14-mac block 1):
- **0 diffs** in live and in final.
- Both platforms change the same 148 live transcripts vs v6.1.0.

## K5 x86 energy (R14)

xbabe0 R-protocol: reserved CCX, memlat gate, 8 rotated blocks, anchors. Arms: v6.1.0 glibc vs the `f70694bb` glibc build.

Block 1: live **1.087×**, final 0.999×.

_The full 8-block result is added when the campaign finishes._
