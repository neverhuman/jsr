# v6.0.0 release receipts

The release was prepared as v5.3.0 and renumbered to v6.0.0 before tagging (owner: major release); `rel-*` arms and `isosyll-rel` are the same code. Copied verbatim from the benchmark hosts on 2026-12-10. The figures in
[`docs/ultra/releases/v6.0.0.md`](../../../docs/ultra/releases/v6.0.0.md) are computed from these files.

- `mac_m3ultra/`: M3 Ultra (xbabe4). Process energy comes from `proc_pid_rusage(RUSAGE_INFO_V6)`, sampled every 50 ms.
  - `PREREG.md` (sha256 `10721e67…`, written before any run) and its driver [`tools/mac_cost.py`](tools/mac_cost.py). The live diagnostic and the release confirmation reuse that driver with different `ARMS` (diagnostic: `v52-live`, `main-live`, `main-live-lc`, 6 blocks; release: `v52-live`, `rel-live`, `rel-final`, 4 blocks) and their own output folders.
  - `r11mac_8block_receipts.jsonl`: 8 counterbalanced blocks × 7 arms, 56 rows, all rc 0.
  - `r11mac_8block_analysis.json`: output of [`tools/mac_analyze.py`](tools/mac_analyze.py), the median of within-block ratios plus a one-sided 95% bootstrap upper bound over blocks (10,000 resamples, seed 20261122).
  - `live_diag_6block_receipts.jsonl`: the live-mode follow-up that located the `MallocLargeCache` cost. Its `main-live-lc` arm sets the variable, which disables the re-exec.
  - `rel_4block_receipts.jsonl`: the release binary, live and final.
  - Every arm's `transcripts_sha256` covers the JSONL, which includes `wall_s`. Text equality is checked on the `text` field.
- `x86_zen2/`: Threadripper PRO 3995WX, Zen 2 (xbabe3, the integration host), one pinned core (`taskset -c 118`) on a shared host.
  - `paired_final_live.txt` and `live_diag_6block.txt` (block, arm, mode, user s, sys s, max RSS KiB), with their scripts.
  - `cmp-*.md`: paired `ultra-score` reports for the #198 resampler on 16/44.1/48 kHz input. A is the v6.0.0 engine before #198; B is #198.
- `model_candidates/`: the FP32-hero S-20 final exports decoded through the shipped final pipeline (isosyll release binary: beam, LM and H265 reranker) on the 730 panel. Each is paired against shipped v4.2.0 final (A, 4.24%) with `ultra-score` and seed 20261122. None has a one-sided 95% upper bound below zero.
