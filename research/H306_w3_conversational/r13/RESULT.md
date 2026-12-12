# R13 result: v6.1.0 engine energy on x86 (Zen 2, xbabe0), judged as registered

**Verdict: FAIL in both modes. Anchors are valid, so the verdict stands.**

Gate ([`PREREG.md`](PREREG.md), registered 2026-12-11 before any arm ran):
- the median of 8 paired block ratios (v6.1.0 J / v6.0.0 J) must be ≤ 1.00;
- no more than 2 of 8 blocks may be above 1.03.

The ratio is core-MSR energy per audio-second, idle-subtracted, on the reserved CCX with the memlat gate. Campaign ended 2026-12-12T05:51:52Z ([`campaign.log`](campaign.log), per-arm JSONs `b<k>-r13-*.json`).

| Block | Live J, v6.0.0 → v6.1.0 | Live ratio | Live CPU-s/s | Final J, v6.0.0 → v6.1.0 | Final ratio | Final CPU-s/s |
|---:|---|---:|---|---|---:|---|
| 1 | 0.3103 → 0.3455 | 1.1134 | 0.0434 → 0.0386 | 0.3694 → 0.3687 | 0.9980 | 0.0397 → 0.0399 |
| 2 | 0.2401 → 0.3191 | 1.3289 | 0.0411 → 0.0361 | 0.4386 → 0.4303 | 0.9811 | 0.0373 → 0.0376 |
| 3 | 0.3042 → 0.3057 | 1.0050 | 0.0358 → 0.0361 | 0.3621 → 0.3628 | 1.0018 | 0.0390 → 0.0392 |
| 4 | 0.3253 → 0.3510 | 1.0790 | 0.0346 → 0.0340 | 0.3306 → 0.4310 | 1.3035 | 0.0411 → 0.0376 |
| 5 | 0.4694 → 0.2635 | 0.5614 | 0.1747 → 0.0473 | 0.4287 → 0.4324 | 1.0086 | 0.0375 → 0.0375 |
| 6 | 0.3521 → 0.3557 | 1.0101 | 0.0343 → 0.0345 | 0.4365 → 0.4278 | 0.9800 | 0.0373 → 0.0375 |
| 7 | 0.3541 → 0.3532 | 0.9976 | 0.0342 → 0.0345 | 0.4300 → 0.4316 | 1.0037 | 0.0375 → 0.0375 |
| 8 | 0.3506 → 0.3522 | 1.0045 | 0.0343 → 0.0348 | 0.4294 → 0.4323 | 1.0068 | 0.0375 → 0.0373 |
| **Median** | | **1.0075** ❌ | | | **1.0028** ❌ | |
| **Blocks > 1.03** | | **3/8** ❌ | | | 1/8 ✅ | |

**Validity.** The anchor medians must reproduce R6 within ±5%. Both pass, so the verdict stands:

| Anchor | Median J/s | R6 | Difference |
|---|---:|---:|---:|
| Live (`anchor730-live`) | 0.3376 | 0.328 | +2.9% |
| Zipformer (`anchor730-zip`) | 0.5689 | 0.573 | −0.7% |

## Reading (descriptive; it does not change the verdict)

- **Blocks 1–5 ran under foreign load.** xbabe0's load average was about 45 from other projects' jobs until about 03:50Z. Every row there carries `foreign_load_changed`, and several pairs are clearly contaminated:
  - live b2 1.33 and b5 0.56 (the v6.0.0 arm reported CPU 0.175 after a quiet-wrapper retry);
  - final b4 1.30.
- **Blocks 6–8 ran on a quiet host** (load about 1–2):
  - live 1.010, 0.998, 1.005 (median 1.005);
  - final 0.980, 1.004, 1.007 (median 1.004);
  - CPU-s/s about +0.6% live (0.0343 → 0.0346) and flat in final.
- **v6.1.0's runtime is at x86 energy parity within about 0.5%, but not at or below 1.00.** Transcripts are byte-identical (0 / 2,782 S-half diffs, both modes). The source is **unmeasured**. v6.0.0 → v6.1.0 changed two candidates on the x86 path:
  - the W5.3 non-GEMM fusions (`kernels/x86_avx2/quant_fast.rs` +403 lines, `encoder/block.rs` +352, `kernels/dispatch_i8.rs` +177). These are the changes that made Apple Silicon 1.4% cheaper.
  - the #211 context-bias plumbing in `beam/`, evaluated even when no bias is set.

  A per-phase CPU profile (`ultra-engine-eval --profile`) of both versions on one pinned core is the next step.
- **Apple Silicon (r13mac_v61) passed:** 0.985× live, 0.987× final.

## Consequence

Registered gates bind. The x86 energy claim for v6.1.0 is **not made**, and the release notes state this result. v6.1.0 is already published. Whether it stays Latest was the owner's call.

**Owner ruling (2026-12-12, after this result):** "We can give up 20% of our power for better WER." Energy may now rise to at most 1.20× the latest release, provided the WER gain is real and nothing regresses (`docs/ultra/DECISIONS.md`). v6.1.0's measured +0.3% to +0.8% at identical transcripts is inside that budget, so **v6.1.0 stays Latest**. Later releases are gated at ≤ 1.20× energy, measured on both x86 and Mac, with any increase stated in their notes.
