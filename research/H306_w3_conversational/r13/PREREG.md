# R13: v6.1.0 engine energy gate (registered 2026-12-11, before any R13 arm ran)

**Question.** Does main (755f831b: W5.3 fused norm/add-norm/SiLU quantization, plus W4 context bias, which is off by default)
use no more energy than the released v6.0.0 binary? Both decode the same shipped model, so the transcripts are identical:
0 of 20,418 utterances differ, in each mode.

**Binaries.**
- `r12/bin/v600/isosyll`: the released v6.0.0 glibc build. sha256 prefix 938cff87aa1b921d7a72.
- `r13/bin/main/isosyll`: `ops/release/build-glibc.sh` at 755f831b, the same recipe as the release. sha256 prefix 65efb50d74d691828372.

**Protocol.** As in R12, including amendments 1 and 2: the reserved CCX and the memlat gate. Eight blocks.

**Gate (per mode, final and live).**
- The pairing is main J / v6.0.0 J within each block. The verdict uses the median of the 8 block ratios.
- The candidate **passes** if the median is at most 1.00.
- It also **must not** have more than 2 of 8 blocks above 1.03.
- **Validity:** the anchor medians reproduce R6 within ±5%: live 0.328 J/s, Zipformer 0.573 J/s. If an anchor is
  outside that band, the verdict stands only if the R12 / R13 anchor medians agree within 3% (the same host state as
  R12). The R12 Zipformer anchor median was about +7% versus R6, and the paired ratios do not depend on it. Either way,
  the anchor result is reported.

**Report.** All per-block ratios, CPU-s per audio-s, flags, and the anchors go to `runs/r13/RESULT.md` and to H306 FINDINGS.
