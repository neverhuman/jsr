# H305: W2.1 S-16 Live Candidate Qualification (`ops/eval/qualify.sh live`)

All three preserved W2.1 S-16 live exports from `/home/ubuntu/jsr-data/v6/exports/` were qualified through the official shipped-decoder harness (`ops/eval/qualify.sh live`, released `v6.0.0` `isosyll` binary `938cff87aa1b`, paired against the signed `v6.0.0` `live` baseline MANIFEST `23853096d190`, `ultra-score` seed `20261122`, 10,000 speaker-cluster replicates).

## Verdicts

| Candidate | S half (2,782 utts) | C half (2,785 utts) | Full DEV (5,567 utts) | Macro Δ (full DEV) | One-sided 95% bounds | CPU proxy ratio | Verdict |
|---|---:|---:|---:|---:|---|---:|---|
| `s16_live_v6_peak_soup_int8` | 5.43 → 5.55 (+0.126 pp) | 5.22 → 5.26 (+0.039 pp) | 5.32 → 5.41 | **+0.082 pp** | `[+0.033, +0.129]` | 0.992× | **regression** |
| `s16_live_fp32_hero_s600_int8` | 5.43 → 5.61 (+0.185 pp) | 5.22 → 5.30 (+0.074 pp) | 5.32 → 5.45 | **+0.128 pp** | `[+0.078, +0.181]` | 1.226× | **regression** |
| `s16_live_hero_s600_ema_int8` | 5.43 → 5.61 (+0.185 pp) | 5.22 → 5.25 (+0.032 pp) | 5.32 → 5.43 | **+0.105 pp** | `[+0.029, +0.182]` | 1.217× | **regression** |

## Conclusion
- None of the three LibriSpeech-retrained S-16 live candidates improves on shipped `v6.0.0` live (`H247` + `M5.v2.ulm` + LODR + streaming commit). Every candidate is a statistically significant **regression** on both the registered selection half (`S`) and full DEV (`lower > 0`), despite screening `−0.055 pp` in bare Python without the shipped LM/commit pipeline.
- **Decision:** W2.1 LibriSpeech-only S-16 live candidates do not ship. Sealed `test-clean` / `test-other` were not touched. Development pivots cleanly to W1 real-world benchmarking (`H304`), W5.3 exact non-GEMM speed/energy fusions, W4.1/W4.2 live-beam context biasing, and W3 fresh multi-teacher / far-field data driven by W1 error anatomy.

## Harness Fix Included
- `python/ultra/tools/qualify.py`: fixed `write_manifest()` in `--mode live` where scanning the bundle root (`mode_dir(bundle, "live")`) appended `MANIFEST` itself to `paths`, unlinked `MANIFEST`, and raised `FileNotFoundError` when hashing it.
- `python/ultra/tests/test_qualify.py`: added `test_manifest_rewrite_live_excludes_manifest_self` regression test.
