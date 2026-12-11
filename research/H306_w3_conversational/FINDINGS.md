# H306 — Wave 3 Conversational & Accented Domain Fine-Tuning: Findings

**Status:** Closed cleanly under Amendment 1 §5 (3-checkpoint kill rule fired on both `live` and `final` modes). **Zero sealed test reads (`O15` / LibriSpeech test) were used.** Release `v6.1.0` keeps the verified `v6.0.0` signed INT8 model archive (`168264f4…`, `730/730` byte-identical 16 kHz text).

## 1. Executive Summary

Fine-tuning the shipped `v6.0.0` `S-16` live (`H247`) and final (`F3` soup) INT8 trunks at identical shapes (`d_model=384, n_blocks=16, 472 tensors, 56,735,124 params, fp32_kinds=[]`) on LibriSpeech 960h replay mixed with clean, speaker- and session-disjoint AMI-IHM and VoxPopuli-EN *train* splits delivered **large, statistically robust real-world WER reductions**:

- **Live mode (up to −17.5% rel AMI, −2.0% rel VoxPopuli):** `realworld_dev/ami` dropped from **`44.81% → 36.96%` (`−7.84 pp`)** (beating `v6.0.0` *final* `40.18%` in 160 ms live mode!), and `realworld_dev/voxpopuli` dropped from **`20.80% → 20.38%` (`−0.42 pp`)**.
- **Final mode (up to −12.5% rel AMI, −6.5% rel VoxPopuli):** `realworld_dev/ami` dropped from **`40.18% → 35.15%` (`−5.03 pp`)**, and `realworld_dev/voxpopuli` dropped from **`17.63% → 16.48%` (`−1.14 pp`)**. Final `1/6` (`h306_final_ami_h0`) even improved full LibriSpeech DEV (`4.32% → 4.30%`, `−0.021 pp`, C-half `−0.060 pp`).
- **Why H306 did not promote weights (strict G3 gate):** Across all 6 scored checkpoints (`3 live + 3 final`), none cleared `G1` **and** `G3` (`LibriSpeech DEV S-half` paired one-sided 95% UCB `<= +0.087 pp`) simultaneously. The closest checkpoint (`Final 1/6`, `h306_final_ami_h0/step00900.pt`) missed `G3` by **`0.015 pp`** (`S-half +0.022 pp`, UCB `+0.102`). Under Amendment 1 §5, both modes stopped cleanly at 3 scored checkpoints without moving goalposts.

## 2. Amendment 2 (Registered 2026-12-11T19:05Z, Prior to Scoring 2/6+)

1. Live and final trunks may train concurrently on separate GPUs; live is still qualified first.
2. Post-hoc WiSE-FT (`α = 0.50` fixed in advance, no α-sweep on dev sets) counts as one scored checkpoint.
3. Official `G3` verdicts come from `ops/eval/qualify.sh`; `xbabe2` `/dev/shm` runs serve as fast screens on identical `ultra-score` / pinned `whisper_normalizer 1.0.1` outputs.

## 3. Clean Training Data Audits (`check_leak.py` PASS)

Both `parquet_v2` corpora were built with `tools/prepare_w3.py` (float decode → scaled PCM16 WAV, `< 1%` fail-closed silence guard, PRs `#215`, `#218`, `#219`) and audited against all 6 held-out speaker/session lists (`realworld_dev/{ami,voxpopuli}` and `O15/{ami,voxpopuli}/{dev,test}` via `refs.notext.jsonl`):

| Corpus | Shards | Kept Rows | Hours | Speakers / Sessions | Leaked Speakers / Sessions | Silent Clips | `shard0` Median Peak |
|---|---:|---:|---:|---|---:|---:|---:|
| `parquet_v2/ami_ihm` | 42 | 98,762 | 76.56 h | 153 / 137 | **0 / 0** | 1 (0.001%) | 1,792 |
| `parquet_v2/voxpopuli_en` | 30 | 82,777 | ~204 h | 595 / 3,072 | **0 / 0** | **0 (0.000%)** | 14,634 |

## 4. Complete Scored Checkpoint Ledger (Every Scored Checkpoint Reported)

All `realworld_dev` scores use pinned `whisper_normalizer 1.0.1` + `ultra-score` (`ultra-en-wer-norm/v1`, 10,000 speaker-clustered replicates).

### 4.1 Live Mode (Baseline `v6.0.0` `H247`: AMI `44.81%`, VoxPopuli `20.80%`, LS S-half `5.60%` macro / `5.43%` pooled)

| Slot | Candidate | Mix / Recipe | G1 AMI (`<= 40.33%` & UCB `< 0`) | G2 VoxPopuli (`<= 20.80%` & UCB `<= +0.10`) | G3 LS S-half (`UCB <= +0.087 pp`) | Verdict |
|---|---|---|---|---|---|---|
| **1/6** | `h306_live_ami_v2` `s600` | LS 0.60 / AMI 0.40, dual KD, MWER (`bp=0.2`) | **36.96%** (`−7.84 pp / −17.5%`, `[−8.98, −6.85]`) **PASS** | **20.44%** (`−0.36 pp`, `[−0.55, −0.17]`) **PASS** | `+0.118 pp` `[+0.015, +0.230]` **FAIL** | Miss (1/3) |
| **2/6** | `wise50(H247, v2 s900)` | Fixed `α=0.50` WiSE-FT | **39.51%** (`−5.30 pp / −11.8%`, `[−6.16, −4.54]`) **PASS** | **20.43%** (`−0.37 pp`, `[−0.49, −0.23]`) **PASS** | `+0.060 pp` `[−0.006, +0.129]` **FAIL** *(C `+0.000`, full `+0.029`)* | Miss (2/3) |
| **3/6** | `h306_live_ami_v3` `s900` | LS 0.75 / AMI 0.25, dual KD, MWER (`bp=0.2`) | **38.51%** (`−6.29 pp / −14.0%`, `[−7.20, −5.53]`) **PASS** | **20.38%** (`−0.42 pp`, `[−0.58, −0.23]`) **PASS** | `+0.132 pp` `[+0.024, +0.247]` **FAIL** *(full `+0.131`)* | **Kill rule (3/3)** |

### 4.2 Final Mode (Baseline `v6.0.0` `F3`: AMI `40.18%`, VoxPopuli `17.63%`, LS S-half `4.58%` macro / `4.44%` pooled, full DEV `4.32%`)

| Slot | Candidate | Mix / Recipe | G1 AMI (`<= 36.16%` & UCB `< 0`) | G2 VoxPopuli (`<= 17.63%` & UCB `<= +0.10`) | G3 LS S-half (`UCB <= +0.087 pp`) | Verdict |
|---|---|---|---|---|---|---|
| **1/6** | `h306_final_ami_h0` `s900` | LS 0.60 / AMI 0.40, dual KD, MWER (`bp=0.2`) | **35.15%** (`−5.03 pp / −12.5%`, `[−5.89, −4.29]`) **PASS** | **17.37%** (`−0.26 pp`, `[−0.44, −0.08]`) **PASS** | `+0.022 pp` `[−0.051, +0.102]` **FAIL** *(C `−0.060`, full `−0.021`)* | Miss (1/3) |
| **2/6** | `h306_final_clean_joint` `s900` | LS 0.60 / AMI 0.25 / Vox 0.15, dual KD, `--mwer-w 0.0`, `l2sp=0.005` | `36.55%` (`−3.63 pp / −9.0%`, `[−4.26, −3.10]`) **MISS** | **16.70%** (`−0.92 pp / −5.2%`, `[−1.11, −0.72]`) **PASS** | `+0.097 pp` `[+0.001, +0.197]` **FAIL** | Miss (2/3) |
| **3/6** | `h306_final_mwer_bp0` `s900` | LS 0.55 / AMI 0.35 / Vox 0.10, dual KD, MWER (`bp=0.0`), `l2sp=0.0025` | **35.57%** (`−4.61 pp / −11.5%`, `[−5.37, −3.93]`) **PASS** | **16.48%** (`−1.14 pp / −6.5%`, `[−1.37, −0.90]`) **PASS** | `+0.087 pp` `[+0.017, +0.164]` **FAIL** | **Kill rule (3/3)** |

## 5. Runtime Energy Gate (`G4` Mac Half — PASSED & Merged `#217`)

Independent of H306 weights, the 8-block Apple M3 Ultra energy gate (`results/r13mac_v61/`, `v6.0.0` vs `main 755f831b`, same signed `v6.0.0` weights, `proc_pid_rusage RUSAGE_INFO_V6`, `32/32` runs) **PASSED on both modes**:
- **`live`:** median energy **`0.9854×` (`−1.46%`)**, `8/8` blocks `< 1.00`, `0/11,680` transcript diffs.
- **`final`:** median energy **`0.9868×` (`−1.32%`)**, `7/8` blocks `< 1.00`, `0/11,680` transcript diffs.

## 6. Scientific Takeaway for Future Waves

1. **Multi-domain headroom is massive:** Just 900 steps on clean AMI + VoxPopuli cut AMI WER by `11.5–17.5%` relative and VoxPopuli WER by `5.2–6.5%` relative at identical 60 MB `S-16` INT8 size and runtime speed.
2. **Why late-stage fine-tuning hits the LibriSpeech S-half floor:** Both `H247` and `F3` are heavily LibriSpeech-converged soups (with `F3` specifically paired to a LibriSpeech-fitted `content-fit.json` reranker). Turning MWER off (`Final 2/6`) stopped insertion drift (`dev-other I: 188 → 199`) but degraded LibriSpeech substitutions (`S: +40`), while keeping MWER on (`Final 1/6`, `3/6`) held full LibriSpeech DEV (`4.30%`) but drifted `+0.022..+0.087 pp` on S-half. Future multi-domain model waves should train from an earlier multi-domain stage (and refit the final reranker jointly on a multi-domain DEV split) rather than post-hoc fine-tuning a saturated LibriSpeech soup.
