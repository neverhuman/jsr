# H314 — Capacity Growth Within the Owner +20% Active Energy Budget: Pre-Registration

Registered 2026-12-12 prior to any `H314` training run or DEV checkpoint scoring, under the owner's approved energy policy (`2026-12-12T07:12Z` / `07:22Z`):

- **WER must never regress** on any domain.
- **Active inference energy ceiling:** median **`<= 1.20×` of `v6.1.0`** on BOTH quiet Zen 2 (`xbabe0`, R-protocol) AND Apple M3 Ultra (`xbabe4`, 8-block AB/BA `proc_pid_rusage RUSAGE_INFO_V6`), justified **only** by statistically verified WER gains (`UCB < 0`).
- **Idle / silence power (`G9` sleep gate) unchanged** (`~0.056×` continuous, `<= 0.15×`).
- **Live streaming chunk latency unchanged** (`c4` / `160 ms`).

## 1. Scientific Hypothesis & Phase 0 Depth Calibration

Bare `S-16` (`16×384`, 56.7M params, 59.6 MB INT8) demonstrated large multi-domain headroom in `H306`/`H308` (`a2_ls80`: `−6.133 pp` / `−13.7%` rel AMI, `−1.340 pp` / `−6.4%` rel VoxPopuli), but could not absorb multi-domain conversational acoustics without `+0.091..+0.138 pp` drift on LibriSpeech DEV S-half relative to the 6-seed LibriSpeech soup `H247`.

**Hypothesis:** Growing the pure-INT8 (`fp32_kinds=[]`) encoder depth via zero-drift residual block insertion (`grow_depth.py`, 0 step-0 transcript diffs vs parent `S-16`) removes the `S-16` capacity bottleneck, enabling **simultaneous** statistically significant wins (`UCB < 0`) on LibriSpeech AND real-world AMI/VoxPopuli inside the `<= 1.20×` dual-platform active energy budget.

### Phase 0 Pinned-Core Depth Calibration (Completed Prior to Training — Zero DEV Reads)

Measured on H0 idle Zen 2 core `124` (`ABBA ×4`, `--threads 1`, zero-drift grown-at-init pure-INT8 `fp32_kinds=[]` bundles from `H247` so every depth produces `0/20` transcript diffs and exact matched B48 reranker trigger counts):

| Mode | Depth (`n_blocks × d_model`) | Zen 2 Pinned CPU Ratio (`ABBA ×4`) | Apple M3 Ultra Reference | Combined With `H313` Live Rerank (`1.0773×` Mac) | Budget Verdict (`<= 1.20×` vs `v6.1.0`) |
|---|---|---:|---:|---|---|
| **Live (`c4`)** | `S-16` (`16×384`, shipped) | `1.000×` | `1.000×` | `1.0773×` (`v6.2.0` `r14mac_v620`) | Baseline |
| **Live (`c4`)** | **`S-17` (`17×384`, `+1` block)** | `~1.066×` *(interpolated; verify pinned before train)* | `~1.06–1.08×` | **`~1.148×`** *(projected)* | **Primary Live target (with `H313`)** |
| **Live (`c4`)** | **`S-18` (`18×384`, `+2` blocks)** | **`1.132×`** *(measured, 40 wavs)* | `~1.13×` | `~1.219×` *(likely `> 1.20×` stacked)* | **Bare Live target / gated `H313` only** |
| **Live (`c4`)** | `S-20` (`20×384`, `+4` blocks) | `1.262×` *(measured)* | — | — | **REJECTED for Live (`> 1.20×`)** |
| **Final (`c32` + rerank)** | `S-18` (`18×384`) | `1.049×` *(measured, 24 wavs)* | — | N/A (Final already includes full `H261` rerank) | Inside budget |
| **Final (`c32` + rerank)** | `S-19` (`19×384`) | `1.098×` *(measured, 24 wavs)* | — | N/A | Inside budget |
| **Final (`c32` + rerank)** | **`S-20` (`20×384`, `+4` blocks)** | **`1.138×`** *(measured, 24 wavs)* | **`1.152×`** *(prior 8-block `s20` Mac run)* | N/A | **Primary Final target (`+4.8–6.2%` headroom)** |

## 2. Training Data, Disjointness, & Unscored TRAIN-Holdout Monitor

Reuses the exact leak-audited `parquet_v2` corpora and SHA-pinned speaker-disjoint 910-utt TRAIN-holdout monitor from [`H308/PREREG.md`](../H308_early_multidomain/PREREG.md) (`check_leak_ami_ihm.json` `d82b1d3b…`, `check_leak_voxpopuli_en.json` `056c4647…`, `holdout_excluded_speakers.json` `6b65b029…`, `reranker_cv_speaker_folds.json` `4d97a230…`). Zero DEV, `realworld_dev`, or sealed `O15`/LibriSpeech test reads occur during training or checkpoint monitoring.

## 3. Pre-Registered Execution Order & Arms (Final `S-20` FIRST, Then Live `S-17`/`S-18`)

Why **Final `S-20` FIRST**: `v6.2.0` (`H313`) just delivered a massive `−0.531 pp` live WER win (`−1.17 pp` AMI, `−0.90 pp` VoxPopuli) while leaving Final mode untouched at `v6.1.0` (`4.32%` full-DEV LibriSpeech, `40.18%` AMI, `17.63%` VoxPopuli). Growing Final to **`S-20` (`1.138×` Zen 2 / `1.152×` M3 Ultra)** uses our full `+20%` Final budget cleanly with zero reranker-stacking risk.

### 3.1 Final Mode (`S-20`, `20×384`, `chunk-modes 16,32,32,32`, max `<= 4` DEV-scored slots)

All Final arms initialize from shipped `v6.1.0` `F3` grown from `16 → 20` blocks via zero-drift `grow_depth.py` (`0` step-0 transcript diffs verified before step 1), with dual online teachers (`Parakeet-0.6B` `0.35` + `Nemotron-0.6B` `0.65`), `ARPA-X v2` (`0.12`), `ETM-KD` (`0.30`), `InterCTC` (`0.15`), `--mwer-w 0.55 --mwer-blank-penalty 0.0`, and `--exclude-speakers-file holdout_excluded_speakers.json`.

| Slot | Arm Name | Init & Mix | Seed | Steps | LR | Single Scored Checkpoint |
|---|---|---|---:|---:|---:|---|
| **1/4** | `h314_final_s20_ls80` | `grow_depth(F3, 16→20)`, `LS 0.80 / AMI 0.12 / Vox 0.08` | `31421` | `2,500` | `2.0e-5` | `step02500` EMA + shipped `content-fit.json` |
| **2/4** | `h314_final_s20_ls80_refit` | Slot `1/4` weights + TRAIN-only 3,000-utt `content-fit.json` refit (`H308 §6`) | — | — | — | Slot `1/4` + refit `content-fit.json` |
| **3/4** | `h314_final_s20_ls85` | `grow_depth(F3, 16→20)`, `LS 0.85 / AMI 0.09 / Vox 0.06` (higher LS anchor if Slot 1 misses LibriSpeech `UCB < 0`) | `31422` | `2,500` | `1.5e-5` | `step02500` EMA + refit `content-fit.json` |
| **4/4** | `h314_final_s20_soup` | Fixed `0.50 × Slot 1 + 0.50 × Slot 3` (runs **only** if Slot `1`, `2`, or `3` passed `G1` + `G3`) | — | — | — | `soup50` + refit `content-fit.json` |

### 3.2 Live Mode (`S-17` + `H313` Live Rerank, `chunk-modes 4,4,4,16`, max `<= 4` DEV-scored slots)

Before training Live, run a zero-drift `grow_depth(H247, 16→17)` pinned-core calibration (`H0` quiet core, `ABBA ×4`) confirming `S-17 + H313` stays `<= 1.18×` CPU (giving headroom below `1.20×` dual-platform energy).

| Slot | Arm Name | Init & Mix | Seed | Steps | LR | Single Scored Checkpoint |
|---|---|---|---:|---:|---:|---|
| **1/4** | `h314_live_s17_ls80` | `grow_depth(H247, 16→17)`, `LS 0.80 / AMI 0.12 / Vox 0.08` | `31411` | `2,500` | `2.0e-5` | `step02500` EMA + `v6.2.0` `live-content-fit.json` |
| **2/4** | `h314_live_s17_ls80_refit` | Slot `1/4` weights + TRAIN-only `live-content-fit.json` refit (`H313` protocol) | — | — | — | Slot `1/4` + refit `live-content-fit.json` |
| **3/4** | `h314_live_s17_ls85` | `grow_depth(H247, 16→17)`, `LS 0.85 / AMI 0.09 / Vox 0.06` | `31412` | `2,500` | `1.5e-5` | `step02500` EMA + refit `live-content-fit.json` |
| **4/4** | `h314_live_s17_soup` | Fixed `0.50 × Slot 1 + 0.50 × Slot 3` (runs **only** if Slot `1–3` passed `G1` + `G3`) | — | — | — | `soup50` + refit `live-content-fit.json` |

## 4. Unscored Step-1,000 Early-Kill Rule (Zero DEV Reads)

Evaluated via `research/H308_early_multidomain/tools/eval_train_holdout.py` at steps `500`, `1,000`, `1,500`, `2,000`, `2,500`. Stop an arm at **step 1,000** without spending a DEV slot if:
1. `ls_train_other` holdout WER exceeds `v6.1.0` (`0.6166%` live / `0.5447%` final) by `> +0.10 pp` AND failed to improve from step `500` to `1,000` (or exceeds by `> +1.00 pp`); **OR**
2. `ami_train` holdout WER failed to drop by at least `5%` relative vs `v6.1.0` (`> 46.47%` live / `> 42.14%` final).

## 5. Pre-Registered Promotion Gates (Strict — Zero Regressions)

All DEV comparisons are paired (`10,000` speaker-clustered bootstrap replicates, `whisper_normalizer 1.0.1` + `ultra-score` for real-world DEV, official `ops/eval/qualify.sh` for LibriSpeech DEV). Baseline for WER gates is **`v6.2.0`** (latest shipped); baseline for active energy ceiling is **`v6.1.0`** (`<= 1.20×` per owner policy).

| Gate | Metric / Dataset | Live Threshold (`S-17 + H313` vs `v6.2.0` WER / `v6.1.0` Energy) | Final Threshold (`S-20` vs `v6.2.0`=`v6.1.0`) |
|---|---|---|---|
| **G1 (AMI win)** | `realworld_dev/ami` (`12,207` utts) | **`>= 12%` rel drop vs `v6.2.0`** AND paired 95% `UCB < 0` | **`>= 12%` rel drop** (`<= 35.36%`) AND paired 95% `UCB < 0` |
| **G2 (VoxPopuli win)** | `realworld_dev/voxpopuli` (`1,753` utts) | **Paired 95% `UCB < 0`** vs `v6.2.0` | **Paired 95% `UCB < 0`** vs `v6.1.0` (`< 17.63%`) |
| **G3 (LibriSpeech S-half)** | LibriSpeech DEV S-half (`qualify.sh`) | **Paired 95% `UCB <= 0.000 pp`** vs `v6.2.0` *(zero regression on `5.068%`)* | **Paired 95% `UCB < 0.000 pp`** vs `v6.1.0` *(strict win on `4.32%`)* |
| **G3c (C-half check)** | LibriSpeech DEV C-half (once, frozen winner) | **Paired 95% `UCB <= +0.050 pp`** vs `v6.2.0` | **Paired 95% `UCB < 0.000 pp`** vs `v6.1.0` |
| **G4-pre (Pinned CPU)** | `QUALIFY_PIN_CORE` ABBA ×4 (`96` S-half utts) | Median **`<= 1.18×`** vs `v6.1.0` | Median **`<= 1.18×`** vs `v6.1.0` |
| **G4 (Dual-Platform Energy)** | Quiet Zen 2 (`xbabe0` R-protocol) + Apple M3 Ultra (`xbabe4` 8-block AB/BA) | Median **`<= 1.20×`** vs `v6.1.0` on BOTH platforms, `<= 1/8` blocks `> 1.23×` | Median **`<= 1.20×`** vs `v6.1.0` on BOTH platforms, `<= 1/8` blocks `> 1.23×` |
| **G5 (Cross-ISA)** | `panel730` (`x86_64` glibc/musl vs `aarch64`) | `730 / 730` byte-identical | `730 / 730` byte-identical |
| **G9 (Idle / Silence)** | `60 s` silence sleep gate (`xbabe0` + `xbabe4`) | Unchanged (`<= 0.15×` continuous) | Unchanged (`<= 0.15×` continuous) |

## 6. Kill Rule & Sealed Confirmation

- **3-strike kill rule:** At most `4` DEV-scored checkpoints per mode; stop the mode if none of Slots `1–3` passes `G1`, `G2`, and `G3` together.
- **Release lock & sealed test:** Obtain `@claude-v6` review + `RELEASE.lock` handoff ack, tag `bench-freeze-v1`, read each unread `O15` / LibriSpeech test half **once** via `ultra.ood.load_split`, log in `docs/ultra/LOOKS.jsonl`, and publish `FINDINGS.md` regardless of outcome.
