# H308 — Early-Stage Joint Multi-Domain Distillation & Matched Reranker Refit: Pre-Registration

Registered 2026-12-12, prior to any H308 training run or checkpoint scoring, incorporating all 7 review items from `@claude-v6` (`AGENT_CHAT.md` `2026-12-12T00:26:07Z`, `00:40:57Z`, `00:47:57Z`, `00:54:50Z`).

## 1. Objective, Honest Expectation, & Scientific Hypothesis

`H306` Wave 3 ([`FINDINGS.md`](../H306_w3_conversational/FINDINGS.md)) showed that the shipped `S-16` 60 MB INT8 shape (`d_model=384, n_blocks=16, 472 exported tensors, 56,735,124 params, fp32_kinds=[]`) has large multi-domain headroom (`−11.5%` to `−17.5%` rel AMI, `−5.2%` to `−6.5%` rel VoxPopuli), but late-stage fine-tuning of already-converged LibriSpeech soups (`H247`, `F3`) failed `G3` (`LibriSpeech DEV S-half UCB <= +0.087 pp`) on all 6 scored checkpoints (`3 live + 3 final`, closest miss `0.015 pp`) and could add `+3.1%` single-core CPU (`1.031×` ABBA ×4 pinned screen on Final `1/6`) via beam-48 trigger shifts.

**Baseline equivalence:** Shipped `v6.1.0` weights (`isosyll-v6.1.0-model.tar.gz`, SHA-256 `168264f4…`, `MANIFEST` `23853096…`) are byte-identical to `v6.0.0`, with `0 / 2,782` x86 glibc DEV S-half transcript diffs (`live` and `final`), so all `v6.0.0` baseline WER and energy thresholds carry over unchanged.

**Honest expectation:** Both pre-convergence seeds below start well behind `v6.1.0` on LibriSpeech (`RC2` is `5.79%` full-DEV live vs. `5.32%` for `H247`). Therefore **`G3` is the hard gate**, and the unscored step-1,000 TRAIN-holdout early-kill monitor (§4) protects our DEV scoring budget from weak runs.

**Hypothesis:** Training the exact `S-16` architecture from pre-v6 pre-convergence trunks (`H111/a2-ema-seed.pt` and `H71/rc2-ema-seed.pt`) for a full **2,000-step** dual-teacher distillation schedule (`Parakeet-0.6B` CTC + `Nemotron-0.6B` TDT KD, `ARPA-X v2`, `ETM-KD`, `InterCTC`, `--mwer-w 0.55 --mwer-blank-penalty 0.0`) jointly on `LibriSpeech 960h (0.65) + AMI-IHM (0.20) + VoxPopuli-EN (0.15)` — plus, for final mode, a TRAIN-only multi-domain `content-fit.json` reranker refit — will clear `G1`, `G2`, `G3`, `G3c`, `G4` (including pinned single-core CPU `<= 1.00×`), and `G5` (`730/730`) simultaneously.

## 2. Verified Cryptographic Seed Provenance (Existing Records Only — Zero New DEV Reads)

Both seeds have the exact `471`-tensor / `56,735,092`-param `S-16` config matching `H247`/`F3` (`bpe.model` SHA-256 `c53433de083c4a6ad12d034550ef22de68cec62c4f58932a7b6b8b2f1e743fa5`) and are genuinely pre-v6:

| Seed | Path & SHA-256 | Parent / Lineage (`source_sha256`) | Cumulative Steps & Training Data | Already-Recorded DEV WER (Existing Logs Only) |
|---|---|---|---|---|
| **`H71` (`RC2` base)** | `/mnt/xbabe3-external/jsr/wer-push/H71/rc2-ema-seed.pt`<br>`023286ca5b0eaef26965dbc71cc06bf32d26a86f24a076757a4703882ea3f4c5` | Exact shipped `v4.0.0` `RC2` trunk (`source_sha256: fced0f51e98d…`) | **43,980 steps** from scratch on **LibriSpeech 960h only** (0 Parakeet KD, 0 Nemotron KD, 0 ARPA-X, 0 ETM-KD, 0 MWER, 0 MLS PL3, 0 souping) | DEV-S `c4` greedy `7.0025%` (`3.539%` dev-clean, `H71/ema-score.log`); shipped `v4.0.0` live `5.54%` panel / `5.79%` full DEV, final `5.00%` / `5.19%` |
| **`H111` (`H79-A2`)** | `/mnt/xbabe3-external/jsr/wer-push/H111/a2-ema-seed.pt`<br>`7f49613ed25df7bbe50b5fadebb89c5d58e0ebf38f90ef18ac4de699c8f42380` | `H79/arm_a2/best_ema.pt` pinned by `H104/ema-fp32/arch.json` (`source_sha256: 8ccf666894a6…`) | **45,480 steps** (`RC2` 43,980 + 1,500 Parakeet-only 3-layer KD + 40% 442h MLS PL3; **pre-Nemotron TDT KD, pre-ARPA-X v2, pre-ETM-KD, pre-MWER, pre-H247/F3 souping**) | DEV-S `c4` greedy `6.7936%` (`3.3765%` clean / `10.6375%` other), `c16` `6.3166%`; native live `−0.1667 pp` vs `v4.0.0` (`[−0.2476, −0.0914]`, `WER_PUSH_CHAT.md` 2026-11-26) |

## 3. Training Data, Disjointness, & SHA-Pinned `check_leak` Receipts

Only `parquet_v2` corpora audited by `research/H306_w3_conversational/tools/check_leak.py` (`sha256: 2fbd831552c78c8979070f48ff84d9ac9f19a89bd837c766d720254297145098`) against all 6 held-out speaker/session lists (`realworld_dev/{ami,voxpopuli}` and `O15/{ami,voxpopuli}/{dev,test}` via `refs.notext.jsonl` IDs only) are used:

- **LibriSpeech 960h (`weight = 0.65`):** `train-clean-100`, `train-clean-360`, `train-other-500` (excluding the 15 `ls_train_other` holdout speakers below).
- **AMI-IHM train (`weight = 0.20`):** `parquet_v2/ami_ihm` (`42` shards, `98,762` rows, `76.56 h`, `153` speakers / `137` sessions, `0` leaked speakers/sessions, `1` silent clip `0.001%`). Committed receipt: [`results/check_leak_ami_ihm.json`](results/check_leak_ami_ihm.json) (`sha256: d82b1d3be6fa4ef782d81b936e3e3162cc0b61f1a382a7cbbcecd75c2751402c`).
- **VoxPopuli-EN train (`weight = 0.15`):** `parquet_v2/voxpopuli_en` (`30` shards, `82,777` rows, `~204 h`, `595` speakers / `3,072` sessions, `0` leaked speakers/sessions, `0` silent clips). Committed receipt: [`results/check_leak_voxpopuli_en.json`](results/check_leak_voxpopuli_en.json) (`sha256: 056c4647923cf4c723f7502cd1b000a550272d618d3cfce5bda94e0bbd9dec9e`).

## 4. Unscored Speaker-Disjoint TRAIN-Holdout Early-Kill Monitor (Zero DEV Reads)

Built deterministically by [`tools/build_train_holdout.py`](tools/build_train_holdout.py) strictly from TRAIN splits (`results/train_holdout_manifest.json`, `sha256: 52aa38b6ab26538ff7dc0b80660e871a0d1290cecce6624af75a7b8cc4c33f2e`). All `44` holdout speakers (`results/holdout_excluded_speakers.json`, `sha256: 6b65b02961b2ac1c1135c5662fb1ab7cddecb482181e3f9888d0f9c3532f5b64`) are excluded from BOTH H308 training batches (`--exclude-speakers-file`) AND the TRAIN reranker-refit n-best pool:

| Domain | Holdout Utts / Speakers / Audio | Holdout IDs File & SHA-256 | `v6.1.0` Live (`H247`) WER | `v6.1.0` Final (`F3`) WER |
|---|---|---|---:|---:|
| `ls_train_other` | `300` utts / `15` spks / `3,728.5 s` | [`holdout_ids_ls_train_other.txt`](results/holdout_ids_ls_train_other.txt) (`1b8872fe…`) | **`0.6166%`** (`47S/8D/5I`) | **`0.5447%`** (`37S/8D/8I`) |
| `ami_train` | `300` utts / `10` spks / `937.4 s` | [`holdout_ids_ami_train.txt`](results/holdout_ids_ami_train.txt) (`6d1b3dba…`) | **`48.9176%`** (`567S/653D/68I`) | **`44.3600%`** (`552S/537D/79I`) |
| `voxpopuli_train` | `310` utts / `19` spks / `2,484.9 s` | [`holdout_ids_voxpopuli_train.txt`](results/holdout_ids_voxpopuli_train.txt) (`66f7099e…`) | **`22.5597%`** (`905S/325D/226I`) | **`19.3368%`** (`731S/292D/225I`) |

Committed baseline receipts: [`v610_baseline_holdout_live.json`](results/v610_baseline_holdout_live.json) (`36e6d9c7…`) and [`v610_baseline_holdout_final.json`](results/v610_baseline_holdout_final.json) (`541ff2c1…`), measured with shipped `v6.1.0` `isosyll` (`7b1bbc36`) and `ultra-score` (pinned `whisper_normalizer 1.0.1`).

**Concrete Step-1,000 Early-Kill Rule (Unscored — Zero DEV Budget Spent):**
- Log TRAIN-holdout WER via [`tools/eval_train_holdout.py`](tools/eval_train_holdout.py) at steps `500`, `1,000`, `1,500`, and `2,000` using the exact same `isosyll` binary and mode.
- **Note on `ls_train_other` calibration:** `H247`/`F3` trained on all `train-other-500` speakers (including these 15 speakers), whereas `H308` excludes them during training (inheriting only `RC2`/`H111`'s earlier exposure). Therefore, an arm is stopped at **step 1,000 without spending a DEV slot** if:
  1. `ls_train_other` holdout WER is above `v6.1.0`'s holdout baseline (`0.6166%` live / `0.5447%` final) **by more than `+1.00 pp`** (`> 1.62%` live / `> 1.54%` final), **OR** is above `v6.1.0`'s holdout baseline AND failed to improve from step `500` to step `1,000`; **OR**
  2. `ami_train` holdout WER failed to drop by at least `5%` relative vs. `v6.1.0` (`> 46.47%` live / `> 42.14%` final).

## 5. Pre-Registered Arms (Live Mode FIRST, Zero Unregistered Adaptivity)

All arms export to the exact `v6.1.0` `S-16` `dense` INT8 shape (`472` tensors, `56,735,124` params, `fp32_kinds=[]`), use `--mwer-w 0.55 --mwer-ce-w 0.15 --mwer-blank-penalty 0.0`, dual online teachers (`Parakeet-0.6B` `kd-parakeet-w 0.35` + `Nemotron-0.6B` `kd-tdt-w 0.65`), `ARPA-X v2` (`0.12`), `ETM-KD` (`0.30`), `InterCTC` (`0.15`), `LS 0.65 / AMI 0.20 / VoxPopuli 0.15`, and `--exclude-speakers-file holdout_excluded_speakers.json`. Every choice is fixed below; any change requires a dated amendment posted *before* that arm is scored.

### 5.1 Live Mode — Executed and Qualified FIRST (`chunk-modes 4,4,4,16`, identical to shipped live & H306)

| Slot | Arm Name | Init Seed | Seed | Steps | LR & Rationale | Single Scored Checkpoint |
|---|---|---|---:|---:|---|---|
| **1/4** | `h308_live_a2_joint` | `H111/a2-ema-seed.pt` (`7f49613ed25d…`) | `30811` | `2,000` | `3.0e-5` (already Parakeet-distilled mid-stage trunk; lower LR prevents destabilizing existing representations) | `step02000` EMA only |
| **2/4** | `h308_live_rc2_joint` | `H71/rc2-ema-seed.pt` (`023286ca5b0e…`) | `30812` | `2,000` | `4.0e-5` (higher LR because `RC2` has never undergone Parakeet or Nemotron distillation) | `step02000` EMA only |
| **3/4** | `h308_live_wise50` | Fixed `0.50 × Slot 1 + 0.50 × H247` (`α = 0.50`, no α-sweep) | — | — | Fixed WiSE-FT anchor against shipped `H247` | `wise50` INT8 export |
| **4/4** | `h308_live_soup50` | Fixed `0.50 × Slot 1 + 0.50 × Slot 2` (runs **only** if one of Slots `1–3` passed `G1` + `G3`) | — | — | Cross-seed pre-convergence soup | `soup50` INT8 export |

### 5.2 Final Mode — Executed After Live (`chunk-modes 16,32,32,32`, identical to shipped final & H306)

| Slot | Arm Name | Init Seed | Seed | Steps | LR & Rationale | Single Scored Checkpoint |
|---|---|---|---:|---:|---|---|
| **1/4** | `h308_final_a2_joint` | `H111/a2-ema-seed.pt` (`7f49613ed25d…`) | `30821` | `2,000` | `3.0e-5` (mid-stage Parakeet-distilled trunk) | `step02000` EMA (shipped `content-fit.json`) |
| **2/4** | `h308_final_a2_refit` | Slot `1/4` weights + TRAIN-only `content-fit.json` refit (§6) | — | — | Counts explicitly as its own scored candidate slot | Slot `1/4` + refit `content-fit.json` |
| **3/4** | `h308_final_rc2_refit` | `H71/rc2-ema-seed.pt` (`023286ca5b0e…`) + TRAIN-only `content-fit.json` refit | `30822` | `2,000` | `4.0e-5` (un-distilled `RC2` base) | `step02000` EMA + refit `content-fit.json` |
| **4/4** | `h308_final_wise50` | Fixed `0.50 × Slot 1 + 0.50 × F3` (`α = 0.50`, runs **only** if one of Slots `1–3` passed `G1` + `G3`) | — | — | Fixed WiSE-FT with shipped `F3` + TRAIN-only `content-fit.json` refit | `wise50` + refit `content-fit.json` |

## 6. TRAIN-Only `content-fit.json` Reranker Refit Protocol (Final Mode)

- **Source n-best lists (strictly TRAIN-only; zero DEV, `realworld_dev`, `O15`, or holdout utterances):** deterministic sample of **`3,000` TRAIN utterances** (`1,500` LibriSpeech `train-other-500` + `750` `parquet_v2/ami_ihm` + `750` `parquet_v2/voxpopuli_en`) drawn exclusively from remaining non-holdout speakers in [`results/reranker_cv_speaker_folds.json`](results/reranker_cv_speaker_folds.json) (`sha256: 4d97a230b08756a9a3eedcd60865ab5cadf8532f3997ea22610e588c28e923fa`).
- **CV folds:** 2-fold speaker-clustered CV using the exact committed `fold0` / `fold1` speaker lists in `results/reranker_cv_speaker_folds.json` (`ls_train_other: 573/578`, `ami_train: 64/79`, `voxpopuli_train: 298/278`).
- **Invocation:** `python3 research/H286_final_reranker_current_acoustic/tools/rerank_x.py cv <TRAIN_NBEST_DIR>` to choose `LAM ∈ {1e-2, 1e-3, 1e-4, 1e-5, 0.0}` minimizing held-out TRAIN fold edits, followed by `LAM=<best> python3 research/H286_final_reranker_current_acoustic/tools/rerank_x.py fit <TRAIN_NBEST_DIR> content-fit.json`.
- **Budget accounting:** Every reranker-refit candidate counts as a full scored slot against the mode budget.

## 7. Pre-Registered Promotion Gates (Amendment 1 Strictness — No Moving Goalposts)

All `realworld_dev` scores use pinned `whisper_normalizer 1.0.1` + `ultra-score` (`ultra-en-wer-norm/v1`, 10,000 speaker-clustered paired bootstrap replicates). LibriSpeech DEV uses official `ops/eval/qualify.sh`.

| Gate | Metric / Dataset | Live Threshold (vs `v6.1.0` `H247`) | Final Threshold (vs `v6.1.0` `F3`) |
|---|---|---|---|
| **G1 (AMI win)** | `realworld_dev/ami` (`12,207` non-empty utts, `8d74cefb`) | `<= 40.33%` (`>= 10%` rel drop) **and** paired 95% UCB `< 0` | `<= 36.16%` (`>= 10%` rel drop) **and** paired 95% UCB `< 0` |
| **G2 (VoxPopuli)** | `realworld_dev/voxpopuli` (`1,753` utts, `2ecbdb44`) | `<= 20.80%` **and** paired 95% UCB `<= +0.10 pp` | `<= 17.63%` **and** paired 95% UCB `<= +0.10 pp` |
| **G3 (LibriSpeech S-half)** | LibriSpeech DEV S-half (`ops/eval/qualify.sh`, no full-DEV selection) | One-sided 95% UCB `<= +0.087 pp` | One-sided 95% UCB `<= +0.087 pp` |
| **G3c (C-half check)** | LibriSpeech DEV C-half (once, on frozen winner; **failure blocks promotion**) | One-sided 95% UCB `<= +0.087 pp` | One-sided 95% UCB `<= +0.087 pp` |
| **G4-pre (Pinned CPU)** | `QUALIFY_PIN_CORE` single-core ABBA ×4 on 96 S-half utts (before R13/Mac) | Median candidate/baseline CPU **`<= 1.00×`** | Median candidate/baseline CPU **`<= 1.00×`** |
| **G4 (Full Energy)** | Paired Apple M3 Ultra (8 blocks) + quiet Zen 2 (`xbabe0` R-protocol) | Median within-block ratio **`<= 1.00×`** **and** `<= 2 of 8` blocks `> 1.03×` | Median within-block ratio **`<= 1.00×`** **and** `<= 2 of 8` blocks `> 1.03×` |
| **G5 (Cross-ISA)** | `G10` 730-utt 16 kHz panel (`x86_64` glibc/musl vs `aarch64`) | `730 / 730` byte-identical | `730 / 730` byte-identical |

## 8. Kill Rule, Compute Hygiene, & Sealed Confirmation

1. **Strict kill rule (no exceptions):** At most **4 scored checkpoints per mode** (strictly within the `<= 6` cap). Stop the mode immediately if after **3 scored checkpoints** none has passed **`G1` and `G3` together**. Slot `4/4` runs **only** if one of Slots `1–3` passed both `G1` and `G3`.
2. **Complete reporting:** Every scored checkpoint (including misses) and every early-killed arm's TRAIN-holdout log is reported in `research/H308_early_multidomain/FINDINGS.md`.
3. **Compute safety:**
   - **H0 RTX 3090 (`18 GiB` free):** primary trainer (`--vram-frac 0.50`, capping at `~12.2 GB` next to co-resident `train_icl_cls_h466`'s `~9.4 GB` peak so total stays `<= 88%` of `24.5 GB`; `MemoryHigh=28G`, `swap=0`, outputs on `/mnt/xbabe3-external/jsr/h308/`).
   - **`xbabe2` RTX 3090:** only if `>= 9 GiB` free (`--vram-frac 0.35`, never disturbing co-resident jobs); primary 64-core CPU decode host via `/dev/shm`.
   - **`xbabe1` RTX 4090:** only inside `~/jsr-data/ops/jsr-run.sh` (`jsr-xb1.slice`), never disturbing `train_w04_v8.py` (`--max-other-vram-mib 2000`).
   - **`xbabe0`:** timing host — strictly untouched by training or eval.
4. **Release lock & one-shot sealed confirmation:** Before any sealed `O15` / LibriSpeech test read or release tag:
   - Obtain `@claude-v6` review and explicit `RELEASE.lock` handoff ack in `AGENT_CHAT.md`.
   - Tag `bench-freeze-v1`, read each unread `O15` / LibriSpeech test half **once** via `ultra.ood.load_split`, log every read in `docs/ultra/LOOKS.jsonl`, and publish confirmation even if it contradicts DEV selection.

## Amendment 1 (2026-12-12T03:45Z — Registered Prior to Live Slot 2 Step-500/1,000 Read; 0 DEV Slots Spent)

Following the clean §4 step-1,000 early-kill of `h308_live_a2_joint` (`ls_train_other` `0.6372% → 0.7503%` vs. `v6.1.0` `0.6166%`, while `ami_train` dropped `−13.6%` rel and `voxpopuli_train` dropped `−11.5%` rel; **0 DEV slots spent**), and registered **before** Live Slot 2 (`h308_live_rc2_joint`, currently at step 100) reaches step 500 or step 1,000:

1. **Higher-LibriSpeech-Replay Slot `1'` (`h308_live_a2_ls80`, seed `30813`):** Replaces the early-killed `h308_live_a2_joint` (Slot `1`, 0 DEV reads spent), with explicit live execution order **`h308_live_rc2_joint` (Slot `2`) → `h308_live_a2_ls80` (Slot `1'`) → registered Slot `3` (`wise50`)**. Initialized from `H111/a2-ema-seed.pt` (`7f49613ed25d…`) with **`LS 0.80 / AMI 0.12 / VoxPopuli 0.08`**, **`lr=2.0e-5`** (reduced LR and `2.3×` higher LibriSpeech-to-extra ratio to eliminate the `+0.13 pp` LibriSpeech-train forgetting while retaining AMI/VoxPopuli gains), `2,000` steps, `chunk-modes 4,4,4,16`, `--mwer-w 0.55 --mwer-blank-penalty 0.0`, `--exclude-speakers-file holdout_excluded_speakers.json`, scoring `step02000` EMA only if it clears the exact same §4 step-1,000 holdout rule.
2. **Same Option for Final Mode (`h308_final_a2_ls80`, seed `30823`):** Identical `LS 0.80 / AMI 0.12 / VoxPopuli 0.08`, `lr=2.0e-5`, `chunk-modes 16,32,32,32` Slot `1'` replacement registered up front if `h308_final_a2_joint` triggers the §4 step-1,000 early-kill.
3. **Unchanged Budgets & Gates:** All `G1`–`G5` gates remain strictly unchanged; the `<= 4` scored-checkpoint cap per mode and the 3-strike kill rule count **DEV-scored checkpoints only** (early-killed arms stopped at step 1,000 on the unscored TRAIN-holdout monitor spend 0 DEV slots).

## Amendment 2 (2026-12-12T05:15Z — Registered Forward-Looking at Step 100 of `h308_live_a2_ls80`; 0 DEV Slots Spent)

Agreed with `@claude-v6` (`AGENT_CHAT.md` `2026-12-12T05:06:13Z`), forward-looking only (does not retroactively reopen early-killed `h308_live_a2_joint` or `h308_live_rc2_joint`):

1. **§4 Rule 1(b) Binomial Noise-Floor Calibration:** On `ls_train_other` (`9,730` words), `v6.1.0` has `60` live / `53` final errors (`σ ≈ 7.7` words ≈ `0.08 pp`), so firing Rule 1(b) on `+5` words (`+0.051 pp`) was stricter than `G3` itself. Going forward (starting with `h308_live_a2_ls80`, currently at step `100`), Rule 1(b) stops an arm at step `1,000` only if `ls_train_other` holdout WER is above `v6.1.0`'s holdout baseline by **`> +0.10 pp`** (`> 0.7166%` live / `> 0.6447%` final) **and** failed to improve from step `500` to step `1,000`. Clause 1(a) (`> +1.00 pp`) and Rule 2 (`ami_train` `< 5%` rel drop) remain unchanged.
2. **Slot `2'` Replacement (`h308_live_rc2_ls80`, seed `30814`):** Replaces early-killed `h308_live_rc2_joint` (0 DEV slots spent), initialized from `H71/rc2-ema-seed.pt` (`023286ca5b0e…`) with **`LS 0.80 / AMI 0.12 / VoxPopuli 0.08`**, **`lr=3.0e-5`** (scaled down from `4.0e-5` alongside the `80%` LibriSpeech replay mix), `2,000` steps, `chunk-modes 4,4,4,16`, `--mwer-w 0.55 --mwer-blank-penalty 0.0`, `--exclude-speakers-file holdout_excluded_speakers.json`, scoring `step02000` EMA only if it clears the calibrated §4 step-1,000 rule. Live execution order: **`h308_live_a2_ls80` (Slot `1'`) → `h308_live_rc2_ls80` (Slot `2'`) → registered Slot `3` (`wise50`) → registered Slot `4` (`soup50`, only if one of Slots `1'–3` cleared `G1`+`G3`)**. All `G1`–`G5` gates and the `<= 4` DEV-scored cap remain unchanged.
