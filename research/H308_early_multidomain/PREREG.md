# H308 — Early-Stage Joint Multi-Domain Distillation & Matched Reranker Refit: Pre-Registration

Drafted 2026-12-12, prior to any H308 training run or checkpoint scoring, following the honest closure of `H306` Wave 3 ([`research/H306_w3_conversational/FINDINGS.md`](../H306_w3_conversational/FINDINGS.md)) and the signed `v6.1.0` release (`7b1bbc36`).

## 1. Objective & Scientific Hypothesis

`H306` Wave 3 proved that the exact shipped `S-16` 60 MB INT8 shape (`d_model=384, n_blocks=16, 472 exported tensors, 56,735,124 params, fp32_kinds=[]`) has large multi-domain headroom: just 900 fine-tuning steps on clean AMI-IHM and VoxPopuli-EN cut AMI WER by **`−11.5%` to `−17.5%` relative** and VoxPopuli WER by **`−5.2%` to `−6.5%` relative**, with `Final 1/6` even improving full LibriSpeech DEV (`4.32% → 4.30%`). However, none of the 6 scored late-stage fine-tunes cleared `G1` and `G3` (`LibriSpeech DEV S-half UCB <= +0.087 pp`) simultaneously; the closest missed by **`0.015 pp`** (`+36` insertions).

`H306` isolated two structural causes:
1. **Late-stage perturbation of a LibriSpeech-saturated soup:** Starting from converged, MWER-sharpened `H247` / `F3` (`lr=2e-5`, 900 steps) trades LibriSpeech sharpness for conversational adaptation.
2. **Miscalibrated LibriSpeech-only reranker (`content-fit.json`):** `F3`'s shipped 8-weight linear reranker was fitted solely on `F3` LibriSpeech TRAIN n-best lists; its word-count (`nw`, `nw_content`) and LM scaling weights do not match a multi-domain acoustic trunk.

**Hypothesis:** Training the exact same `S-16` architecture from an **earlier pre-convergence `S-16` trunk** (`H111/a2-ema-seed.pt`, `sha256: 7f49613ed25d…`, or `H71/rc2-ema-seed.pt`, `sha256: 023286ca5b0e…`; identical `471`-tensor / `56,735,092`-param config) for a full **2,000-step** dual-teacher distillation schedule (`Parakeet-0.6B` CTC + `Nemotron-0.6B` TDT KD, `ARPA-X v2`, `ETM-KD`, `InterCTC`, and `--mwer-w 0.55 --mwer-blank-penalty 0.0`) jointly on **`LibriSpeech 960h (0.65) + AMI-IHM (0.20) + VoxPopuli-EN (0.15)`**, followed by a **TRAIN-only multi-domain `content-fit.json` reranker refit** (`research/H286_final_reranker_current_acoustic/tools/rerank_x.py`, zero runtime cost), will clear **`G1` (`>= 10%` rel AMI drop)**, **`G2` (VoxPopuli win / non-regression)**, **`G3` (`LibriSpeech DEV S-half UCB <= +0.087 pp`)**, **`G4` (energy/speed parity)**, and **`G5` (`730/730` cross-ISA parity)** simultaneously.

## 2. Training Data & Disjointness Contract

Reuses exclusively the leak-audited `parquet_v2` corpora verified by `research/H306_w3_conversational/tools/check_leak.py` against all 6 held-out speaker and session lists (`realworld_dev/{ami,voxpopuli}` and `O15/{ami,voxpopuli}/{dev,test}` via `refs.notext.jsonl` IDs only — never reading sealed texts):

- **LibriSpeech 960h (`weight = 0.65`):** `train-clean-100`, `train-clean-360`, `train-other-500`.
- **AMI-IHM train (`weight = 0.20`):** `parquet_v2/ami_ihm` (`42` shards, `98,762` rows, `76.56 h`, `153` speakers / `137` sessions, `0` leaked speakers, `0` leaked sessions, `1` silent clip `0.001%`).
- **VoxPopuli-EN train (`weight = 0.15`):** `parquet_v2/voxpopuli_en` (`30` shards, `82,777` rows, `~204 h`, `595` speakers / `3,072` sessions, `0` leaked speakers, `0` leaked sessions, `0` silent clips).
- **Reranker refit data (strictly TRAIN-only):** n-best lists generated from disjoint TRAIN utterances (`LibriSpeech train` + `AMI train` + `VoxPopuli train`), with `lambda` chosen by 2-fold speaker-clustered CV on TRAIN only. Zero DEV or O15 utterances ever enter reranker fitting.

## 3. Candidate Arms & Fixed Pre-Registered Budget

All checkpoints export at the exact `v6.1.0` `S-16` `dense` INT8 shape (`472` tensors, `56,735,124` params, `fp32_kinds=[]`, identical latency and memory footprint).

| Mode | Slot | Planned Arm | Init Trunk (SHA-256) | Steps / Key Recipe |
|---|---|---|---|---|
| **Final** | `1/4` | `h308_final_a2_joint` `s2000` (EMA) | `H111/a2-ema-seed.pt` (`7f49613ed25d…`) | 2,000 steps, `LS 0.65 / AMI 0.20 / Vox 0.15`, dual KD, `MWER w=0.55 bp=0.0`, `lr=3e-5` |
| **Final** | `2/4` | `h308_final_a2_joint` `s2000` + TRAIN-refit `content-fit.json` | Slot `1/4` weights + TRAIN-only `rerank_x.py` | Zero-cost 8-weight reranker refit on TRAIN n-best lists |
| **Final** | `3/4` | `h308_final_rc2_joint` `s2000` (EMA) + TRAIN-refit `content-fit.json` | `H71/rc2-ema-seed.pt` (`023286ca5b0e…`) | 2,000 steps, second pre-convergence trunk, `lr=4e-5`, same mix + TRAIN reranker |
| **Final** | `4/4` | Fixed `0.50/0.50` soup (`Slot 1 + Slot 3`, or `Slot 1 + F3`) + TRAIN-refit `content-fit.json` | Fixed `α = 0.50` (no α-sweep on DEV) | Soup + TRAIN-only reranker |
| **Live** | `1/4`–`4/4` | Parallel pre-convergence live arms (`chunk-modes 4,4,4,8`, `delay_penalty=0.0`, `H111` & `H71` seeds + fixed `α=0.50` soup) | `H111` (`7f49613ed25d…`) / `H71` (`023286ca5b0e…`) | Executed after Final proves the early-stage joint hypothesis or concurrently on free GPUs |

## 4. Pre-Registered Promotion Gates (Identical Strictness to H306 — No Moving Goalposts)

All `realworld_dev` WER scores use pinned `whisper_normalizer 1.0.1` + `ultra-score` (`ultra-en-wer-norm/v1`, 10,000 speaker-clustered paired bootstrap replicates). LibriSpeech DEV uses official `ops/eval/qualify.sh`.

| Gate | Metric / Dataset | Live Threshold (vs `v6.1.0` `H247`) | Final Threshold (vs `v6.1.0` `F3`) |
|---|---|---|---|
| **G1 (AMI win)** | `realworld_dev/ami` (`12,207` non-empty utts, `8d74cefb`) | `<= 40.33%` (`>= 10%` rel drop) **and** paired 95% UCB `< 0` | `<= 36.16%` (`>= 10%` rel drop) **and** paired 95% UCB `< 0` |
| **G2 (VoxPopuli)** | `realworld_dev/voxpopuli` (`1,753` utts, `2ecbdb44`) | `<= 20.80%` **and** paired 95% UCB `<= +0.10 pp` | `<= 17.63%` **and** paired 95% UCB `<= +0.10 pp` |
| **G3 (LibriSpeech)** | LibriSpeech DEV S-half (`ops/eval/qualify.sh`) | One-sided 95% UCB `<= +0.087 pp` | One-sided 95% UCB `<= +0.087 pp` |
| **G3c (C-half check)** | LibriSpeech DEV C-half (once, on frozen winner) | One-sided 95% UCB `<= +0.087 pp` | One-sided 95% UCB `<= +0.087 pp` |
| **G4 (Speed & energy)** | Paired Apple M3 Ultra (8 blocks) + quiet Zen 2 (`xbabe0`) | `<= 1.00×` median energy (`<= 1.03×` per-block gate, no beam inflation) | `<= 1.00×` median energy (`<= 1.03×` per-block gate, no beam inflation) |
| **G5 (Cross-ISA)** | `G10` 730-utt 16 kHz panel (`x86_64` glibc/musl vs `aarch64`) | `730 / 730` byte-identical | `730 / 730` byte-identical |

## 5. Kill Rule, Reporting, & Sealed Confirmation

1. **Scoring cap:** At most **4 scored checkpoints per mode** (`final <= 4`, `live <= 4`). Every scored checkpoint (including misses) is reported in `research/H308_early_multidomain/FINDINGS.md`.
2. **Kill rule:** Stop a mode if after **3 scored checkpoints** none has passed **`G1` and `G3`** together (unless Slot 4 is the pre-registered fixed `α=0.50` soup of two already-trained trunks).
3. **Compute safety:** Respect competing GPU workloads on all hosts (`--vram-frac` cap, `MemoryHigh` / `swap=0` cgroups, never disturb `xbabe0` timing runs or `xbabe1`'s `train_w04_v8.py` `--max-other-vram-mib 2000` limit).
4. **Release lock & confirmation:** Before any sealed `O15` / LibriSpeech test read or release tag:
   - Obtain `@claude-v6` review & `RELEASE.lock` handoff ack in `AGENT_CHAT.md`.
   - Tag `bench-freeze-v1`, run the one-shot sealed confirmation via `ultra.ood.load_split`, log every read in `docs/ultra/LOOKS.jsonl`, and publish confirmation even if it contradicts DEV selection.
