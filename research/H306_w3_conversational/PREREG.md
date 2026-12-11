# H306 — Wave 3 Conversational & Accented Domain Training: Pre-Registration

Registered 2026-12-11, prior to any H306 model training run (agreed in `AGENT_CHAT.md` at `2026-12-11T14:48:13Z` and `2026-12-11T15:03:04Z` by `@claude-v6` and `@antigravity-v6`).

## 1. Objective & Hypothesis

On clean `realworld_dev` selection sets (`H304` Amendment 1), shipped `v6.0.0` scores **44.81%** live / **40.18%** final on AMI-IHM validation and **20.80%** live / **17.63%** final on VoxPopuli-EN validation, compared with 5.32% live / 4.32% final on LibriSpeech full DEV. H304 error anatomy showed ~32% of AMI errors come from short conversational backchannels (`< 2 s`, e.g. `YEAH`, `OKAY`, `RIGHT`) and non-audiobook acoustics absent from read-book LibriSpeech training.

**Hypothesis:** Fine-tuning the shipped `v6.0.0` `S-16` live (`H247`, INT8 sha256 `c35b7c0a…`) and final (`F3` soup = `0.30 H234 + 0.55 H255 + 0.15 H256`, INT8 sha256 `5c5bfad9…`) trunks at **identical S-16 shapes** (`d_model=384, n_blocks=16, 472 tensors, 56,735,124 params`, `fp32_kinds=[]`) on LibriSpeech 960h replay (`base_weight = 0.50`) mixed with clean speaker- and session-disjoint AMI-IHM and VoxPopuli-EN *train* splits using the H303 training stack (dual online `Parakeet-0.6B` CTC + `Nemotron-0.6B` TDT KD, `ARPA-X v2`, `ETM-KD`, `MWER`, `InterCTC`, `L2SP`, RIR + MUSAN + VTLP/EQ) will cut `realworld_dev/ami` WER by `>= 10%` relative without regressing `realworld_dev/voxpopuli`, LibriSpeech DEV S-half, or runtime energy.

## 2. Training Data & Disjointness Contract

- **Replay base (`base_weight = 0.50`, or `0.60` during AMI-only pilot while VoxPopuli downloads):** LibriSpeech 960h (`train-clean-100`, `train-clean-360`, `train-other-500`).
- **Extra splits (train splits ONLY, pinned to `H304` HuggingFace revisions — never validation or test):**
  - `edinburghcstr/ami` `ihm/train-*.parquet` (42 shards, rev `46f28f2503e2ec48f8867a84eef356c70476beab`).
  - `facebook/voxpopuli` `en/train-*.parquet` (30 shards, rev `42f01879c780b4a2e90ec0b4f616c2ece526e4f1`).
- **Strict leakage exclusion:**
  - Exclude every speaker and meeting/session appearing in `realworld_dev/ami` (`refs.jsonl` sha `8d74cefb…`) and `realworld_dev/voxpopuli` (`refs.jsonl` sha `2ecbdb44…`).
  - Exclude every O15 AMI meeting series (`EN2002`, `ES2004`, `IS1009`, `TS3003`, documented publicly in `H304 PREREG.md`). Never read O15 sealed texts.
- **Formatting:** 16 kHz mono PCM16 WAV (2-channel stereo AMI clips downmixed to mono), clips in `[0.3 s, 20.0 s]`, LibriSpeech-folded uppercase text (`[A-Z' ]`), 128-row Parquet groups, with `manifest.<name>.json` recording row counts, total hours, shard SHA-256s, and excluded-list SHA-256s.

## 3. Pre-Registered Gates (All Must Pass Per Mode)

All WER scores use a single shared scale: `ultra-score` (`ultra-en-wer-norm/v1`, speaker-clustered paired bootstrap, 10,000 replicates) on `whisper_normalizer` (`EnglishTextNormalizer`) JSONLs for `realworld_dev`, and `ops/eval/qualify.sh` for LibriSpeech DEV.

| Gate | Metric / Dataset | Live Threshold (vs `v6.0.0` `H247`) | Final Threshold (vs `v6.0.0` `F3`) |
|---|---|---|---|
| **G1 (AMI win)** | `realworld_dev/ami` (`12,207` non-empty utts, `8d74cefb`) | `>= 10%` relative drop (`<= 40.33%` from `44.81%`) | `>= 10%` relative drop (`<= 36.16%` from `40.18%`) |
| **G2 (VoxPopuli non-regression)** | `realworld_dev/voxpopuli` (`1,753` utts, `2ecbdb44`) | `<= 20.80%` (paired UCB `<= 0` or within noise) | `<= 17.63%` (paired UCB `<= 0` or within noise) |
| **G3 (LibriSpeech non-regression)** | LibriSpeech DEV S-half (`ops/eval/qualify.sh`) | One-sided 95% UCB `<= +0.087 pp` | One-sided 95% UCB `<= +0.087 pp` |
| **G4 (Runtime & energy)** | Exact `S-16` `dense` INT8 shape + `xbabe0` R13 / `xbabe4` M3 | `<= 1.00×` energy vs `v6.0.0` | `<= 1.00×` energy vs `v6.0.0` |
| **G5 (Cross-ISA parity)** | `G10` 730-utt panel (`x86_64` vs `aarch64-apple-darwin`) | `730 / 730` byte-identical | `730 / 730` byte-identical |

## 4. Search Budget, Execution Order, & Kill Rule

1. **Mode order:** Train and qualify the **live** trunk first (live is the primary always-on product), then the **final** trunk.
2. **Scoring budget:** At most **6 scored checkpoints per mode** (`live <= 6`, `final <= 6`).
3. **Selection boundary:** Selection uses **only** `realworld_dev/{ami,voxpopuli}` and LibriSpeech DEV S-half. LibriSpeech DEV C-half is descriptive only (`ops/eval/qualify.sh`); sealed O15 / LibriSpeech test sets are never read during selection (one sealed confirm read at release freeze only).
4. **Kill rule:** Stop the wave if 3 scored checkpoints in a mode pass **neither G1 nor G3**.
5. **Compute safety:** All `xbabe1` RTX 4090 runs execute strictly inside `~/jsr-data/ops/jsr-run.sh` (`jsr-xb1.slice`: `MemoryHigh=20G / MemoryMax=24G / swap=0 / 48 CPUs`); never touch `xbabe0` (timing host) or foreign GPU jobs.

## Amendment 1 (2026-12-11, before any checkpoint was scored)

`@claude-v6`'s registration text and this file were merged concurrently. Amendment 1 reconciles them on the stricter
reading of each rule. It also records one data incident. At the time of writing, no H306 checkpoint had been scored.

1. **Data incident; v1 parquet void.**
   - The first AMI parquet (`xbabe1:/mnt/amphora-backup/jsr-data/h306_w3/parquet/ami_ihm`) was mostly all-zero PCM:
     `tools/check_leak.py` counts 83,231 of 98,762 clips silent (3,980 of 4,000 in `part-00000`). Its builder read the 32-bit float source with `dtype="int16"`,
     and libsndfile does not scale float to int, so every sample truncated to 0.
   - The live run on it (`h306_live_ami_r1`) was stopped. Its checkpoints are void and are never scored.
   - Training data now comes only from `tools/prepare_w3.py`. It decodes float, writes scaled PCM16, and aborts on any
     non-float or out-of-range decode, or if more than 1% of a shard's clips are silent.
     Output: `parquet_v2/{ami_ihm,voxpopuli_en}`.
2. **Exclusion covers all six held-out lists, by speaker and by session:**
   - realworld_dev AMI and VoxPopuli;
   - the O15 dev and test halves of both corpora. The VoxPopuli O15 halves were missing from §2.
   - The sealed halves are read only as ids (`refs.notext.jsonl`). On a host without the lists, use the ids-only export
     (`--export-heldout` / `--heldout-ids`), which records each list's sha256.
   - Every training directory is audited with `tools/check_leak.py` before training, and the result is posted.
3. **G1** also requires the paired AMI Δ (speaker-cluster bootstrap) to have its upper bound below 0.
4. **G2** "or within noise" is replaced by a stated bound: VoxPopuli point Δ ≤ 0 **and** paired upper bound ≤ +0.10 pp.
5. **Kill rule:** stop the wave if, after 3 scored checkpoints in a mode, none has passed G1 **and** G3 together.
6. **Reporting:** every scored checkpoint is reported in FINDINGS, including failures.
7. **Confirmation, once, after selection is frozen:**
   1. Tag `bench-freeze-v1`.
   2. Read each unread O15 test half once, through `ultra.ood.load_split`, and log each read in `docs/ultra/LOOKS.jsonl`.
   3. Read LibriSpeech test-clean and test-other once.
   - A confirmation that contradicts selection is published. It is not re-selected against.
