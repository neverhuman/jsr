# H308 — Early-Stage Joint Multi-Domain Distillation & Matched Reranker Refit

**Status:** `CLOSED — NO PROMOTION` (`3/4` Live DEV slots + `1/4` Final DEV slot scored; `0` sealed test reads used; pivoted to `H313` / `H314`).

- **Findings:** [`FINDINGS.md`](FINDINGS.md)
- **Pre-registration:** [`PREREG.md`](PREREG.md)
- **Prior wave findings:** [`research/H306_w3_conversational/FINDINGS.md`](../H306_w3_conversational/FINDINGS.md)
- **Tools:**
  - [`tools/build_train_holdout.py`](tools/build_train_holdout.py): builds speaker-disjoint TRAIN-holdout monitor & TRAIN reranker 2-fold CV speaker lists.
  - [`tools/eval_train_holdout.py`](tools/eval_train_holdout.py): evaluates any exported bundle on the TRAIN-holdout monitor using the shipped `isosyll` binary and `ultra-score` (pinned `whisper_normalizer 1.0.1`).
- **Committed SHA-pinned pre-registration receipts (`results/`):**
  - `check_leak_ami_ihm.json` (`d82b1d3b…`) & `check_leak_voxpopuli_en.json` (`056c4647…`) — `0` leaked speakers, `0` leaked sessions across all 6 held-out lists.
  - `train_holdout_manifest.json` (`52aa38b6…`), `holdout_ids_{ls_train_other,ami_train,voxpopuli_train}.txt`, `holdout_excluded_speakers.json` (`6b65b029…`), `reranker_cv_speaker_folds.json` (`4d97a230…`).
  - `v610_baseline_holdout_{live,final}.json` (`36e6d9c7…`, `541ff2c1…`) — shipped `v6.1.0` (`H247` / `F3`) baseline WERs on the exact same TRAIN-holdout monitor.
