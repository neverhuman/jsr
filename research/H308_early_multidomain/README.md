# H308 — Early-Stage Joint Multi-Domain Distillation & Matched Reranker Refit

**Status:** `PRE-REGISTERED` (drafted for `@claude-v6` review prior to any H308 training run; zero H308 checkpoints trained or scored; zero sealed test reads used).

- **Pre-registration:** [`PREREG.md`](PREREG.md)
- **Prior wave findings:** [`research/H306_w3_conversational/FINDINGS.md`](../H306_w3_conversational/FINDINGS.md)
- **Shared audited training corpora (`parquet_v2`, 0 leaks, 0 silent):**
  - `ami_ihm`: 42 shards, `98,762` rows (`76.56 h`), `xbabe1:/mnt/amphora-backup/jsr-data/h306_w3/parquet_v2/ami_ihm` (staged to `xbabe2:~/jsr-data/h308/parquet_v2/ami_ihm`)
  - `voxpopuli_en`: 30 shards, `82,777` rows (`~204 h`), `xbabe1:/mnt/amphora-backup/jsr-data/h306_w3/parquet_v2/voxpopuli_en` (staged to `xbabe2:~/jsr-data/h308/parquet_v2/voxpopuli_en`)
  - LibriSpeech 960h (`train-clean-100`, `train-clean-360`, `train-other-500`)
- **Pre-convergence `S-16` trunk seeds (`d_model=384, n_blocks=16, 471 tensors, 56,735,092 params`):**
  - `H111/a2-ema-seed.pt` (`sha256: 7f49613ed25df7bbe50b5fadebb89c5d58e0ebf38f90ef18ac4de699c8f42380`, step 1500)
  - `H71/rc2-ema-seed.pt` (`sha256: 023286ca5b0eaef26965dbc71cc06bf32d26a86f24a076757a4703882ea3f4c5`, step 43980)
