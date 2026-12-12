# H311: session bias without prefix credit

**Status:** `CLOSED — no recommendation` (K3 fails; no prefix credit ≈ H309). Engine change not merged. See [`FINDINGS.md`](FINDINGS.md).

- [`PREREG.md`](PREREG.md): arm N = `--session-bias --bias-no-prefix` vs H309's B, gates K1–K4 as in H309.
- [`tools/run_all.sh`](tools/run_all.sh): identity checks, then decode and score.
- Engine: `ContextBiasTrie::without_prefix_credit()`, `isosyll transcribe --bias-no-prefix` (opt-in).
