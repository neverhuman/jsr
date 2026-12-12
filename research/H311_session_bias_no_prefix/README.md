# H311: session bias without prefix credit

**Status:** `PRE-REGISTERED`. No decode has run yet.

- [`PREREG.md`](PREREG.md): arm N = `--session-bias --bias-no-prefix` vs H309's B, gates K1–K4 as in H309.
- [`tools/run_all.sh`](tools/run_all.sh): identity checks, then decode and score.
- Engine: `ContextBiasTrie::without_prefix_credit()`, `isosyll transcribe --bias-no-prefix` (opt-in).
