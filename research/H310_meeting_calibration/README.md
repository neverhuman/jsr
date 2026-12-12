# H310: meeting-audio emission calibration (`--blank-penalty`)

**Status:** `CLOSED — null at step 1` (no TRAIN grid value met the selection rule; no DEV read). See [`FINDINGS.md`](FINDINGS.md).

- [`PREREG.md`](PREREG.md): select a blank penalty per mode on H308's TRAIN holdouts, then one DEV read, gates M1–M4.
- [`tools/tune_grid.sh`](tools/tune_grid.sh): step 1 (TRAIN grid and selection rule).
- Engine: opt-in `isosyll transcribe --blank-penalty F`, byte-identical to v6.1.0 when absent.
