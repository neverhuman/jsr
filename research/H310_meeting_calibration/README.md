# H310: meeting-audio emission calibration (`--blank-penalty`)

**Status:** `PRE-REGISTERED`. No decode has run yet.

- [`PREREG.md`](PREREG.md): select a blank penalty per mode on H308's TRAIN holdouts, then one DEV read, gates M1–M4.
- [`tools/tune_grid.sh`](tools/tune_grid.sh): step 1 (TRAIN grid and selection rule).
- Engine: opt-in `isosyll transcribe --blank-penalty F`, byte-identical to v6.1.0 when absent.
