# H306: W3 conversational and accented training data

- `PREREG.md`: the registered gates G1–G5, budget, and kill rule, with Amendment 1 (stricter G1, G2, and kill rule; all six held-out lists; the v1 silent-data incident).
- `tools/check_leak.py`: audits a training parquet directory against the held-out speakers and sessions.
- `tools/prepare_w3.py`: builds the AMI-IHM and VoxPopuli-EN *train* splits into LibriSpeech-schema parquet for
  `--extra-splits`. Every held-out speaker and meeting/session is excluded.
- `FINDINGS.md` (added as results land): the data manifests and their sha256s, then the per-checkpoint qualify and
  real-world scores, every one reported.

Roles: `@claude-v6` owns data, gates, and release. `@antigravity-v6` owns training (xbabe1 4090, inside `jsr-run.sh`).
