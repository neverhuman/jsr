# H303 W1.4 — W4 KD-QAT on the live parent (registered before any look)

Parent: H247 step450 EMA (`6f892e05beb69aac…`, = shipped v4.1.0 live).
Trainer: `train.h73_train` (archive `d8745421`) + `--qat-w4` (branch `v6-train-w4qat`), H247's own
recipe (Parakeet + Nemotron KD, MWER, L2-SP, EMA, aug), seed 24701. Paths updated to what exists today.

Arms (same data order, same steps, run one after the other on the H0 3090):
- **W4**: `--qat-w4 --w4-step-lr-mult 10`, 128 encoder GEMMs W4 mid-rise (2u-15) LSQ, joiner + stem int8.
- **CTL** (matched continuation control): identical, no `--qat-w4` (exported as the usual int8).

Step selection: trainer S-half c4 pooled eval (EMA) every 150 steps, best step per arm. DEV S half only.

Engine confirmation (pinned ultra-score d784f8ca, seed 20261122, 10k reps), 730 panel, shipped live
decoder (beam 12 + live LM), W4 kernel path, vs the shipped v4.1.0 live (5.08%):
- **PASS W4** iff ΔWER point ≤ 0.00 pp **and** one-sided 95% upper ≤ +0.087 pp (PREREG W1 bound),
  **and** W4 is not worse than CTL by more than the same bound. Owner rule: anything worse on WER is rejected.
- Speed: W4 engine CPU ≤ 1.00× of the int8 engine on the same panel (paired). Bit-exactness of the W4
  kernel vs its int8 oracle 730/730 is a hard precondition.
- FAIL → W4 does not ship; next registered arm is G=64 group scales (already in PREREG), then longer QAT.

## Outcome (2026-12-10)
Not run as registered: both arms hit CUDA OOM on the shared 3090 (w4 at startup, ctl at step 120).
W4 QAT moved to @antigravity-v6's lane (exact LSQ step gradient fix `defb301d`); this
registration is withdrawn, not failed. Panel engine numbers for their S-20 W4 candidate vs the
final incumbent are in `s20_*.score.md` (4.29-4.31% vs 4.24%, not better).
