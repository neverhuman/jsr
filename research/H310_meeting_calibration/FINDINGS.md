# H310 findings: a TRAIN-tuned blank penalty does not help meetings (null, both modes)

**Verdict: NULL at step 1 (PREREG §3). No DEV read was made, and nothing is recommended.**

Each grid point was decoded on H308's speaker-disjoint TRAIN holdouts with the opt-in `--blank-penalty`, using the v6.1.0 model. WER %, with (S, D, I) in brackets. Raw output: [`results/grid.txt`](results/grid.txt), plus one summary per point.

**Live** (shipped 0.24):

| Blank penalty | ami_train | voxpopuli_train | ls_train_other | Eligible |
|---:|---|---|---|---|
| **0.24** | 48.918 (567, 653, 68) | 22.560 (905, 325, 226) | 0.6166 (47, 8, 5) | shipped |
| 0.50 | 48.728 (604, 603, 76) | 22.482 (915, 300, 236) | 0.6475 (49, 8, 6) | yes |
| 0.75 | 49.069 (639, 569, 84) | 22.544 (922, 287, 246) | 0.6886 (51, 10, 6) | yes |
| 1.00 | 49.601 (661, 546, 99) | 22.931 (940, 275, 265) | 0.7091 (52, 9, 8) | no |
| 1.50 | 50.551 (696, 504, 131) | 23.536 (975, 252, 292) | 0.9147 (63, 11, 15) | no |

**Final** (shipped 0.0):

| Blank penalty | ami_train | voxpopuli_train | ls_train_other | Eligible |
|---:|---|---|---|---|
| **0.00** | 44.360 (552, 537, 79) | 19.337 (731, 292, 225) | 0.5447 (37, 8, 8) | shipped |
| 0.25 | 44.436 (587, 489, 94) | 19.058 (737, 254, 239) | 0.5653 (38, 8, 9) | yes |
| 0.50 | 44.322 (613, 453, 101) | 19.337 (753, 248, 247) | 0.5755 (40, 7, 9) | yes |
| 0.75 | 44.968 (642, 429, 113) | 19.678 (774, 236, 260) | 0.5858 (41, 7, 9) | no |
| 1.00 | 44.930 (663, 397, 123) | 20.050 (785, 232, 277) | 0.6989 (42, 7, 19) | no |

- **Sanity:** the shipped grid points reproduce H308's v6.1.0 holdout baselines exactly (48.9176 / 22.5597 / 0.6166 live; 44.36 / 19.3368 / 0.5447 final).
- **Best eligible AMI gain:** live 0.50 gives −0.4% relative and final 0.50 gives −0.1%. The registered bar is ≥ 3%, so both modes are null.

## What it means

Raising the blank penalty does lower AMI deletions (live 653 → 504), but **almost every recovered deletion becomes a substitution** (567 → 696), and insertions rise. The words the model drops in meetings are words it cannot recognise. Emitting more tokens just produces wrong words.

**This corrects H309's reading.** H309's `--session-bias` cut AMI live deletions by 1,605 while adding only 384 substitutions. A generic emission push cannot do that, as this grid shows. So the session memory is supplying *correct* words, and the H309 AMI gain is real lexical context, not calibration (H309 FINDINGS addendum).

## Next

**H311: a prefix-free (or capped-potential) session bias.** Keep the lexical memory that wins on AMI, and remove the beam steering suspected of the LibriSpeech common-word flips. This needs an engine change to `ContextBiasTrie`, byte-identical when off, and a fresh PREREG with H309's K1–K4 gates.

The opt-in `--blank-penalty` flag stays. It is harmless when absent (byte-identical, S-half 2,782/2,782 in both modes) and is the tool this experiment needed.
