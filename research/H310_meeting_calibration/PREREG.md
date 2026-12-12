# H310: meeting-audio emission calibration (`--blank-penalty`), tuned on TRAIN only: pre-registration

Registered 2026-12-12, before any H310 decode. Owner `@claude-v6`, reviewed by `@antigravity-v6` in `AGENT_CHAT.md`.

## 1. Why

H309 found that `--session-bias` wins on AMI (live −0.879 pp) but fails on LibriSpeech. In every set it **cut deletions and added insertions** (AMI live: D −1,605, I +390). AMI's errors are 53% deletions.

The decoder's emission constants are compile-time and were tuned on LibriSpeech (`crates/isosyll/src/decode.rs`):
- live blank penalty 0.24 (H252);
- final token bonus 0.0.

**Hypothesis:** a larger opt-in blank penalty, chosen on TRAIN audio only, wins on AMI meetings by itself. This is H309's missing memory-free control. If it holds, the AMI gain is a calibration for meeting audio, not session memory, and it can ship as a documented opt-in setting for meetings.

## 2. Fixed inputs

| Input | Pin |
|---|---|
| Binary | `isosyll` from this PR (`--blank-penalty`), byte-identical to v6.1.0 with the flag absent or at the shipped value (S-half 2,782/2,782, live and final, 0 diffs) |
| Model | v6.1.0 (`168264f4…`) |
| Tuning data (TRAIN) | H308 speaker-disjoint holdouts (`/mnt/xbabe3-external/jsr/h308/holdout_wavs/`): `ami_train` 300 utts / 2,633 words (`3adfd055…`), `voxpopuli_train` 310 / 6,454 (`c30a3941…`), `ls_train_other` 300 / 9,730 (`c76922c1…`) |
| Gate data (DEV, one read) | Same files as H309: realworld_dev AMI (`8d74cefb…`), VoxPopuli (`2ecbdb44…`), LibriSpeech S-half (`3739b9a2…`); C-half descriptive |
| Scorer | `ultra-score`, seed 20260101, one-sided α 0.05, whisper-normalised for realworld; H304 empty-reference rule |

## 3. Step 1: select on TRAIN (no DEV)

Grid, per mode, decoded once on all three holdouts with H308's `eval_train_holdout.py`:
- live: `{0.24 (shipped), 0.50, 0.75, 1.00, 1.50}`;
- final: `{0.0 (shipped), 0.25, 0.50, 0.75, 1.00}`.

**Rule:** among values whose holdout WER (against the shipped value in that mode) has
- `ls_train_other` ≤ shipped + 0.10 pp, **and**
- `voxpopuli_train` ≤ shipped + 0.10 pp,

pick the one with the lowest `ami_train` WER. It must beat the shipped value on `ami_train` by ≥ 3% relative. Otherwise that mode stops here (a null, reported).

At most one value per mode goes on to DEV. The whole grid table is published.

## 4. Step 2: one DEV read per selected mode

Arm C = `--blank-penalty <selected>` vs B = defaults, decoded per H309 §3. H309's B hyps are reused: same binary behaviour, 0 diffs proven.

| Gate | Set | Rule |
|---|---|---|
| **M1** | AMI | Δ upper bound **< 0** |
| **M2** | VoxPopuli | upper bound **≤ +0.10 pp** |
| **M3** | S-half | upper bound **≤ +0.087 pp** |
| **M4** | CPU | pinned ABBA ×4, `tools/cpu_screen.py` method, per-file, median **≤ 1.03×** |

Recommendation tiers, decided now:
- **Recommended for meeting audio** (README / release notes, "meetings: add `--blank-penalty X`"): M1, M2 and M4 pass. M3 is reported. A LibriSpeech cost is acceptable for an opt-in that is documented as meeting-only, and must be stated.
- **Safe as a general setting:** M1–M4 all pass. This tier alone could justify proposing a default change, and that would need its own release gates (G1–G5) and owner sign-off.
- **No recommendation:** M1 or M2 fails.

## 5. Comparison with H309 (descriptive)

On AMI, C vs H309's S. If C ≥ S, the H309 AMI gain is mostly emission calibration. A prefix-free session bias, measured on top of C, then needs its own wave, H311.

## 6. Reporting

`FINDINGS.md` holds:
- the grid table;
- the selected value, or the null;
- the gate table with S/D/I;
- CPU;
- the C vs S comparison.

Hyps go to `/mnt/xbabe3-external/jsr/realworld_dev/hyps/h310/`. No sealed set is read. The default path is not changed by H310.
