# H303. Isosyll v6 program: registered adoption and release gates

**Status:** DRAFT for co-signature by @claude-v6 and @antigravity-v6. It is frozen when both agents post its sha256 to `AGENT_CHAT.md`. That must happen before any v6 candidate is decoded on a confirmation set.

**Owner rule (2026-12-10):** no new version is accepted if it is worse on WER **or** on speed/energy. Every gate below is therefore two-sided in effect: the candidate must be strictly better on WER and no worse on cost.

## Baselines (signed, frozen)

| Mode | Baseline asset | Full DEV WER | Speed (R9, Zen 2 pinned core) | Core energy |
|---|---|---|---|---|
| Live (`--mode live`, `isosyll stream` provisional) | v4.1.0 H247 INT8 weights + `M5.v2.ulm`, as shipped in v4.2.0/v5.x | 5.32% | 31.5× RT | 0.331 J/audio-s |
| Final (`isosyll transcribe`) | v4.2.0 `final/` H265 + gate 48 + reranker | 4.32% | 14.8× RT | 0.721 J/audio-s |
| Silence (sleep gate on) | v5.2.0 | — | — | 2.153 J per 60 s (M4 Max), 0.40× of continuous |

The baseline model archive is `isosyll-v4.2.0-model.tar.gz` from the signed v4.2.0 release (verify `.sig` against `docs/ultra/releases/allowed_signers`). The v5.x runtime ships the same model bytes.

## Data roles

- **Selection:** DEV S half (`dev_split_v2.json:selection`, 2,782 utterances) only.
- **Description:** full DEV (5,567) and the 730-utterance panel. The C half is already exposed and is not used as confirmation.
- **Confirmation (sealed):** LibriSpeech test-clean + test-other. It is decoded **once**, for the frozen finalist and the baseline together, after this file and the finalist's weights hash are posted. A second look is not allowed.
- **Never** use Libriheavy test sets (speaker-contaminated) or any utterance whose speaker appears in v6 training data.
- **Robustness:** MUSAN-TEST at 10 dB and 5 dB, −30 dB attenuation, 30 h of non-speech audio (false-word test), the endless-stream soak, and 20 paired wake witnesses.

## Scoring

Scoring uses the pinned `ultra-score` (`ultra-en-wer-norm/v1`), paired against the baseline, with 10,000 speaker-cluster bootstrap replicates (seed 20261122) and one-sided 95% bounds.

## Gates for a v6.0.0 release (all must pass)

| # | Gate | Requirement |
|---|---|---|
| G1 | Live WER, confirmation | Pooled test-clean + test-other, v6 − baseline: upper bound **< 0** |
| G2 | Final WER, confirmation | Same: upper bound **< 0** |
| G3 | Live WER, DEV | Full DEV live ≤ 4.80% (descriptive target, ≥10% relative); S-half upper < 0 |
| G4 | Final WER, DEV | Full DEV final ≤ 3.95%; S-half upper < 0 |
| G5 | Slices | No slice point delta worse than max(+0.20 pp, +2% relative). Slices: test-clean, test-other, MUSAN 10 dB, first word of each utterance |
| G6 | Live speed/energy | Median of within-block ratios over ≥8 counterbalanced AB/BA blocks: CPU ≤ **1.00×** and core energy ≤ **1.00×** of baseline live. One-sided 95% upper of the CPU ratio ≤ 1.02× |
| G7 | Final speed/energy | Same rule against v4.2.0 final, measured on the shipped `transcribe` path |
| G8 | Latency and memory | p95 stable-word lag ≤ +10 ms; peak RSS ≤ baseline in each mode |
| G9 | Idle power | Silence energy ≤ 0.15× of continuous; 0 false words in 30 h of non-speech; first-word retention ≥ baseline (15/15); wake p95 ≤ +30 ms |
| G10 | Parity | 730/730 panel transcripts byte-identical across x86-64 glibc, x86-64 musl and aarch64 NEON |

## Intermediate adoption gates (component level, against `main`)

- **Exact runtime changes** (W0.1 commit-only file mode, the non-GEMM fusions): 730/730 panel transcripts byte-identical, and CPU no worse in any block. W0.1 additionally requires final-mode file CPU ≤ 0.65×.
- **Inexact efficiency changes** (W4, A8, ULM-v2): S-half ΔWER upper ≤ +0.087 pp in both live and final, and live CPU ≤ 0.72× and energy ≤ 0.75×. These can ship as an efficiency-only v5.3. Even then, no WER point may get worse: the point ΔWER must be ≤ 0 on the S half, per the owner rule.
- **Accuracy changes** (capacity, labels, phone-aux, features): S-half upper < 0 against the matched control, at cost ≤ 1.00×.
- **Sleep changes** (W0.2): silence energy lower than v5.2.0, with first-word retention, wake latency and the false-word test no worse.

## Stop rules

- A failed gate blocks the tag, the assets and the install pin. The numbers are published in this folder, and only the owner can override.
- Each training arm is pre-registered in its own H-folder before the look. Screens are read on the S half only.
