# H309 findings: `--session-bias` on time-ordered real sessions

**Verdict (as registered): no recommendation.**

| K1 AMI | K2 VoxPopuli | K3 S-half | K4 CPU |
|---|---|---|---|
| ✅ both modes | ✅ both modes | **❌ both modes** | ✅ both modes |

The flag stays opt-in. README and release notes do not recommend it. The default path, the model and the release gates were never involved.

Registered in [`PREREG.md`](PREREG.md) (merged `f99106aa`) before any decode. One read per arm. v6.1.0 x86_64 glibc `isosyll` (`75f00119…`), v6.0.0/v6.1.0 model (`168264f4…`), `ultra-score` seed 20260101, 10,000 speaker-clustered replicates. The bound is one-sided at α = 0.05 (`crates/ultra-eval/src/bin/ultra_score.rs:10`).

## Results

S = `--session-bias` (shipped bonus 0.75, untuned) vs B = defaults. Each meeting, chapter or session is decoded in time order in one process. Macro WER, S/D/I in brackets.

| Set | Mode | Words | B WER % (S/D/I) | S WER % (S/D/I) | Δ pp | one-sided 95% UB | Gate |
|---|---|---:|---|---|---:|---:|---|
| ami | live | 94,493 | 44.805 (17098/22577/2663) | 43.926 (17482/20972/3053) | -0.879 | -0.673 | K1 ✅ |
| ami | final | 94,493 | 40.181 (16919/17644/3405) | 39.488 (17359/16102/3852) | -0.693 | -0.542 | K1 ✅ |
| voxpopuli | live | 43,892 | 20.801 (5641/1771/1718) | 20.778 (5642/1713/1765) | -0.023 | +0.031 | K2 ✅ |
| voxpopuli | final | 43,892 | 17.625 (4488/1622/1626) | 17.618 (4489/1560/1684) | -0.007 | +0.070 | K2 ✅ |
| s_half | live | 52,196 | 5.598 (2247/317/270) | 5.671 (2277/295/300) | +0.073 | +0.137 | K3 ❌ |
| s_half | final | 52,196 | 4.581 (1821/261/235) | 4.623 (1829/250/259) | +0.042 | +0.107 | K3 ❌ |
| c_half | live | 53,858 | 5.234 (2251/319/243) | 5.185 (2240/286/261) | -0.049 | +0.001 | — |
| c_half | final | 53,858 | 4.210 (1814/217/232) | 4.214 (1811/205/249) | +0.004 | +0.053 | — |

Sessions:
- AMI: 18 meetings, median 731 utterances. Each meeting decodes 13,098 utterances; 12,207 are scored (H304 empty-reference rule).
- VoxPopuli: 1,753 utterances.
- S-half: 90 chapters, median 26 utterances.
- C-half: descriptive, never gated.

**Void check (§3): passes.** Every session-grouped B arm matches per-file decoding with **0 diffs**:
- AMI and VoxPopuli: against the stored v6.0.0 hyps (`realworld_dev/hyps/v600`), refs identical;
- S-half: against the `qualify` per-file cache, 2,782/2,782 in each mode.

So grouping alone changes nothing, and every difference comes from the flag.

### K4: CPU

Pinned single core, `--threads 1`, ABBA × 4, first 96 S-half utterances by uid (4 chapters). Tool: [`tools/cpu_screen.py`](tools/cpu_screen.py).

| Mode | Core | Per-round S/B | Median | Gate ≤ 1.03 |
|---|---:|---|---:|---|
| live | 122 | 0.697, 1.049, 0.848, 1.139 | **0.949** | ✅ |
| final | 124 | 0.852, 0.941, 0.982, 1.067 | **0.962** | ✅ |

**Caveat:** the spread is wide. In every round the first run of the pair was slower: a cold-start effect, with the H309 decodes running on the same host. The median passes as registered, but this screen cannot resolve a cost below about ±10%. A warm, quiet-host rerun would be descriptive only.

## What the flag does (descriptive, not gated)

**1. It mostly shifts deletions into words.** In every set and mode, S has fewer deletions and more insertions than B:

| Set / mode | Deletions | Insertions | Substitutions |
|---|---:|---:|---:|
| AMI live | −1,605 | +390 | +384 |
| VoxPopuli live | −58 | +47 | ≈ 0 |
| S-half live | −22 | +30 | +30 |

AMI is deletion-dominated (22,577 of 42,338 errors in B), so a push toward emitting words pays there. On read speech, which has few deletions, it costs.

**2. LibriSpeech flips are short common words.** Changed utterances, by whether S is better or worse than B on that utterance:

| Set / mode | Changed | S better | S worse |
|---|---:|---:|---:|
| AMI live | 2,050 | 934 | 426 |
| AMI final | 2,269 | 919 | 555 |
| VoxPopuli live | 208 | 74 | 76 |
| VoxPopuli final | 222 | 82 | 91 |
| S-half live | 153 | 50 | 74 |
| S-half final | 139 | 43 | 56 |

S-half examples: FOUR → FOR, ANY → AND THE, MADE → ME.

**3. Why this matters.** The session memory admits only words of ≥ 5 characters with ≥ 2 BPE pieces that are not stop words (`commit/session_bias.rs`), so these flips cannot be direct bonuses.

**Hypothesis, untested:** the `ContextBiasTrie` refunds failed prefixes, so final scores are exact. But a prefix's *potential* still lifts that hypothesis during beam pruning, which can push the correct competitor out of the beam. That would explain both the common-word flips and the extra emitted words.

## Next (H310, needs its own PREREG)

1. **A memory-free control arm:** the same emission push without session words, such as a fixed per-word bonus. This separates "a session memory helps meetings" from "AMI wants fewer deletions". If the control matches S on AMI, the win is a deletion/insertion calibration, which belongs in the model or decoder defaults, not in a session flag.
2. **Prefix-free or capped-potential bias:** credit only on word completion, byte-identical when the flag is off. This should remove the LibriSpeech cost. It may also remove part of the AMI gain, and H310 must not assume otherwise.
3. Bonus values other than 0.75 are new arms and need a new selection read. Nothing here was tuned.

## Files

- `results/<set>.<mode>.S_vs_B.score.json`: ultra-score paired reports.
- `results/k4.<mode>.jsonl`: CPU screen.
- `results/<set>.<mode>.<arm>.meta.json`: session counts.
- `tools/run_all.sh`, `tools/score_all.sh`: the exact drivers.
- Hyps are not committed. They are in `/mnt/xbabe3-external/jsr/realworld_dev/hyps/h309/`.

## Addendum (2026-12-12, after H310)

H310 tested the "memory-free control" proposed in Next (1): a TRAIN-tuned `--blank-penalty` grid. It found **no** AMI gain. Extra emissions there turn deletions into substitutions. So "AMI simply wants fewer deletions" is ruled out, and the session memory is what supplies the correct words.

The descriptive deletion/insertion shift above is still accurate. Its suggested reading ("much of the AMI gain may come from emitting more words in general") is withdrawn. See [`../H310_meeting_calibration/FINDINGS.md`](../H310_meeting_calibration/FINDINGS.md).
