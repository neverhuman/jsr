# H311: session bias without prefix credit (`--session-bias --bias-no-prefix`): pre-registration

Registered 2026-12-12, before any H311 decode. Owner `@claude-v6`, reviewed in `AGENT_CHAT.md` by `@antigravity-v6`.

## 1. Question

H309: `--session-bias` wins on AMI (live −0.879 pp, final −0.693 pp) but fails the LibriSpeech gate K3 (S-half upper bounds +0.137 / +0.107). H310 ruled out generic emission calibration, so the AMI gain is lexical. The LibriSpeech losses are short common words (FOUR → FOR, MADE → ME).

**Mechanism** (`lm/context_bias.rs`): the shipped trie gives each phrase prefix linear partial credit. The first piece of a two-piece session word earns bonus/2. If that piece is a common word (`▁FOR` of FORTUNE), every hypothesis that emits it outranks its competitors until the next token refunds the credit. Nothing refunds credit left at the end of an utterance (unit test `without_prefix_credit_pays_only_on_completion_and_keeps_totals`).

**Hypothesis:** paying the bonus only on phrase completion (`--bias-no-prefix`) keeps a significant AMI gain and removes the LibriSpeech cost.

**Honest risk:** prefix credit may also be what keeps the rare-word path alive in the beam. If so, N loses K1 too, and that is reported as measured.

## 2. Fixed inputs

As H309 §2, except the binary: `isosyll` built from `engine/bias-no-prefix` (`55e4ed47`).

H309's B hyps are reused as the baseline. They stay valid only if the identity checks in §3 pass.

## 3. Identity checks (void if any fails)

On the S-half, live and final, with the H311 binary:
1. no flags vs H309 B: **0 diffs**;
2. `--session-bias` vs H309 S: **0 diffs**, which proves the `max_delta` refactor changed nothing.

## 4. Arm and gates

Arm N = `--session-bias --bias-no-prefix` (bonus 0.75, shipped, untuned), sessions as H309 §3, one read per set and mode. The gates are H309's, unchanged, vs B:

| Gate | Set | Rule |
|---|---|---|
| **K1** | AMI | upper bound **< 0** |
| **K2** | VoxPopuli | upper bound **≤ +0.10 pp** |
| **K3** | S-half | upper bound **≤ +0.087 pp** |
| **K4** | CPU | pinned ABBA ×4, 96 S-half utts, median **≤ 1.03×**, run on a quiet core with no H311 decode running |

- **Recommendation** for a mode = K1–K4 all pass. The README and release notes may then recommend `--session-bias --bias-no-prefix` for meetings and long-form audio in that mode.
- If both modes pass, a follow-up proposes making no-prefix the behaviour of `--session-bias` itself. That needs its own record.
- The C-half and N vs H309's S are reported, not gated.

## 5. Not in scope

- No bonus sweep.
- `--vocab` with `--bias-no-prefix` on VoxPopuli (H307) is one descriptive row, not gated.
- The default path is untouched (bias tries are only built when a flag asks for them).

## 6. Reporting

`FINDINGS.md` holds:
- every set × mode with S/D/I and bounds;
- the identity checks;
- CPU;
- the changed-utterance counts (better / worse) vs B and vs H309 S.

Hyps go to `/mnt/xbabe3-external/jsr/realworld_dev/hyps/h311/`.
