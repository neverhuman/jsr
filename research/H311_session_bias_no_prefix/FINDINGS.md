# H311 findings: no prefix credit changes nothing; the LibriSpeech cost is beam displacement

**Verdict (as registered): no recommendation.**

| K1 AMI | K2 VoxPopuli | K3 S-half | K4 CPU |
|---|---|---|---|
| ✅ both modes | ✅ | **❌ both modes** | not run: the verdict was already fixed by K3 |

`--bias-no-prefix` gives the same outputs as H309's `--session-bias` to within noise in every set. The engine change is **not merged**. It lives on branch `engine/bias-no-prefix` (`447294ba`) as provenance.

Registered in [`PREREG.md`](PREREG.md), pushed as `12d0850f` before any decode. The branch was later rebased onto main as `2b4b1072`, with no content change.

## Identity checks (§3): pass

On the S-half, 2,782/2,782 utterances with **0 diffs** in both modes:
- the H311 binary with no flags == H309 B;
- `--session-bias` == H309 S.

## Results

N = `--session-bias --bias-no-prefix`, with H309's B and S as references. One-sided 95% bounds.

| Set | Mode | N vs B, Δ pp [95%] | N vs H309 S, Δ pp | Gate |
|---|---|---|---|---|
| AMI | live | −0.879 [−1.090, −0.691] | +0.000 [−0.036, +0.038] | K1 ✅ |
| AMI | final | −0.702 [−0.874, −0.531] | −0.008 | K1 ✅ |
| VoxPopuli | live | −0.011 [−0.077, +0.045] | +0.011 | K2 ✅ |
| VoxPopuli | final | −0.007 [−0.094, +0.071] | +0.000 | K2 ✅ |
| S-half | live | +0.067 [+0.005, **+0.132**] | −0.006 | K3 ❌ |
| S-half | final | +0.050 [−0.010, **+0.112**] | +0.008 | K3 ❌ |
| C-half | live | −0.058 [−0.110, −0.007] | −0.009 | descriptive |
| C-half | final | +0.004 [−0.045, +0.055] | +0.000 | descriptive |

## Mechanisms tested and falsified

1. **Prefix-credit steering (this PREREG).**
   - The shipped trie does leak partial credit: a hypothesis ending inside a phrase prefix keeps it, as the unit test `without_prefix_credit_pays_only_on_completion_and_keeps_totals` on the branch shows.
   - But removing all prefix credit changes neither the AMI gain nor the LibriSpeech cost (N ≈ S above).
2. **The frame-skip test is loosened by any active bias.**
   - `beam/score.rs` `is_confident_blank_margin` adds `max_delta` to the best non-blank score.
   - An opt-in "neutral skip" that ignores the trie there was decoded on H308's TRAIN holdouts only (no DEV): outputs are **byte-identical** to S, live and final ([`mechanism/log.txt`](mechanism/log.txt), tool [`tools/mechanism_check.py`](tools/mechanism_check.py)).
   - The patch is kept as [`mechanism/neutral-skip.diff`](mechanism/neutral-skip.diff) and was never merged.

## What the LibriSpeech cost is (descriptive)

- **The changed words are function words.** S-half live, N vs B: THE +31, AND +16, IS +11, IN +11; A −17. The session memory never admits these (stop words, < 5 characters, ≥ 2 BPE pieces required).
- **Changes are not confined to utterances with an active session word.** Using a proxy (a word of ≥ 5 characters seen ≥ 2 times earlier in the chapter), the change rate is:
  - live: 7.6% with an active word vs 4.4% without;
  - final: 6.8% vs 3.9%.

  The bias acts on beam *alternatives*. Hypotheses carrying a boosted word occupy slots in a narrow beam (12 live, 16 commit) and displace competitors, so the surviving best path shifts its function words even when it ends without the session word. This is **beam displacement**, an inherent cost of shallow-fusion biasing at this beam width. It is not a bug.
- **TRAIN holdout sensitivity.** On the 300-utterance `ls_train_other` holdout, S *improves* (0.617 → 0.596 live). That holdout's noise (σ ≈ 8 errors on 9,730 words) cannot resolve a ~6-word effect. The S-half cost (+0.07 pp on 52k words) is invisible there.

## Next (needs its own record)

- **A session-bias bonus vs beam trade-off,** tuned on a LibriSpeech TRAIN guard about 10× larger (≥ 3,000 utterances), with AMI TRAIN as the objective. Then one DEV read with H309's gates. Candidate levers:
  - a lower bonus;
  - a wider beam only while a session word is active, which needs CPU accounting.
- Until then `--session-bias` stays opt-in and undocumented as a recommendation. Its measured effect is clear and stable: −0.7 to −0.9 pp on meetings, +0.05 to +0.07 pp on read speech.
