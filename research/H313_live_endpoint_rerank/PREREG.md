# H313: live end-of-utterance n-best reranking (H261 content reranker on the live beam): pre-registration

Registered 2026-12-12, before any H313 scored decode. Owner: `@claude-v6`. Reviewed in `AGENT_CHAT.md` by `@antigravity-v6`.

## 1. Question and budget

The owner ruled on 2026-12-12: "We can give up 20% of our power for better WER." A candidate may now cost up to
**1.20×** the latest release's energy, provided its WER gain is real and nothing regresses.

The cross-folder survey ranked one shelved candidate far ahead of the others: H305/H318's **endpoint H261 reranking
of the live c4 B12 n-best**.
- H318 measured −0.356 pp macro [−0.420, −0.291] on DEV S against the 27M-pair live terminal.
- Its cost was +2.9% process CPU on ARM.
- It never shipped, for two reasons: the old ≤1.00× energy rule, and the live wiring was never built. The shipped
  `isosyll --mode live` has no terminal rescoring at all. It prints the beam top-1.

The final pass already ships every file the reranker needs:
- `lm/t2.utfr` (sha256 `2bce52ea…`);
- `lm/final.ulm` (`72a621c2…`);
- `final/content-lexicon.json` (`1a65bf86…`).

These are byte-identical to H318's inputs. The only new file is the live-TRAIN weight fit
[`fitLive_s375.json`](fitLive_s375.json) (sha256 `5a36e403c31e…`, identical to H305 `fitLive.json`). It was fit on
9,196 MLS-en TRAIN utterances, with frozen skip 3.75.

**Hypothesis:** `isosyll transcribe --mode live --live-rerank fitLive_s375.json` lowers live WER on LibriSpeech DEV
S-half and does not regress real-world AMI or VoxPopuli. It costs at most 1.20× energy.

## 2. Implementation (fixed before scoring)

Branch `research/h313-live-rerank`, binary `isosyll.h313` sha256 `3f77bca963a548ce…`
(`/mnt/xbabe3-external/jsr/h313/`).

- **New opt-in flag `--live-rerank FILE`.** It is live mode only and is rejected together with `--session-bias`.
  Without it the live path is unchanged.
- **[`crates/isosyll/src/live_rerank.rs`](../../crates/isosyll/src/live_rerank.rs):**
  1. At the end of each file, the live beam's hypotheses are sorted by fused beam score.
  2. The engine's `CommitContentReranker::score_batch` computes the frozen features (t2 L2R, `final.ulm` M5,
     lexicon content features) and applies the fit's top-1−top-2 skip routing.
  3. Identical word sequences are merged by `logaddexp` (`aggregate_duplicate_hyps`), and the best group wins.
  This is the H286/H305 `rerank_x.agg` rule.
- **Pre-scoring checks, run on 40 S-half files.** Transcripts only; no WER was computed or looked at.
  - Without the flag, output is byte-identical to the signed v6.1.0 binary.
  - With the flag, output equals H305's offline replay (`curveLive/q100`) on 40/40 files, while the baseline
    differs on 8.

## 3. Fixed inputs

| Input | Pin |
|---|---|
| Model | v6.1.0 model (byte-identical to v6.0.0), `release-dl/v600-install/share/isosyll/model` |
| LibriSpeech S-half | `wer-push/shared/s_half/refs.jsonl` `3739b9a2…`: 2,782 utts, **selection half** |
| LibriSpeech C-half | `rel41/c_half/refs.jsonl` `da30b456…`: description only |
| AMI dev | `realworld_dev/ami/refs.jsonl` `8d74cefb…`: 12,207 scored utts (DATA.lock: approved for selection and gating) |
| VoxPopuli dev | `realworld_dev/voxpopuli/refs.jsonl` `2ecbdb44…`: 1,753 scored utts |
| Scorer | `ultra-score`, 10,000 speaker-clustered replicates, seed 20260101. realworld uses pinned `whisper_normalizer 1.0.1` `ref_whisper` refs and H304's empty-reference rule. |
| Runner | [`tools/run_sessions.py`](tools/run_sessions.py): H309's runner plus an `--extra` flag pass-through. Decoding is per-file independent. |

## 4. Arms (live mode only, one scored read each)

| Arm | Flags |
|---|---|
| **B** | `isosyll.h313 transcribe --mode live` (defaults) |
| **R** | the same, plus `--live-rerank fitLive_s375.json` |

- No other fit, skip threshold, beam or LM is scored.
- H330's B16 / margin-6 add-on (a further −0.09 pp, about +7% CPU in total) is a **separate later wave**. It would
  need its own amendment, registered before decoding.

**Void checks.** If either check fails, the run is void:
- AMI and VoxPopuli: B must equal the stored per-file v6.0.0 live hyps (`realworld_dev/hyps/v600/*.live.whisper.jsonl`)
  with **0 diffs**.
- S-half and C-half: B must equal H309's live B hyps with 0 diffs.

## 5. Gates (R vs B, paired)

| Gate | Set | Rule |
|---|---|---|
| **K1 (real gain)** | S-half | Δ macro WER one-sided 95% upper bound **< 0** |
| **K2 (meetings no harm)** | AMI | upper bound **≤ +0.10 pp** |
| **K3 (VoxPopuli no harm)** | VoxPopuli | upper bound **≤ +0.10 pp** |
| **K4 (CPU screen)** | S-half, first 150 files by uid | pinned single-core decode CPU (H312 method: `wait4`, load-only CPU subtracted, ABBA × 3, median) **≤ 1.10×** |
| **K5 (energy, release gate)** | R-protocol panels | x86 xbabe0 8-block core-MSR median **≤ 1.20×**, and M3 Ultra campaign median **≤ 1.20×** vs v6.1.0 live |

- The C-half is reported, never gated.
- **Reported, not gated:**
  - the fraction of files routed;
  - load-time CPU and peak RSS. `final.ulm` adds about 330 MB to live mode, which the release notes must state.
  - the added end-of-utterance CPU per routed file.
- **Order:** K1–K4 are decided first. K5 runs only if they all pass, and its campaigns get their own run logs under
  this folder.
- **Outcomes:**
  - All of K1–K5 pass: R is a v6.2.0 candidate for the live default. The default flip is a separate PR, with the
    owner's sign-off and the release gates.
  - Any gate fails: it is published as measured, and the flag stays opt-in research.

## 6. Reporting

`FINDINGS.md` reports:
- every set with S/D/I, bounds, routed fraction and the K4 screen;
- examples of changed transcripts.

Hyps go to `/mnt/xbabe3-external/jsr/realworld_dev/hyps/h313/`. Only score reports and receipts are committed.

No sealed O15 or LibriSpeech test set is read.

## Amendment 1 (2026-12-12, registered before any decode of these arms): reranking on the H308 `a2_ls80` live model

**Why:** H308 `h308_live_a2_ls80` step 2,000 (`weights.int8.safetensors` sha256 `d8a9107e…`) passed its own G1/G2 on
realworld dev. Gemini's records: AMI −6.133 pp, VoxPopuli −1.340 pp. Its G3/G4 qualify run is in progress. If it qualifies,
the best v6.2.0 is that model **plus** this reranker. `fitLive_s375.json` was fit on H247 n-best lists, so it must be shown to transfer.
This amendment fixes the test before any such decode.

**Precondition:** H308 `a2_ls80` step 2,000 passes its registered qualify gates (G3 S-half, G4-pre CPU). If it does not, this
amendment is void and nothing below is decoded.

**Arms (live mode, same binary `isosyll.h313`, same runner and sets as §3):**

| Arm | Bundle | Flags |
|---|---|---|
| **A** | the qualify candidate bundle (`h308/bundles/a2_ls80_s2000`: shipped model with the five live files replaced) | defaults |
| **AR** | the same | `--live-rerank fitLive_s375.json` (unchanged fit, no refit, no sweeps) |

**Gates (AR vs A, paired), as §5:**
- **K1′:** S-half upper bound **< 0**.
- **K2′ / K3′:** AMI and VoxPopuli upper bound **≤ +0.10 pp**.
- **Reported:** AR vs the shipped v6.1.0 live (H313 arm B) on every set, which is the release headline. C-half described.
- **K4/K5 (CPU and energy):** carried by the H313 measurements. The reranker's cost does not depend on the acoustic
  weights (same shapes and same n-best size), and H308 measures the model's own cost. The release energy campaign then
  measures the shipped combination as one arm.

**Outcomes:**
- **K1′–K3′ pass:** v6.2.0 ships `a2_ls80` + reranker.
- **Any fail:** v6.2.0 ships the variant that passed all of its own gates, with the result published.
