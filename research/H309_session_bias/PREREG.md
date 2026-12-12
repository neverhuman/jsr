# H309: session lexical memory (`--session-bias`) on whole meetings, chapters and sessions: pre-registration

Registered 2026-12-12, before any H309 decode. Owner: `@claude-v6`. Reviewed in `AGENT_CHAT.md` by `@antigravity-v6`.

## 1. Question

v6.1.0 ships two opt-in context-biasing flags (#211, H307):
- `--vocab FILE`, a fixed phrase list;
- `--session-bias`, which gives a log-prob bonus (default 0.75) to words already committed earlier in the same
  invocation.

H307 measured `--vocab` on VoxPopuli only (−0.107 pp, UCB −0.058) and never measured `--session-bias` on real
sessions. H302 found that 193 of 303 rare-word misses never reach the 48-best, so rescoring cannot recover them and
only context can. A meeting repeats its names, products and jargon, and an audiobook chapter repeats its character
names.

**Hypothesis:** decoding each meeting, chapter or parliamentary session in time order in **one** invocation with
`--session-bias` lowers AMI WER. It does this without regressing LibriSpeech or VoxPopuli, and costs no more than
3% CPU, which is plan W4's live budget.

No model, engine or default-path change is involved. The result decides one thing: whether the README and release
notes may recommend `--session-bias` for meetings or long-form audio, and with what numbers.

## 2. Fixed inputs

| Input | Pin |
|---|---|
| Binary | v6.1.0 `isosyll` x86_64 glibc, sha256 `75f0011976242b1b…` (from the signed release) |
| Model | v6.1.0 model tarball `168264f4…`, byte-identical to v6.0.0 |
| AMI | `realworld_dev/ami/refs.jsonl` `8d74cefb…`: 12,207 utts, 18 meetings (DATA.lock: approved for selection and gating) |
| VoxPopuli | `realworld_dev/voxpopuli/refs.jsonl` `2ecbdb44…`: 1,753 utts |
| LibriSpeech S-half | `wer-push/shared/s_half/refs.jsonl` `3739b9a2…`: 2,782 utts, selection half |
| LibriSpeech C-half | `rel41/c_half/refs.jsonl` `da30b456…`: description only |
| Scorer | `ultra-score` (`ultra-en-wer-norm/v1`, 10,000 speaker-clustered replicates). realworld uses pinned `whisper_normalizer 1.0.1` refs (`ref_whisper`), as in H306. |

## 3. Sessions and order (fixed by rule, not by looking)

- **AMI:** session = `session` (meeting id). Order = start time parsed from the uid
  (`AMI_<meeting>_H00_<speaker>_<start>_<end>`), all headsets interleaved, ties broken by uid. This is how a single
  laptop would hear the meeting.
- **VoxPopuli:** session = `session`. Order = uid.
- **LibriSpeech:** session = `<speaker>-<chapter>` from the uid. Order = utterance index.
- **Scoring rows:** realworld sets follow H304's leaderboard rule. An utterance whose normalised reference is empty
  (pure filler) is still decoded in its session, because the model hears it, but it is not scored. That leaves
  12,207 AMI and 1,753 VoxPopuli rows, the same rows as H306.
- **One `isosyll transcribe` process per session**, with the files in that order. The baseline is decoded the same
  way without the flag. Default decoding is per-file independent, so grouping must not change it; the baseline is
  checked for **0 diffs** against per-file decoding, or the run is void.

## 4. Arms: one scored read each, no sweeps

| Arm | Flags | Sets |
|---|---|---|
| **B** (baseline) | defaults | AMI, VoxPopuli, S-half, C-half; live and final |
| **S** (session) | `--session-bias` (bonus 0.75, the shipped default; **not tuned**) | the same |

No other bonus, no `--vocab` combination and no re-runs with changed ordering. A follow-up needs a new dated
amendment, registered *before* it is decoded.

## 5. Gates (per mode, S vs B, paired)

| Gate | Set | Rule |
|---|---|---|
| **K1 (meetings win)** | AMI | Δ macro WER one-sided 95% upper bound **< 0** |
| **K2 (VoxPopuli no harm)** | VoxPopuli | upper bound **≤ +0.10 pp** |
| **K3 (LibriSpeech no harm)** | S-half | upper bound **≤ +0.087 pp** (the qualify bar) |
| **K4 (cost)** | S-half, first 96 utts by uid, sessioned as in §3 | pinned single-core ABBA ×4 CPU median **≤ 1.03×** (the `qualify --pin-core` method, opt-in budget) |

- **Recommendation** for a mode = K1–K4 all pass. The C-half is reported, never gated.
- A failing gate is published as measured, and the flag stays opt-in either way.
- The default path is untouched, so no release gate (G1–G5) is involved.

## 6. Reporting

`FINDINGS.md` reports every arm × set × mode with S/D/I, bounds and the CPU screen, plus the number of sessions and
the median session length. Hyps go to `/mnt/xbabe3-external/jsr/realworld_dev/hyps/h309/`, and only score reports
and receipts are committed. No sealed O15 or LibriSpeech test set is read.
