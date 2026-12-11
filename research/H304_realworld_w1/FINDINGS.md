# H304 W1 findings: v6.0.0 on real-world speech (dev halves)

> **Integrity note and ruling.** AMI-IHM test and VoxPopuli-EN test are `DATA.lock` §O15 sealed sets. H304 read
> their texts directly before any `bench-freeze-v1` tag (logged in `docs/ultra/LOOKS.jsonl`). Ruling (2026-12-11,
> owner-delegated, recorded in `DATA.lock`): the halves scored here are **direction-setting only** and never
> select, tune or gate a model. The unread halves stay sealed. Selection moves to the public AMI and VoxPopuli
> **validation** splits (`PREREG.md` amendment 1).

Pre-registration: [PREREG.md](PREREG.md). Tables: [results/baseline_v600.md](results/baseline_v600.md),
[results/anatomy_v600.md](results/anatomy_v600.md). Decoded with the released v6.0.0 `isosyll` and model
(MANIFEST `23853096d190`) through `tools.qualify.decode`. Primary WER uses the Open ASR Leaderboard
normaliser. The test halves were not read.

## Selection baseline: clean validation sets (the numbers future models must not regress)
[results/baseline_v600_dev.md](results/baseline_v600_dev.md), [results/anatomy_v600_dev.md](results/anatomy_v600_dev.md);
public AMI IHM validation and VoxPopuli EN validation (`PREREG.md` amendment 1):

| clean dev | utterances | speakers | final WER | live WER | live − final (one-sided 95%) |
|---|---:|---:|---:|---:|---|
| AMI IHM validation | 13,098 (8.9 h) | 21 | **40.18%** | **44.81%** | +4.62 [+3.95, +5.39] pp |
| VoxPopuli EN validation | 1,753 (5.0 h) | 71 | **17.63%** | **20.80%** | +3.18 [+2.93, +3.45] pp |

The anatomy below (from the direction-only halves) holds on these sets:
- AMI references contain "yeah" 2,996 times; v6.0.0 final writes it 36 times.
- Clips under 2 s cause 31% (final) and 32% (live) of AMI errors.
- VoxPopuli stays substitution-dominated (10.3 of 17.7 pp).
- 58 VoxPopuli validation rows have an empty `raw_text`; their gold `normalized_text` is used.

## Headline (direction-only O15 halves)

| dev half | utterances | final WER | live WER | live − final (paired, one-sided 95%) |
|---|---:|---:|---:|---|
| AMI headset meetings | 9,867 (6.8 h) | **42.6%** | **47.3%** | +4.74 [+3.99, +5.43] pp |
| VoxPopuli parliament | 889 (2.4 h) | **17.9%** | **21.5%** | +3.57 [+3.25, +3.90] pp (session clusters) |

LibriSpeech full DEV is 4.32% (final) and 5.32% (live). Real-world WER is **4-10x** higher. That gap, not
another 0.1 pp on audiobooks, is where the remaining value is. This confirms the plan's Wave 3/4 bet.

## Where the errors are (ranked by WER points they cost)

1. **Conversational vocabulary absent from read-book training (AMI, about a third of all errors).**
   - Clips under 2 s (backchannels: "Yeah.", "Okay.", "Right, yeah.") are 18% of reference words and 30% of
     errors (final 68.7% WER, 42.6 pp of it deletions).
   - The model almost never writes YEAH: about 25 hypotheses against more than 2,000 in the references. It
     writes YES, a mangled word, or nothing. "yeah" alone is ~2.4 pp of deletions plus hundreds of
     substitutions (`yeah→yes`, `yeah→ha/eh/here/yet`).
   - It writes "O K" for okay (91 times; `okay→k`, `okay→0` after normalisation) and "HA" for laughter
     (636 insertions).
   - **Lever:** conversational, modern-orthography training data. Lexicon or decoder tricks can't produce
     a word the acoustic model never learned.
2. **Deletions dominate AMI** (final: 21.0 of 42.6 pp; live: 26.5 of 47.3 pp). Live outputs nothing on 3,749
   of 5,770 short clips (final: 2,662). On 1,100 of them final has words and live has none, though the final
   words are often wrong ("WALTZ", "NO").
   - **Checked, mostly not a streaming bug:** 300 sub-2 s clips where live was empty, re-decoded with 0.8 s of
     trailing silence. Output appeared on 30 and shared a reference word on 7. The clips are "yeah", "okay",
     "so": the model does not know the words (lever 1). The end-of-stream effect is about 10% of these clips,
     and it does not arise in the always-on product, where audio continues after an utterance.
3. **Accent / non-native speakers.** Per-speaker WER runs from 28% to 61%. The two worst speakers (MEE071,
   FEO070, EN2002 series) are at 61% versus 28-33% for the best.
   - **Lever:** accent-diverse training data.
4. **Domain vocabulary and acronyms (VoxPopuli, substitution-dominated: 10.8 of 17.9 pp).** "EU" becomes
   `ewe`, `you`, `year` (71 references). Names, institutions.
   - **Lever:** W4 session / user vocabulary biasing.
5. **LibriSpeech orthography.** "to day", "to morrow" (16 + 9 on VoxPopuli). LibriSpeech's own references
   use the split form (selection half: "TO DAY" 13, "TODAY" 2), so a fix trades LibriSpeech score for
   real-world score. About 0.1 pp; not a lever on its own. It should follow from (1), not from rules.

## Always-on note: phantom output
On 838 AMI filler-only clips ("Hmm.", "Uh."), excluded from WER, final emits words on 116 (153 words) and
live on 28 (47 words). Live is the quieter streaming mode, which suits always-on.

## Not measured here
Decode CPU in `baseline_v600.md` was taken on a shared, overloaded host (load ~110), niced. It is not a
speed or energy result. Live measured 1.2-1.4 CPU-s per audio-s on both sets (VoxPopuli clips average about
10 s), far above the R8 pinned-core figure; see the follow-up below.

## Follow-up: decode cost on real-world audio (clean control)
On H0, pinned to an idle core (CPU 7, sibling 71 idle), 40 clips per set in one `isosyll transcribe` process:

| mode | LibriSpeech S half (231.8 s audio) | VoxPopuli dev (356.2 s audio) |
|---|---:|---:|
| live | 0.064 CPU-s per audio-s | 0.034 |
| final | 0.042 | 0.042 |

Real-world audio costs no more per audio-second than LibriSpeech. The 1.2-1.4 in `baseline_v600.md` is an
artefact of 48 parallel decodes on a host at load ~110. CPU proxies from `tools.qualify` are comparable only
between systems decoded under the same load (they are, in a qualify run: baseline and candidate share the
host). Absolute speed and energy come from the R-protocol on xbabe0.
