# H304 — W1 real-world benchmark: pre-registration

Registered 2026-12-11, before any system was decoded on these files. Plan: post-v6.0.0 owner-approved plan, Wave 1.

## Data
Open ASR Leaderboard test sets on disk at `/mnt/xbabe3-external/jsr/corpora/ood/open-asr-leaderboard/`:
**AMI** (individual headset mics, 12,643 utterances, 8.68 h) and **VoxPopuli** (English, 1,842 utterances, 4.93 h).
`tools/prepare.py` writes 16-bit PCM WAV (sources are 32-bit float) and `refs.jsonl` under
`/mnt/xbabe3-external/jsr/realworld/<set>/<half>/`.

## Split (fixed rule, applied once)
Half = `dev` if `sha256("H304:" + unit)[0]` is even, else `test`.
- AMI unit = meeting series (the same four people attend sessions a-d), so the split is **speaker-disjoint**.
  dev = EN2002, ES2004, IS1009 (12 speakers); test = TS3003 (4 speakers).
- VoxPopuli unit = plenary session; **session-disjoint**, not speaker-disjoint (MEPs recur).

| half | utterances | hours | refs.jsonl sha256 |
|---|---:|---:|---|
| ami/dev | 9,867 | 6.76 | `c90cbb5d39e68ce3b3f4d5b15b541f8409b5e3976a5edadedca4e1c23bd39c55` |
| ami/test | 2,776 | 1.92 | `e05d05afeb95b9ad4c732d9869fac8e175aa60fdba0d8e9d58de6626c4fb5859` |
| voxpopuli/dev | 889 | 2.38 | `e926b8031dab222610edc76f015abf6a9599dfad327da448cbe8ac8a64f366de` |
| voxpopuli/test | 953 | 2.55 | `167cbace4261ef4e22630c9e4af845421b73fc4adad75c9c69ef45b2b7b608da` |

## Rules
1. **Dev halves only** for description, error anatomy and every later selection (W2-W5). `tools/baseline.py`
   refuses a `test` directory.
2. **Test halves are sealed:** read once per release candidate, by the registered confirm step, never for selection.
   The AMI test half has only 4 speakers; it confirms, it does not generalise.
3. **Primary metric:** pooled WER after `whisper_normalizer.english.EnglishTextNormalizer` (whisper_normalizer 1.0.1,
   `english.py` sha256 `8cbd1fef6ed8b00015917a9e671d1a27b01f4adf0455b5f8e631a4f3a95ec50b`), the Open ASR Leaderboard normaliser, on references (`ref_whisper`) and
   hypotheses. Utterances whose normalised reference is empty (AMI dev 838, test 152: "Hmm.", "Uh.") are excluded
   from WER (leaderboard rule) and reported as **phantom output** (utterances and words emitted on them).
   Secondary: `ultra-en-wer-norm/v1` on raw text. Paired comparisons: `ultra-score`, seed 20261122.
4. **Release rule (owner's no-regression rule extended):** from v6.1 on, a release must not regress pooled
   real-world dev WER (both sets, final and live) against the latest release: paired upper bound ≤ 0 or within
   noise as `tools.qualify` defines it. The sealed test read confirms.
5. **Opponents** are decoded on the same dev halves, on spare hosts (xbabe1, xbabe2, H0), **never xbabe0**.

## Amendment 1 (2026-12-11): O15 ruling, new selection sets
- These sets are `DATA.lock` §O15 PUBLIC-TEST, sealed until `bench-freeze-v1`, and were read directly. See the ruling
  in `DATA.lock`.
- The **dev halves above are direction-setting only** (the W1 error anatomy). They select nothing.
- The **test halves stay sealed**: texts removed from disk, refs hashes above, one read at `bench-freeze-v1`.
- **Selection and gating sets** (rules 1 and 4 apply to these, not to the halves above): AMI IHM validation
  and VoxPopuli EN validation, built by `tools/prepare_dev.py` into `/mnt/xbabe3-external/jsr/realworld_dev/`.
  - Bootstrap cluster = speaker.
  - Same normaliser, same empty-reference rule.
