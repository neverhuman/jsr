# H307 — W4 Context Biasing (`--vocab` / `--session-bias`) Audit Receipts

Verification and provenance receipts closing the two pre-release audit questions on PR `#211` (live & final beam Aho-Corasick context biasing, `ContextBiasTrie`).

## 1. Prior Glossary Provenance (`eu_parliament_prior.vocab`)

- **File:** [`eu_parliament_prior.vocab`](eu_parliament_prior.vocab) (`126` domain phrases + 1 comment header, SHA-256 `e1b72a7dd90123df296b63d6379712d2d1d072b253d4459fde57a74d245826a6`).
- **Construction rule (zero peeking):** Hand-authored from general European Union prior knowledge (EU institutions, member states, treaties, parliamentary procedures, policy areas, and standard EU acronyms) with **zero reads** of `realworld_dev`, `voxpopuli/refs.jsonl`, or any evaluation transcript.

## 2. Shared Scorer (`ultra-score`) Verification on `realworld_dev/voxpopuli`

Evaluated on clean `realworld_dev/voxpopuli` (`1,753` utterances, `43,892` normalized words, `71` speakers, manifest SHA `2ecbdb44`, shipped `v6.0.0` live `S-16` model) using `main` binary (`3fe5d591`, identical `crates/` to `73cf317e`) vs shipped `v6.0.0` live baseline (`/mnt/xbabe3-external/jsr/realworld_dev/hyps/v600/voxpopuli.live.whisper.jsonl`), scored via `ultra-score` (`ultra-en-wer-norm/v1`, `10,000` speaker-clustered bootstrap replicates, seed `20260101`).

| System | Mode & Flags | WER % | S / D / I (`43,892` w) | Delta vs `v6.0.0` (95% CI) | Receipt |
|---|---|---:|---:|---:|---|
| Shipped `v6.0.0` | `live` (baseline) | 20.80% | `5641 / 1771 / 1718` | — | `v600/voxpopuli.live.whisper.jsonl` |
| `main` (`#211` OFF) | `live` (default flags) | **20.80%** | `5641 / 1771 / 1718` | **+0.000 pp** `[+0.000, +0.000]` (**0 / 1,753 diffs**) | [voxpopuli_live_off_vs_v600.score.md](results/voxpopuli_live_off_vs_v600.score.md) |
| `main` (`#211` ON) | `live --vocab eu_parliament_prior.vocab --vocab-bonus 1.25` | **20.69%** | `5603 / 1759 / 1721` | **−0.107 pp** (`−0.5%` rel), 95% CI **`[−0.159, −0.058]`** | [voxpopuli_live_vocab125.score.md](results/voxpopuli_live_vocab125.score.md) |

### Key Conclusions

1. **Exact default-OFF parity on real-world speech:** `main` with default flags produces **0 / 1,753** transcript differences vs shipped `v6.0.0` on `realworld_dev/voxpopuli` (`+0.000 pp` on `ultra-score`), matching the `730 / 730` cross-ISA byte-identical check on Apple M3 Ultra and x86_64 Zen 2.
2. **Statistically significant improvement with a zero-peeking prior glossary:** `--vocab eu_parliament_prior.vocab --vocab-bonus 1.25` reduces WER by **−0.107 pp** (one-sided 95% upper bound **−0.058 pp < 0** across 71 speakers, 47 net fewer word errors).
3. **Zero runtime regression & OOD safety (from PR `#211`):**
   - Apple M3 Ultra 730-utt live wall/CPU ratio with `126` active phrases: **`0.9966×`**.
   - Out-of-domain LibriSpeech 730-utt safety with EU Parliament glossary active: **`725 / 730`** utterances unchanged.

## 3. Stored Hypothesis Paths (Shared Storage)

- `/mnt/xbabe3-external/jsr/realworld_dev/hyps/h307_w4/voxpopuli.live.off.whisper.jsonl`
- `/mnt/xbabe3-external/jsr/realworld_dev/hyps/h307_w4/voxpopuli.live.vocab125.whisper.jsonl`
- `/mnt/xbabe3-external/jsr/realworld_dev/hyps/h307_w4/voxpopuli.live.off_vs_v600.score.{json,md}`
- `/mnt/xbabe3-external/jsr/realworld_dev/hyps/h307_w4/voxpopuli.live.vocab125.score.{json,md}`
