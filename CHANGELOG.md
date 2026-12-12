# Changelog

Workspace crates and published speech-recognition packages track their own
versions. Model bundles carry content hashes. Qualification and signed asset
details are in the [release records](docs/ultra/releases/).

## v6.2.0 · 2026-12-12

- `isosyll transcribe --mode live` reranks each file's final n-best with the H261 content reranker (H313; on by
  default, `--no-live-rerank` to opt out). Live WER, paired vs v6.1.0: LibriSpeech full DEV `5.33% → 4.79%`
  (`−0.544 [−0.614, −0.475] pp`; unselected C-half `−0.555 pp`), AMI meetings `−1.166 pp`, VoxPopuli `−0.902 pp`.
  No set regresses; final mode byte-identical (`730/730`). Energy, live: `1.0773×` Apple M3 Ultra (8 paired blocks),
  `@@X86_LIVE@@` x86 Zen 2, within the owner's `≤ 1.20×` budget for a real WER gain; final `~1.00×`. The registered pinned
  CPU screen read `1.106×` against its `1.10×` bar (recorded as a fail). Live peak memory `321 → 645 MB` (Linux),
  `371 → 832 MB` (macOS). Unchanged v4.2.0 INT8 weights; the model archive adds `lm/live-content-fit.json`.
  Cross-ISA `730/730` identical. CI runs only on the organisation's LAN runners. Rollback target: `v6.1.0`.
  Record: [`v6.2.0.md`](docs/ultra/releases/v6.2.0.md).

## v6.1.0 · 2026-12-11

- Clean signed runtime release on the unchanged verified v6.0.0 INT8 model archive (`168264f4…`, `MANIFEST` `23853096…`,
  `730/730` byte-identical 16 kHz text; LibriSpeech DEV WER unchanged: 5.08% panel / 5.32% full DEV live, 4.24% panel /
  4.32% full DEV final at 160 ms live chunk). Adds opt-in `--vocab` domain context biasing (`0/1,753` byte-identical when
  off; `20.80% → 20.69%`, `−0.107 [−0.159, −0.058] pp` on 1,753 `realworld_dev/voxpopuli` utterances across 71 speakers
  with a zero-peeking 126-phrase prior). Verified lower Apple M3 Ultra OS process energy across 8 counterbalanced paired
  blocks (`0.9854×` live, `8/8` blocks `< 1.00`; `0.9868×` final, `7/8` blocks `< 1.00`; `0/11,680` transcript diffs;
  `446.7 MB` final / `370.9 MB` live footprint). Complete SSH-signed 4-platform binary set (Linux x86-64 glibc & musl,
  Linux arm64 musl, macOS Apple silicon), SBOM, and verified installer. Rollback target: `v6.0.0`.
  Record: [`v6.1.0.md`](docs/ultra/releases/v6.1.0.md).

## v6.0.0 · 2026-12-10

- Major engine release on the unchanged signed v4.2.0 model bundle; complete signed asset set restored (installer,
  model archive, SBOM, per-file signatures). Final `transcribe` runs a commit-only pass: byte-identical text at
  ~0.56× CPU/energy (x86-64 and M3 Ultra) and 447 vs 647 MB peak footprint on macOS. Native W4 and mixed
  W4/INT8 engine (AVX2, NEON, i8mm; bit-exact to the INT8 oracle) for the coming v6 models; slim oracles and a
  glibc mmap-threshold pin lower RSS. 44.1/48 kHz input uses an exact rational-polyphase Kaiser resampler (equal
  WER, −19% live CPU at 48 kHz). 16 kHz text is 730/730 identical to v5.2.0 in final and live mode.
  Record: [`v6.0.0.md`](docs/ultra/releases/v6.0.0.md).

## v5.2.0 · 2026-12-04

- `isosyll tui` defaults to `--phonemes off` (lowest power); `Shift+P` toggles phoneme compute and display. The
  phone head is compute-gated (never run on the final/commit pass), batched through SIMD `PackedF32` GEMM with reusable
  scratch (2.1× faster when enabled), and a 120 ms idle-wakeup clamp while sleeping with Live Learn on is fixed.
  Models unchanged (v4.2.0 bundle). Published with binaries and `phone_head-v1.safetensors` only: no installer,
  model archive or signatures; use v6.0.0 for a verified install.

## v5.1.0 · 2026-12-04

- Optional acoustic phoneme sidecar (`phone_head-v1.safetensors`, 459 KiB, 2-layer CTC MLP over the frozen
  encoder states, 7.11% PER on held-out speakers): live ARPAbet phonemes under live and committed text in
  `isosyll tui` and a `"phones"` field in `transcribe --mode live --json` when the file sits beside the model.
  Absent, output is unchanged. Models unchanged (v4.2.0 bundle). Published like v5.2.0 (binaries and sidecar only).

## v5.0.0 · 2026-11-30

- **Interactive real-time Rust TUI (`isosyll tui`):** 50 ms live Braille waveform & native dBFS metering, optional
  spectral waterfall (`s`), newest-at-top transcript display with older segments scrolling down (`PageDown` older,
  `PageUp` newer, `g` follow top; chronological `--output PATH` persistence unchanged), live/refining/final/incomplete
  revision styling, bounded viewport caching, and macOS CoreAudio microphone capture (`--device`, `--list-devices`) plus
  real-time file replay on Linux and macOS.
- **Smart Speech-Gated Sleep (`--sleep auto|off`):** dual-detector Earshot (`1.2.2`) OR pure-integer `ultra-gate::Sentinel0`
  gating backed by a bounded 30-second (`480,000`-sample, `960 KiB`) in-memory circular PCM16 journal with 1.0 s pre-roll
  replay and 2.0 s quiet sleep. Paired 30-run Apple M4 Max measurements (60 s windows, `RUSAGE_INFO_V6` process CPU energy):
  silence `5.382 J → 2.153 J` (−60.0%, zero live ASR calls), sparse speech `6.350 J → 4.324 J` (−31.9%, 15/15 first words
  retained), dense continuous speech `+0.51%` CPU (`+5.85%` app CPU energy, 0 skipped samples), added first-partial wake
  latency `p95 = 23.4 ms` (20 paired witnesses); recoverable detector errors fall back safely to continuous ASR.
- **Real-time Power, Energy-Over-Time, Memory, CPU %, and `# Cores` Telemetry (`--history auto|off`, `m` view):**
  unprivileged macOS process CPU energy in nanojoules via `proc_pid_rusage(RUSAGE_INFO_V6)` (`ri_energy_nj` / `ri_penergy_nj`),
  real-time Watts, cumulative Joules, process CPU %, active core equivalent vs host logical cores, RSS/footprint, worker
  counts, bounded 1 Hz resource history, private `0600` JSONL auto-history with 8 MiB rotation and 30-day/256 MiB retention,
  and an interactive `m` Resource History TUI view. On Linux, app CPU energy is reported honestly as unavailable while
  CPU %, core equivalents, RSS, and threads remain live.
- **Compiler provenance & unchanged model bundle:** adds `isosyll build-info` (embedded compiler, LLVM, target, LTO/PGO,
  git commit, and binary SHA-256). Acoustic models, LMs, and `transcribe`/`stream` decoders remain byte-identical to v4.2.0
  (model archive sha256 `168264f4…`, rollback target `v4.2.0`). [Release record](docs/ultra/releases/v5.0.0.md)

## v4.2.0 · 2026-11-27

- New final pass (`isosyll transcribe`, the default final mode): its own 60 MB INT8 model (a weight average of three
  research checkpoints), 1,280 ms re-encode, beam 16 with the M5 LM, a confidence gate that re-runs the 30% least
  confident utterances (margin fitted on training audio) at beam 48, then a 12 MB transformer content-word
  reranker. Live mode and `isosyll stream` are unchanged from v4.1.0.
- DEV accuracy, final: 730-utterance panel 4.24% WER (2.63% dev-clean), down from 5.02%; full DEV 4.32% (2.34%
  dev-clean), down from 5.09%. On the unselected DEV half, final is lower than v4.1.0 (−0.67 pp) and than Zipformer
  INT8 (−0.93 pp). Both registered final edit gates pass (panel 613 ≤ 650, full DEV 4,580 ≤ 5,489).
- Cost (paired R9 blocks, one quiet Zen 2 core): final runs at 14.8× real time and 0.721 J per audio-second
  (v4.1.0 final: 16.3×, 0.662 J), +10.3% CPU and +9.0% core energy. The beam-48 gate alone costs +5.0% CPU, at the
  +5% budget set for it. The owner locked it when research timing put it just over. R9 timed the release-candidate
  build from before the precision fix below; the per-utterance work is the same.
- The reranker's rotary-position tables are now computed in double precision, so final text is identical on Linux
  and macOS; this moved the DEV selection-half figure from 4.4582% to 4.4390%. Model archive sha256 `168264f4…`; all
  files in the signed `SHA256SUMS`. [Release record](docs/ultra/releases/v4.2.0.md)

## v4.1.0 · 2026-11-27

- New model and live decoder settings, same 60 MB INT8 architecture and the
  same `isosyll` commands. Live text: 160 ms chunks, beam 12 with a 4.0 score
  margin, blank penalty 0.24 and a larger compact live LM (`M5.v2`, 243 MiB).
  Final text keeps its settings (commit chunk 16, beam 16, M5 LM).
- DEV accuracy (730-utterance panel): live 5.08% WER (3.08% dev-clean),
  down from 5.54%; final 5.02%. Full DEV: live 5.32%, final 5.09%
  (dev-clean: live 2.84%, final 2.73%).
  On the unselected DEV half, live is not significantly different from
  Zipformer INT8 (+0.09 [−0.12, +0.30] pp) and final is lower (−0.26 pp).
- One quiet Zen 2 core: live 31.5× real time at 0.331 J per audio-second,
  2.22× Zipformer INT8's throughput at 57% of its energy (paired R8
  blocks; AMD Threadripper PRO 3995WX, idle-subtracted core
  registers). Final: 17.0× real time at 0.656 J per audio-second (113% of
  Zipformer INT8's). Model archive sha256 `c5181748…`; all files in the signed
  `SHA256SUMS`. [Release record](docs/ultra/releases/v4.1.0.md)

## v4.0.0 · 2026-11-26

- Signed `isosyll` CLI for Linux x86-64, Linux arm64, and Apple silicon macOS.
  It bundles live and final transcription commands and verifies the model
  manifest. [Install and quick start](docs/install.md)
- The timed Linux x86-64 glibc build reproduced the reference transcripts and
  passed the registered relative CPU gates. The static musl fallback missed
  the final-mode CPU gate and is available for systems without glibc 2.35.
  [Release qualification](docs/ultra/releases/v4.0.0.md#qualification)

## Unreleased
- **ULTRA v3.2.0** (runtime-only release, staged 2026-11-25): the v3.1.0 weights and LMs with new decoders built at `6d95f37d`.
  - **Added:** Z1, an opt-in whole-segment RMS gain in the final commit pass (`ultra-engine-commit --rms-norm`, `ultra stream --commit-pass --commit-rms-norm`), default off; with it off the output is byte-identical to v3.1.0's. Also the fail-closed side-feature export guard.
  - **Measured:** S-half final M5 -0.067 pp (2,838 to 2,803 edits); C-half confirmation -0.022 pp at native level and -0.17 / -0.94 pp at -20 / -30 dB synthetic attenuation; relative CPU upper bounds +0.21% (`ultra-engine-commit`) and +0.31% (`ultra stream`), measured on H0.
  - **Unchanged:** headline WER, speed and energy are v3.1.0's, and v3.1.0's registered gate misses still apply. Energy was not re-measured.
  - **Record:** [`docs/ultra/releases/v3.2.0.md`](docs/ultra/releases/v3.2.0.md). **Pin:** [`docs/ultra/releases/pinned.json`](docs/ultra/releases/pinned.json).
- **Fix: `ultra transcribe` / `ultra stream` printed only the last segment of audio longer than 30 s.** The stream coordinator's 30 s segment hard cap closes the open segment as `SegmentIncomplete`, and the printed text came from the ledger's immutable text, so the first 30 s were dropped. The CLI now prints the capped segment's last displayed snapshot followed by the next segment (presentation only; the wire events and the receipt's `commit` hash are unchanged, and `final_` hashes the printed text). Cancellations, timeouts and gaps are never recovered. Release `ultra` vs `ultra-cold-wav` on the 730-utterance DEV panel: 730 / 730 identical, up from 727 / 730. The signed v3.0.1 decoder `ultra-engine-commit` was never affected.
- **ULTRA v3.0.1** (model release, 2026-11-23): the v3.0.0 artifact, re-issued as a **signed** release with its files attached. It is the same commit and the same bytes; no model or code change.
  - **Manifest:** `SHA256SUMS` sha256 `7612d5beb2b577893b649033073d44c6198c0e83a275e3980b3ede38e0162ef7`; INT8 weights `edac19d8…`.
  - **Measured:**
    - LibriSpeech DEV (5,567 utterances): final text 5.476% (utterance-segmented) and live stream 7.447%;
    - one quiet Zen 2 core: 14.3× real time with the full release decoder;
    - final text 211 / 586 ms (p50 / p95) after the endpoint.
  - **Signed** with the ed25519 release key `SHA256:Z6YS73tC3B1XPvdmAWA9z+IM2vc2Tmch7AZmiyX0nqA`.
  - **Record:** [`docs/ultra/releases/v3.0.1.md`](docs/ultra/releases/v3.0.1.md). **Pin:** [`docs/ultra/releases/pinned.json`](docs/ultra/releases/pinned.json).
- ULTRA v3.0.0 (model release, 2026-11-23): S2's RC1 EMA weights + the release decoder. Release record: [`docs/ultra/releases/v3.0.0.md`](docs/ultra/releases/v3.0.0.md). Its qualification receipts are in [`research/H54_v3_release_qualification/`](research/H54_v3_release_qualification/README.md).
- Workspace bootstrap; `ultra-core` contracts (numeric, events, lifecycle, receipts).
- Spec v1.0-B adopted as the order of work; SP-A stream-density proof in progress.
