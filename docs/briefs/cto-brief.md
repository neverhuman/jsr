# Isosyll v6.2.0 — Technical & Architecture Brief

> **Download formatted 2-page PDF:** [**`isosyll-cto-brief.pdf`**](isosyll-cto-brief.pdf) *(publication layout with the throughput-colormap hero chart, v6.0.0 engine deep dive, and directional heat-map comparison table)*

**A Bit-Exact Streaming Speech Recognizer in One Pure-Rust Binary**

![Isosyll vs. all 12 timed public CPU speech recognizers on one pinned Zen 2 core](../paper/money.png)

## 1. Executive Technical Summary

- **One binary, zero ML runtime:** `isosyll` v6.2.0 is a pure-Rust executable with no Python, PyTorch, ONNX Runtime, or BLAS for Linux x86-64 (glibc primary + static musl fallback), Linux arm64, and Apple-silicon macOS. It ships **v6.2.0 live end-of-file H261 reranking** (`4.58%` panel / `2.74%` panel clean / `4.79%` full DEV, `−1.17 pp` AMI, `−0.90 pp` VoxPopuli at `1.076×` Zen 2 / `1.077×` Apple M3 Ultra energy, `730/730` x86/ARM parity; `--no-live-rerank` restores v6.1.0) plus the v6.0–v6.1 runtime (commit-only final at `0.430 J/audio-s` / `26.9×` R14 Zen 2, `--vocab` context biasing) on the unchanged signed INT8 acoustic weights (`60 MB` per mode).
- **Commit-only final pass (W0.1):** file-mode `isosyll transcribe` drops the discarded provisional `c=4` pass, cutting final cost to **0.559× OS process energy** (ub `0.564`, `85.8 vs. 153.2 mJ/audio-s`) and **447 vs. 647 MB** footprint (`−200 MB`) over 8 paired blocks on Apple M3 Ultra, and **0.558× CPU** (`416 vs. 442 MB` RSS) over 4 paired Zen 2 blocks.
- **Live, paired edge vs. Zipformer INT8:** v6.2.0 live (160 ms, beam 12 + compact M5 LM, end-of-file H261 rerank) runs at **27.3× real time** (3.7% of one Zen 2 core), **4.58%** panel WER (`2.74%` dev-clean / `4.79%` full DEV), **660 MB** RSS, and **0.378 J/audio-s** (**2.0×** Zipformer's throughput at **64%** of its core energy, paired R14; rerank costs **1.076×** Zen 2 / **1.077×** M3 Ultra energy vs. v6.1.0; `--no-live-rerank` restores v6.1.0: 31.5×, 5.08%, 328 MB).
- **Native 4-bit & exact resampler:** opt-in mid-rise W4 and mixed W4/INT8 (`arch.json int8.w4_layers`) with bit-exact AVX2 (`vpmaddubsw`), ARM NEON (`sdot`), and `i8mm` (`usmmla`/`usdot`) kernels (`730/730` G10 parity across glibc, musl, and NEON), plus a Kaiser rational-polyphase resampler (`−19%` CPU at 48 kHz live, equal-or-better WER).

## 2. Architecture & Integer-Exact Engine

- **Model:** dense 16-block streaming Conformer RNN-T ($d = 384$, 6 heads × 64 with RoPE, causal depthwise conv kernel 15, stateless 2-token predictor, 320-wide joiner, 500-token BPE + blank). 80-band log-mel at 100 Hz; causal conv stem subsamples ×4 to 25 Hz. Live streams 160 ms chunks (128-frame left context, zero right context, beam 12 + compact M5 LM); final runs a commit-only 1280 ms pass (M5/LODR beam 16→48 + content-word transformer rerank) on a second `60 MB` INT8 artifact.
- **Per-row centred INT8 & native mid-rise W4:** weights quantise offline per output channel (`s_w = max|w| / 127`); activations quantise per frame row (`c = (x_max + x_min) / 2`, `s_a = (x_max − x_min) / 254`, round-half-even), recovering `y = s_a·s_w·Σ x_q·w_q + c·w̄ + b` with zero saturation (`2·127² = 32,258 < 2¹⁵`). Native W4 uses mid-rise codes `q = 2u − 15`, a strict subset of INT8, so `gemm_i8` is a bit-exact oracle.
- **Memory & allocator tuning:** slimmed oracles release unused INT8 copies after load; glibc pins `M_MMAP_THRESHOLD` at 128 KiB; macOS final-mode `transcribe` re-execs once with `MallocLargeCache=0` (`647 → 447 MB`), scoped strictly to final mode so live retains `0.999×` energy parity.
- **0-ULP portable front end & cross-ISA parity:** IEEE-double portable log-mel; 18 cross-ISA witness runs + 12 H303 G10 INT8/W4 runs (x86-64 glibc, musl, and Apple NEON) match `730/730`; forced scalar gives `0/730` diffs.

## 3. Full Measured Comparison (730-Utterance LibriSpeech DEV Panel)

*One Rust scorer and normaliser for every system; 730 utterances (87.7 min; 400 dev-clean, 330 dev-other, every DEV speaker). Speed: median of cold runs on 1 pinned Zen 2 core, model load included.*

| Recognizer (class) | Speed (× RT) ↑ | Core ↓ | Clean ↓ | Other ↓ | Pooled ↓ | Peak RSS ↓ | Model ↓ | Core J/s ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Isosyll v6.2.0 live** (streaming, 160 ms, rerank) | **27.3×** | **3.7%** | 2.74% | 7.22% | **4.58%** | 660 MB | 60 MB | **0.378\*** |
| **Isosyll v6.2.0 final** (commit-only utterance-end pass) | **26.9×** | **3.7%** | **2.63%** | **6.54%** | **4.24%** | 427 MB | 60 MB | **0.430\*** |
| Zipformer INT8 (streaming) | 14.0× | 7.1% | 3.03% | 8.43% | 5.25% | 152 MB | 73 MB | 0.593\* |
| Moonshine Tiny (streaming) | 8.2× | 12.2% | 6.54% | 14.72% | 9.90% | 201 MB | 45 MB | 1.096\* |
| Vosk Small (streaming) | 6.9× | 14.5% | 10.74% | 20.86% | 14.90% | 257 MB | 71 MB | 1.184\* |
| Vosk Large§ (streaming) | 4.1× | 24.2% | 5.97% | 12.85% | 8.80% | 7629 MB | 2866 MB | 2.167\* |
| Nemotron 0.6B, 560 ms§ (streaming) | 2.4× | 42.0% | 2.61% | 4.93% | 3.56% | 987 MB | 700 MB | 4.208\* |
| Parakeet TDT v3, onnx-asr (offline) | 6.7× | 15.0% | 2.52% | 4.58% | 3.36% | 1684 MB | 670 MB | 1.585\* |
| Whisper.cpp Tiny§ (streaming) | 0.9× | 109.5% | 14.51% | 21.68% | 17.46% | 226 MB | 78 MB | 10.216\* |
| Whisper.cpp Base§ (streaming) | 0.4× | 239.6% | 12.47% | 19.31% | 15.28% | 339 MB | 148 MB | 22.598\* |

*\* Idle-subtracted CPU-core energy (not wall power): comparators from R7 (73-clip subset), Isosyll rows from paired full-panel blocks under the same protocol (R14 live and final). § Speed timed on 73 clips; WER on all 730. Unselected DEV C half (2,785 utt.): v6.2 live is `−0.46 [−0.67, −0.28] pp` vs. Zipformer (lower WER); final is `−0.93 [−1.23, −0.66] pp` (lower WER). Paired v6.0.0 vs. v5.2.0: Apple M3 Ultra OS energy `0.559×` final (`447 vs. 647 MB`), `0.999×` live; Zen 2 paired CPU `0.558×` final, `0.995×` live. Receipts: [`docs/paper/data/metrics.tex`](../paper/data/metrics.tex), [`cold_dev.csv`](../paper/data/cold_dev.csv), [`docs/ultra/releases/v6.0.0.md`](../ultra/releases/v6.0.0.md).*

## 4. Deployment, Supply Chain & Hardware Power Context

- **Targets:** Linux x86-64 (glibc primary + static musl fallback), Linux arm64, Apple-silicon macOS; AVX2, AVX-512 VNNI, NEON / `i8mm`, and scalar kernels.
- **CPU vs. GPU hardware power context:** All 12 comparators in Figure 1 ran on one CPU core. Published GPU board TDPs (70 W NVIDIA T4 to 250 W NVIDIA A100 PCIe) are vendor datasheet specs, not measured here and not comparable to CPU-core joules or Apple M3 Ultra OS process energy.
- **Signed release:** `SHA256SUMS` and every platform tarball, model archive, SBOM, and installer carry SSH signatures verified before install.

```sh
curl -fsSL https://github.com/neverhuman/jsr/releases/latest/download/install.sh | sh
isosyll transcribe meeting.wav
isosyll transcribe --mode live meeting.wav
```

## 5. Hard Technical Limits & Open Frontier

> - **Unchanged weights in v6.0.0:** v6 ships the new engine on the signed v4.2.0 INT8 bundle; H303 S-20 final candidates scored `4.30–4.31%` full DEV vs. `4.32%` through the v4.2.0-fitted reranker (inside noise), so any model swap awaits a W2.6 reranker refit, full DEV, and sealed-test gating.
> - **Exploratory, DEV only:** Final meets its registered edit gates; live ships by owner decision. No test-set results are claimed; LibriSpeech test sets were read before the benchmark freeze.
> - **In-domain read English:** LibriSpeech DEV is in-domain for both Isosyll and Zipformer; conversational, accented, or noisy speech may rank differently.
> - **Scope of claims:** Zen 2 core-MSR J/s and Apple M3 Ultra `proc_pid_rusage` OS estimates are reported separately; neither is wall power; no latency figures are claimed.

**Read next:** [CEO Executive Brief](ceo-brief.md) · [Paper (PDF)](../paper/paper.pdf) · [v6.2.0 Release Record](../ultra/releases/v6.2.0.md) · [Measurement Data](../paper/data/)
