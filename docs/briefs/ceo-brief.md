# Isosyll v6.1.0 — Executive Brief

> **Download formatted 2-page PDF:** [**`isosyll-ceo-brief.pdf`**](isosyll-ceo-brief.pdf) *(publication layout with the throughput-colormap hero chart and directional heat-map scoreboard)*

**Always Listening, Barely Computing: Speech Recognition on One CPU Core**

![Isosyll vs. all 12 timed public CPU speech recognizers on one pinned Zen 2 core](../paper/money.png)

> **Bottom Line / Key Takeaways**
> - **What Isosyll v6.1.0 does:** Turns live speech into text on **3.2% of one ordinary CPU core** per stream (`31.5×` real time, `0.331 J/audio-s`), with no cloud round trip, no GPU, and no Python stack. One signed pure-Rust program for Linux (x86-64, arm64) and Apple-silicon Macs.
> - **v6.0.0 → v6.1.0 engine & runtime (unchanged signed INT8 weights, 730/730 identical 16 kHz text):** File-mode final transcription runs commit-only, cutting final cost to **0.559×** (v6.0) × **0.987×** (v6.1) OS process energy and **447 vs. 647 MB** footprint (`-200 MB`) on Apple M3 Ultra (**0.558× CPU** on paired Zen 2 blocks). Live stays at parity on Zen 2 (**0.995×** CPU) and improves to **0.985×** vs. v6.0.0 across 8 paired Apple M3 Ultra blocks (`0/11,680` diffs). v6.1.0 also adds opt-in `--vocab` domain phrase biasing (`−0.11 [−0.16, −0.06] pp` on VoxPopuli, `0/1,753` default-off parity).
> - **Measured accuracy & advantage:** Live delivers **2.2× the single-core throughput of Zipformer INT8 at 57% of its CPU-core energy** (`5.08%` panel / `3.08%` dev-clean / `5.32%` full DEV; `+0.09 pp` vs. Zipformer on unselected DEV, not significant). Utterance-end final reaches **`4.24%` panel WER (`2.63%` panel / `2.34%` full-DEV dev-clean)**, the lowest dev-clean WER among timed CPU recognizers at `≥14×` (`−0.93 pp` vs. Zipformer on unselected DEV).
> - **Honest scope:** Exploratory results on LibriSpeech development data only. No unshipped WER lift is claimed in v6.0.0; final meets its registered edit gates and live shipped by owner decision.

## 1. The Business Problem: Always-On Speech Has a Meter That Never Stops

An always-on recognizer — meeting capture, call-centre assist, in-car and wearable assistants, accessibility captions — must process every second of audio, whether anyone is speaking or not. That cost is paid continuously in cloud bills, battery life, and heat. Streaming every microphone to a cloud GPU adds a network round trip, a per-minute bill, and a privacy question every customer and regulator asks: where does the recording go? Keeping speech on the device answers it, if an ordinary CPU can afford to listen.

## 2. What Isosyll v6.1.0 Changes (Plain English)

Isosyll streams live text at **31.5× real time** (an hour of speech in under two minutes) on **3.2% of one CPU core**, and v6.0.0 upgrades the entire pure-Rust engine while keeping the signed v4.2.0 INT8 model weights byte-identical (`730/730` on 16 kHz input):

- **Commit-only final pass:** `isosyll transcribe` skips the discarded provisional pass, cutting final process energy to **0.559×** (and footprint by **200 MB**) on Apple M3 Ultra and final CPU to **0.558×** on paired Zen 2 blocks.
- **Cheaper listening fleets:** **2.2×** the single-core live throughput of Zipformer INT8 at **57%** of its CPU-core energy (`0.331 J/audio-s`).
- **Private by default, complete signed assets:** speech stays on-device; SSH-signed binaries, model archive, SBOM, and `install.sh` work out of the box on Linux (x86-64, arm64) and Apple-silicon Macs.
- **Native 4-bit ready & exact resampler:** native W4/mixed W4+INT8 kernels (`730/730` cross-ISA G10 parity) and a Kaiser polyphase resampler (`−19%` CPU at 48 kHz live, equal-or-better WER).

## 3. Measured Scoreboard at a Glance

*730-utterance LibriSpeech DEV selection panel (87.7 min), one pinned AMD Zen 2 core, median of cold runs, one scorer for every system.*

| Recognizer (mode) | Speed ↑ | Word errors ↓ | Core J / audio-s ↓ | Peak RAM ↓ |
| --- | ---: | ---: | ---: | ---: |
| **Isosyll live** (streaming, 160 ms, +LM) | **31.5×** | **5.08%** | **0.331 J\*** | **328 MB** |
| **Isosyll final** (utterance-end pass) | **14.8×** | **4.24%** | **0.721 J\*** | 451 MB |
| Zipformer INT8 (streaming) | 14.0× | 5.25% | 0.593 J\* | 152 MB |
| Moonshine Tiny (streaming) | 8.2× | 9.90% | 1.096 J\* | 201 MB |
| Vosk Small (streaming) | 6.9× | 14.90% | 1.184 J\* | 257 MB |
| Vosk Large§ (streaming) | 4.1× | 8.80% | 2.167 J\* | 7629 MB |
| Nemotron 0.6B, 560 ms§ (streaming) | 2.4× | 3.56% | 4.208 J\* | 987 MB |
| Parakeet TDT v3 (offline, whole clip) | 6.7× | 3.36% | 1.585 J\* | 1684 MB |
| Whisper.cpp Tiny§ (streaming) | 0.9× | 17.46% | 10.216 J\* | 226 MB |
| Whisper.cpp Base§ (streaming) | 0.4× | 15.28% | 22.598 J\* | 339 MB |

*\* Idle-subtracted CPU-core joules per second of audio (not wall power): comparators from the R7 matched campaign (73-clip subset), Isosyll rows from paired full-panel blocks under the same protocol. § Speed timed on a 73-clip subset; word errors on all 730. Apple M3 Ultra v6.0.0 figures (`0.559×` final energy, `0.999×` live parity) use `proc_pid_rusage` OS process-energy estimates and are never mixed with Zen 2 core MSR energy. Receipts: [`docs/paper/data/`](../paper/data/) and [`docs/ultra/releases/v6.0.0.md`](../ultra/releases/v6.0.0.md).*

## 4. What This Is Not — Honest Limits

> - **Unchanged model weights:** v6.0.0 is an engine major on the signed v4.2.0 INT8 weights; no unshipped WER lift is claimed. Final meets its registered edit gates; live shipped by owner decision.
> - **One benchmark, read English:** All accuracy is LibriSpeech development data (audiobooks). No test-set results are claimed; conversational, accented, or noisy speech may rank differently.
> - **Live vs. final accuracy:** On unselected DEV, live is `+0.09 [−0.12, +0.30] pp` vs. Zipformer (not significant); final beats Zipformer by `−0.93 [−1.23, −0.66] pp` (`4.24%` panel / `4.32%` full DEV).
> - **Separate energy meters:** Zen 2 core-MSR J/s and Apple M3 Ultra OS process-energy estimates are never mixed; neither is wall or battery power.
> - **Bigger models are more accurate:** 0.6B-parameter models (Nemotron, Parakeet) make fewer errors at far higher compute.

## 5. How to Pilot in 30 Days

1. **Install and try it today (Day 1):**
   ```sh
   curl -fsSL https://github.com/neverhuman/jsr/releases/latest/download/install.sh | sh
   isosyll transcribe meeting.wav
   ```
2. **Measure on your own audio and hardware (Weeks 1–2):** run it on a sample of your calls, meetings, or field recordings on machines you own, and compare word errors and CPU load with your current vendor.
3. **Size the business case (Week 3):** convert measured streams per core into fleet size, cloud spend avoided, and battery hours.

**Read next:** [CTO Technical Brief](cto-brief.md) · [Paper (PDF)](../paper/paper.pdf) · [v6.1.0 Release Record](../ultra/releases/v6.1.0.md) · [Install Guide](../install.md)
