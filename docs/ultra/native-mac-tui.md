# Native Mac ASR and replay TUI

The interactive command uses the released v4.2.0 **stream** policy: root live acoustic
model, c4 live decoding and c16/B16 endpoint refinement, with the existing 600 ms
endpointer. `transcribe --mode final` continues to use the separate final acoustic
model, c32, gated B48 search and Transformer/content reranking. Display power modes
never change either decoder policy.

## Build and launch

For personal capture, portable datasets, installation and the xbabe3 training
workflow, see [Personal capture on Mac, training on xbabe3](personal-mac-xbabe3.md).
Its operational helpers live under `ops/personal/` in both host checkouts.

Use rustup 1.95.0. `rtk just mac-tui-build` builds a local native thin-LTO executable.
The recipes explicitly override `CARGO_TARGET_DIR` to this checkout's `target/`;
the committed Linux data-drive configuration remains intact. No machine-wide
compiler flags, power settings or QoS policies are changed.

`just pinned-cargo VERSION ...` resolves absolute `cargo`, `rustc`, and `rustdoc`
paths with `rustup which --toolchain VERSION`. It places that toolchain's `bin/`
first on the child PATH and sets `RUSTC`, `RUSTDOC`, `CARGO`, and
`RUSTUP_TOOLCHAIN` explicitly. This also selects matching Clippy and Rustfmt.
On macOS the helper defaults an unset `CARGO_TARGET_DIR` to this checkout's
`target/`; Linux retains its configured data-drive target.
`rustup run VERSION cargo` alone is insufficient on this host: Cargo can find
Homebrew's `rustc` through PATH even though a direct rustup `rustc -vV` query
reports a different LLVM patch version. The recipes pin actual executables.

```sh
rtk just mac-tui-build
rtk proxy target/aarch64-apple-darwin/release/isosyll build-info
target/aarch64-apple-darwin/release/isosyll tui --list-devices
target/aarch64-apple-darwin/release/isosyll tui --model /absolute/model
target/aarch64-apple-darwin/release/isosyll tui recording.wav --model /absolute/model
```

Launch the interactive TUI directly from Terminal. RTK 0.37.2 `proxy` captures
stdout and stderr, so its child no longer sees terminal output and the TUI
correctly refuses to start. RTK remains suitable for builds and noninteractive
commands such as `build-info`. Do not pipe or redirect interactive TUI output.

`build-info` reads embedded compiler/LLVM/target/flags/source identity and hashes
the running executable. It requires no model, terminal, microphone, or inference.
Use its output as binary provenance; an independently queried compiler version
does not establish which compiler built an executable.

`--device` takes the stable ID from the device listing and conflicts with file
input. Microphone capture is macOS-only; replay builds on Linux without ALSA.
Replay reads PCM16 WAV or raw 16 kHz s16le incrementally, downmixes exactly as the
existing frontend, and preserves original timing. Native 44.1/48 kHz capture is
resampled outside the callback. Other supported PCM rates/formats are reported
in the header. Grant microphone access to the launching application in macOS
Privacy & Security settings when requested.

The terminal requires stdin/stdout to be TTYs. `?` shows controls: `m` resources/history, `s` spectrum,
Space visual freeze, `p` input pause/resume, PageUp/PageDown scroll, `g` follow,
`q` stop and drain, Ctrl-C cancel. A five-second shutdown deadline marks unfinished
work incomplete and exits nonzero. Raw mode, cursor and alternate screen are
restored on normal exit, failure and panic. Transcript segments show newest first at the top; older entries are below.
PageDown moves toward older entries, PageUp toward newer entries, and `g` returns
to the newest live segment. Wrapped text within a segment keeps its reading order.
A finished replay stays visible until
`q`. Frozen presentation blocks on events; paused and finished sessions keep a
one-second resource refresh without waveform or FFT work.

Resource metrics save automatically; `--history off` disables automatic disk history.
No recording or transcript is saved by default. `--output PATH` creates a new
file containing every successful final segment, one line per segment, independent
of display eviction. Existing files are refused. `--diagnostics PATH` explicitly
creates a separate JSONL session log with build/model identity, process metrics,
bounded packet timing samples and shutdown accounting; it does not contain audio
or transcript text. `NO_COLOR` or `--no-color` selects monochrome. Color terminals
use true color when `COLORTERM` advertises it and otherwise use a 256-color palette.

## Bounded processing and honest telemetry

The CoreAudio callback only converts/downmixes samples into a preallocated
two-second SPSC queue and latches faults. Absolute input-frame positions identify
queue discontinuities; backend Xrun/device-change errors identify capture faults.
Overflow/disconnection stops capture explicitly and preserves prior finals.
Hardware timestamp continuity beyond the backend's error reporting is unavailable.

Live ingestion snapshots endpoints immediately. A separate engine clone shares
model/LM Arcs but owns its workspace and helper pool. At most two endpoints remain
accepted and unresolved (one running, one waiting). A third stops input and becomes
incomplete. Required final text is never replaced by provisional text. The existing
synchronous `stream` truncation fallback remains unchanged; the TUI explicitly
marks a truncated segment incomplete instead of claiming a successful final.

Display history is capped at 2,000 segments and 4 MiB with an eviction count.
Lexical stability compares successive text revisions; it is not confidence.
Waveform and optional spectrum use the latest contiguous 1,024-sample window
(64 ms at 16 kHz); peak/RMS/clipping use native input before resampling.
Word timestamps, diarization, language, watts and
joules are unavailable. Segment times are source sample intervals, not word times.

Following the user's continuous-refresh requirement, Auto samples and renders
on an independent 50 ms UI clock (20 FPS), including quiet capture. Performance
uses 30 FPS. Explicit `--power eco` uses 10 FPS while active and 1 FPS after two
quiet seconds. Freeze, pause, and EOF disarm periodic deadlines and block on
events. Late deadlines coalesce without catch-up bursts. A visible source clock
advances from actual audio samples; it is not an idle animation. Transcript
wrapping caches only the visible rows. Spectrum analyses are capped at 10/4/15
per second, disabled when hidden/frozen/paused, and reuse planned FFT storage.
Process metrics and timing percentiles refresh at most once per second. Mac CPU is
**process CPU**; RSS and package-idle/interrupt wakeups come from
`proc_pid_rusage`. Unsupported or failed measurements remain null. Chunk timing percentiles cover a bounded recent window of ingestion calls
that actually ran live decoding; idle packets are excluded. They are not a claimed
whole-session latency.
UI frame intervals, render duration, and sample lateness use bounded recent
256-value windows; diagnostics also report cumulative periodic frames and missed
sample ticks. Source freshness measures time since the live worker published its
latest audio snapshot, not acoustic-to-text latency. The released c4 decoder
consumes 160 ms chunks; text appears when it produces a revision, independently
of the 50 ms waveform clock.

CoreAudio capture, live ingestion/decoding, final refinement, and the UI run on
separate execution paths. Live and final workers can use multiple cores
concurrently; each engine defaults to one compute thread. `--threads N` adds
matrix helpers separately to each engine. The OS assigns cores; no affinity or
QoS override is applied. Higher thread counts require CPU and latency measurement
because the existing helper pool spins before parking.
CPU time is converted from Mach ticks using the host timebase and tested against
independent `getrusage` seconds ([Apple task counters](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/kern/task.c),
[rusage assignments](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/kern/bsd_kern.c)).

## Reproduce tuning

`rtk just host-tune --help` describes the Rust harness. With verified model,
original portable baseline outputs and frozen hashed fixtures prepared:

```sh
rtk just host-tune tune --model /absolute/model --fixtures /absolute/fixtures \
  --baseline /absolute/baseline --artifacts /absolute/checkout/target/host-tune/RUN
```

The harness validates the frozen DEV selection roster, fixture hashes, sample
counts, exact combined replay bytes, and disjoint PGO/comparison speakers and IDs.
It preserves O3 portable/thin, O3 native/thin, O3 native/fat, O2 portable/thin,
and the best native O3 LTO plus PGO executables,
compiler/flags/source/model identities, commands, stdout/stderr and measurements.
O2 sets both Cargo's optimization level and `-Copt-level=2`; normal candidates
explicitly use O3. Every candidate's `build-info` compiler, LLVM patch, target,
flags, source, and executable hash must match the requested build and preserved
metadata. All model MANIFEST contents are verified before measurements. Older
executables without `build-info` are refused as comparison candidates. An
instrumented metadata query writes its profile to `/dev/null`, keeping it out of
the permitted audio training profiles.
PGO trains live, stream and full-final workloads only on the PGO selection fixtures,
uses rustup's matching `llvm-profdata`, and uses absolute profile paths. No sealed
or confirmation-half audio is used. Five counterbalanced repetitions compare
mode-specific output bytes separately against the original release baseline.
Five candidates make the five Latin rotations one complete balanced block.
Any drift stops the run. Promotion needs at least 3% lower geometric-mean process
CPU with no mode more than 5% slower; otherwise the simpler incumbent remains.

Timing includes CLI startup/model load and is exploratory. These logs are not
qualifying receipts: unmeasured observed thread counts, cap hits and whole-session
chunk percentiles remain null. No speed/energy publication claim follows from them.
The harness refuses to overwrite preserved artifacts and stops above 8 GiB of
target artifacts or below 24 GiB free disk. It uses one target tree and never
deletes unrelated files. `observe` records actual child-process CPU/RSS/wakeup
samples for real-time headless replay; the interval after the last sample may be
unobserved and is explicitly labeled.

The task defaults use `baseline-pinned/` and `tuning-pinned/` beneath
`target/host-tune/mac-20261129/`; verified models and fixture directories remain
shared immutable inputs. Earlier task artifacts are retained as observations
from Homebrew Rust 1.95.0/LLVM 22.1.3. Their copied compiler query metadata did
not prove rustup LLVM 22.1.2 compilation, and their old MSRV command did not prove
the actual Rust 1.88 compiler was selected. They do not qualify the corrected
pinned build. Rebuild and revalidate with absolute compiler paths; preserve the
old evidence rather than relabeling it.

## Verification

`rtk just mac-tui-check` runs the pinned Mac gates. Renderer tests can save snapshots
with `ISOSYLL_RENDER_ARTIFACTS=/absolute/path`. Unit witnesses exercise parser/source
conflicts, strict incremental WAV/raw replay, resampling/EOF, arbitrary callback
boundaries, gap/overflow faults, delayed refinement bounds, ordered empty/incomplete
results, Unicode/revisions/history, responsive layouts and fake-clock power caps.
Real-model parity, PTY restoration, actual microphone permission/disconnect behavior,
power comparisons and ten-minute capture soak require host validation; skipped
data-dependent checks never establish parity.

`rtk just mac-tui-msrv` checks all Isosyll targets with actual rustup Rust 1.89.0,
including absolute `RUSTC`/`RUSTDOC` and a matching toolchain PATH. For an explicit
compiler-path check before any build:

```sh
rtk just pinned-run 1.95.0 rustc -vV
rtk just pinned-run 1.89.0 rustc -vV
```

Security validation required an explicit change from the approved dependency
pins: Ratatui 0.29.0 requires advised `paste` and `lru` versions, and rtrb 0.3.2
has an advisory. The implementation uses maintained Ratatui 0.30.2/Crossterm 0.29,
patched rtrb 0.3.5 and patched LRU. The dependency floor is Rust 1.88, while the
inherited sealed-run `File::lock` API requires Rust 1.89. Isosyll declares Rust
1.89; builds and proof remain pinned to 1.95.0. An actual pinned 1.88 check
failed on that existing API; its failure log is preserved. Existing workspace source/test dependencies
already exceed the workspace's 1.85 declaration. No advisory or audit threshold
is suppressed. [Rtrb advisory](https://rustsec.org/advisories/RUSTSEC-2026-0274.html),
[LRU advisory](https://rustsec.org/advisories/RUSTSEC-2026-0253.html).


## App CPU energy, resource history, and speech sleep

`--sleep auto` (default) parks live ASR computation during detector-classified
silence while keeping model weights resident. `--sleep off` uses continuous live
ASR. Both retain root live c4 decoding, c16/B16 refinement, the 600 ms model
endpointer, and at most two unresolved refinements. The microphone state and model
state are independent. Model states are Sleeping, Waking, Active, Draining and Failed.

Earshot 1.2.2 classifies 256-sample frames and Sentinel0 protects acoustic onsets
on 160-sample hops at 16 kHz. Either detector can wake ASR. On wake, at most one
second of retained real PCM is replayed in bounded 320-sample increments; source
timestamps remain absolute and replay never duplicates already-forwarded samples.
ASR can sleep only after two seconds without detector or model activity and after
the model endpointer is no longer speech-armed. Startup and short EOF tails receive
conservative audible-tail protection; detector padding is never counted as captured
or ASR audio. A detector error warns and falls back to continuous ASR over retained
pending audio. A capture discontinuity or impending overwrite stops explicitly and
marks affected work incomplete. Detection can still misclassify speech.

Acquisition owns a preallocated 30-second PCM16 journal (960,000 bytes), in addition
to the existing two-second native callback queue. Captured, forwarded, intentionally
skipped silence, and pending samples are reported separately in diagnostics. The
50 ms Auto display clock remains independent of the one-second resource collector.
Freeze affects presentation only; monitoring and saving continue through sleep,
pause, replay EOF and drain. Monitoring starts before model loading and takes a final
sample after terminal restoration.

The always-visible resource band shows watts, joules, CPU, core equivalents and
RSS, including at 80×24. Logical CPU availability and configured inference worker
threads are separate values. `m` opens power/CPU/memory history; Left/Right select
current or saved sessions, loaded outside the rendering thread. In-memory history
is bounded to 3,600 samples; session totals and peaks survive eviction. Failed reads
show missing/stale values. Recovery can bridge cumulative counters over a longer
interval, shown explicitly; counter regression records an accounting gap/epoch.

Energy is labeled **App CPU energy · OS estimate**. macOS resource-usage V6 reports
cumulative CPU energy in nanojoules. Differencing those integers gives joules and
watts over the actual monotonic interval. Unconfirmed all-zero or unsupported energy
counters are unavailable. This excludes display, other processes, GPU/ANE and
whole-machine power. Linux keeps CPU/RSS/thread monitoring with energy unavailable;
package energy and CPU% multiplied by TDP are never substituted.

Automatic private metrics logs contain resource counters and fixed sleep accounting,
without audio or transcript. Locations:

- macOS: `~/Library/Logs/isosyll/metrics/`
- Linux: `$XDG_STATE_HOME/isosyll/metrics/`, falling back to `~/.local/state/isosyll/metrics/`

Files are unique, buffered and flushed every ten seconds and at shutdown, with
session summaries and 8 MiB rotation. Retention is bounded to 30 days / 256 MiB and
prunes only unlocked application-managed logs. Disk errors visibly disable saving
while ASR continues. Explicit `--diagnostics PATH` remains available independently.

The sleep/energy acceptance evidence belongs under
`target/host-tune/energy-sleep-20261130/`; inspect its handoff before treating this
implementation as accepted. The inherited repository audit score is **83/85** unless
an exact-source rerun independently proves otherwise; an exit-zero command alone
does not satisfy that threshold. No release or performance claim follows from the
implementation alone.
