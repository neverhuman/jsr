# Personal capture on Mac, training on xbabe3

The Mac runs capture and inference. xbabe3 runs explicit fine-tuning commands in
its existing Python 3.12/CUDA environment. Use the same qualified source on both
hosts and retain exact source, executable, dataset and model identities in receipts.
Normal-rate LoRA is the default; normal, fast, turbo and all remain available.

## Source and setup layout

All setup lives in this repository, including the checkout on xbabe3:

| Path | Purpose |
|---|---|
| `justfile`: `mac-tui-build`, `mac-tui-check`, `mac-tui-msrv` | Native pinned compilation and checks |
| `ops/personal/mac-install.sh` | Verified versioned Mac install, baseline and rollback |
| `ops/personal/launch-mic.sh` | Direct Terminal launcher for the compiled Mac TUI |
| `ops/personal/remote.sh` | Verified portable snapshot transfer, remote preflight, model return |
| `ops/personal/cuda-smoke.sh` | Explicit leased one-step CUDA witness |
| `ops/personal/train.sh` | Explicit bounded, leased training run; no model activation |
| `crates/ultra-personal/` | Capture lifecycle, profile storage, provenance, portable snapshots |
| `python/ultra/personal/` | Verified dataset admission, preflight, training and generation assembly |

Use the one active checkout on each host. Preserve `.cargo/config.toml`, the
existing target tree, `tips/`, models, old executables and generated audit files.
Read and claim the remote checkout through both `AGENT_CHAT.md` and `tui_chat.md`
under their corresponding `flock` locks before any checkout/build mutation.
Post progress at least every five minutes and release at handoff. Never include
personal prompt text or audio in those logs; use hashes and counts.

## Build and install on Apple Silicon

The native recipe selects actual rustup 1.95.0 compiler executables, LLVM 22.1.2,
O3, one codegen unit, thin LTO and `target-cpu=native`. It uses the checkout's
single `target/` without changing the Linux data-drive configuration.

```sh
rtk just mac-tui-check
rtk just mac-tui-msrv
rtk just pinned-cargo 1.95.0 test --locked -p ultra-personal
rtk just mac-tui-build
rtk proxy target/aarch64-apple-darwin/release/isosyll build-info
```

On Mac `pinned-cargo` defaults `CARGO_TARGET_DIR` to this checkout's `target/`.
Install only after exact-source checks pass and the source is committed and clean:

```sh
rtk proxy bash ops/personal/mac-install.sh \
  --model /absolute/verified/isosyll-model \
  --rollback-binary /absolute/preserved/portable-v5/isosyll \
  --receipts /absolute/jsr/.agent/personal-install-UNIQUE
```

The helper validates embedded source/compiler/flags and the complete baseline
MANIFEST, installs a uniquely versioned executable in
`~/.local/share/isosyll/versions/`, and points `~/.local/bin/isosyll` to it.
The verified baseline is retained in `~/.local/share/isosyll/models/` and selected
through `~/.local/share/isosyll/model`. The previous portable v5 binary remains
available for rollback. The helper writes the rollback target in its receipts;
restore that target with a temporary symlink and `mv -fh` over
`~/.local/bin/isosyll`. Do not delete versioned executables or the baseline.

Build/install refuses under 24 GiB free or above 8 GiB of target artifacts.
Installation opens no microphone, imports no notes and starts no training.
Personal Mac data defaults to `~/Library/Application Support/isosyll/personal`.
Use `--personal-dir /absolute/isolated/qa` for fixtures; private directories are
0700 and data files 0600.

## Retained data and immutable datasets

Live recordings are outside the checkout at
`~/Library/Application Support/isosyll/personal/profiles/<profile>/audio/pcm16k/`.
Each microphone profile retains its own ledger and audio. Switching microphones,
leaving Train, restarting the app, exporting or Undo never deletes a durable WAV.
`On disk` includes withdrawn recordings; `Session` resets when a recording session
starts. Takes still within their Undo window are not durable yet: use normal `q`
to drain accepted pending takes before closing the app or exporting.

The microphone-profile overlay (`d`) shows the actual data and profile paths.
`personal profiles` is a read-only verified inventory, including exact PCM
seconds, WAV file bytes, active/withdrawn counts and explicit unavailable status.
It does not take a writer lease or reconcile journals.

`personal snapshot --profile PROFILE --id DATASET` now exports a portable dataset
to `<personal-dir>/datasets/PROFILE/DATASET/` by default, with an adjacent private
receipt under `<personal-dir>/receipts/PROFILE/DATASET.json`. The manifest and
receipt bind the original ledger and file hashes. Existing destinations are
refused; interrupted copies and failed runs remain on disk for inspection.
Raw recordings and prior datasets are never replaced or automatically cleaned.
Portable copies retain withdrawn/quality-excluded audio, while training tables
contain only eligible active clips. Retained WAV and eligible row counts can
therefore differ without data loss.

Keep data roots outside Git, `target/`, `.agent/`, and temporary directories.
The launcher and workflow helpers require absolute private paths outside the checkout.
Reserved accidental in-repo data roots are also ignored; Git ignore rules are not
a backup. Preserve the Mac source dataset after any transfer.

Personal audio, ledgers and snapshots stay on local disks or move explicitly to
the private xbabe3 filesystem over SSH. Never upload them to S3, other cloud
object storage, a release asset, or a public artifact. These helpers accept
absolute filesystem paths and a separate SSH host alias; URI/object-storage
destinations are refused. They create no audio archive or release upload.

## Capture and cancellation

Launch interactively from Terminal (RTK's capture proxy removes the required TTY):

```sh
/Users/bentaylor/jsr/ops/personal/launch-mic.sh
isosyll tui
isosyll tui --train --rate normal
```

The launcher uses this checkout's native executable and the installed verified
baseline, falling back to the preserved verified Mac baseline in the checkout.
`ISOSYLL_BIN` and `ISOSYLL_MODEL` explicitly override those paths. It starts
dictation; press F7/`t`, or pass `--train`, to arm personal recording.

`--train`, F7 or `t` arms prompted F7 recording. Ordinary live-microphone
dictation also enables passive F1 Live Learn by default; `--no-learn` disables
it and `L` toggles it. Tab/Shift-Tab preview the Train pane without arming its
prompted recording.
Wait for **ARMING** to become **READ** before speaking. **READ** requires a ready
device with stable hardware identity, an acknowledged prompt draw, and a source
fence covering native backlog, resampling and wake pre-roll. Early speech needs
a visible retry. **PROCESSING** keeps the prompt attached to the recorded take
while refinement finishes; changing views cannot relabel that audio.

Leaving Train cancels takes still in the Undo window and restores their prompts.
Completed takes matching above 30% accept automatically. Each prompt gets two
separate reads: `1/2` and `2/2`, then the next prompt. Both clips are retained
independently with their own recording IDs; prompt families and dataset splits
stay the same. The displayed match uses the greater of word and character similarity;
it is not acoustic confidence and does not select a winner between the two reads.
The original starter prompts remain available. The current prompt bank replenishes
continuously: `Left: ∞` identifies generated supply, and `e` cycles Auto Mix,
Questions, Minimal Pairs, Numbers, Contractions, Tech & CLI, Core, Error Drills,
and Personal Only. Personal Only is finite. The app also loads the profile's
`personal_bank.jsonl`. Preview questions without modifying a profile with
`isosyll personal bank-generate --category questions --count 20 --json`.
Read questions exactly as displayed; free-form answers do not have a verified
label. Generated prompt families preserve their deterministic data partition;
error drills are explicitly training-only. Saved and skipped identities remain
excluded across restarts. Both readings and Undo apply across refill boundaries.
`On disk` counts retained clips and `Session` counts this session's saves.
`Left` represents supply; it does not count every possible generated prompt.
Press `u` or Backspace to undo the last take and return to its prompt.
Speaking rate is telemetry rather than an acceptance gate. Speech bandwidth
changes on the same hardware are advisory and do not pause capture or exclude
accepted takes from training snapshots.
Ctrl-C and fatal failures discard unsaved takes. `q` stops new attempts, drains
eligible captured work and saves accepted pending takes; save failures exit with
an error. `u`/Backspace within the grace window cancels the take. After a durable
save, Undo withdraws the take from future datasets; its existing WAV and ledger
history remain retained. Never edit or rewrite a recording or corrupted ledger.

## Passive live learning

Launch `ops/personal/launch-mic.sh` for ordinary dictation with Live Learn.
Recognized utterances become private retained snippet WAVs and inbox records.
An offline teacher checks those snippets while listening continues. Only clips
passing the agreement and quality gates, or explicitly accepted/edited clips,
enter the training ledger. Pending, rejected and already admitted originals all
remain on disk; admission and Undo change eligibility rather than deleting audio.

`d` opens snippets, low-confidence issues and transcript differences. `D` opens
offline teacher models; `h` in that modal accepts a masked HF token when needed.
Existing model caches are discovered automatically. `--no-auto-pull` keeps the
session from downloading missing weights.

This is real-time training-data collection and labeling. Model optimization is
a separate bounded local adaptation run, and a verified model is selected on a
subsequent session. No optimizer or mid-utterance weight swap runs implicitly.
Explicit `--learn AUDIO` replay uses a separate file-source profile, never a
microphone profile.

## Recordings review and teacher checks

Press `s` in Train for the existing issue-ranked recordings table. Enter or
Space explicitly plays a selected training clip; selecting a row alone does not
start playback. The microphone is released after accepted work, refinements and
capture Undo windows drain. Models stay resident. Other views keep input parked;
`c` explicitly resumes recording and `p` resumes ordinary dictation. Playback
completion does not reopen input. Re-record and withdrawal retain the old WAV.
This table is separate from the planned random approve/reject listening workflow.

The native CPU teacher, pinned model location, verification and explicit watch
command are documented in [Native Mac teacher setup](teacher-mac.md). Installing
or launching the app does not start the teacher watcher or a GPU training run.

## Portable snapshots

```sh
rtk proxy isosyll personal profiles --json
rtk proxy isosyll personal snapshot --profile PROFILE --id SNAPSHOT --json
rtk proxy isosyll personal snapshot-verify /absolute/fresh-snapshot
rtk proxy isosyll personal snapshot-import /absolute/fresh-snapshot \
  --out /absolute/fresh-relocated-snapshot
```

Snapshots copy WAVs and preserve the original ledger, summary and split/rate/
session/microphone provenance. `audio_sha256` hashes decoded PCM; `wav_sha256`
hashes the WAV file. A versioned `MANIFEST.json` lists every content file.
Verification rejects links, escapes, undeclared files, duplicate IDs, invalid
16 kHz mono PCM16 format and hash/provenance mismatches. IDs must be single safe
names; existing destinations are refused. Interrupted transfers remain isolated
and cannot be admitted as verified snapshots. Imports preserve source bytes.

Importing personal text is a separate explicit action:

```sh
rtk proxy isosyll personal bank-import --profile PROFILE /explicit/file.md
```

The importer shares the profile writer lease with capture/export, deduplicates
existing prompts and preserves deterministic family splits. Never scan notes as
part of installation.

## Local Mac adaptation per microphone

Close the current capture session with `q` before making a snapshot. List its
verified microphone profiles, then run one local adaptation command:

```sh
rtk proxy target/aarch64-apple-darwin/release/isosyll personal profiles --json
ops/personal/adapt-mac.sh --profile PROFILE_ID --steps 120
```

The helper freezes an immutable snapshot, checks the exact float checkpoint and
tokenizer, measures baseline DEV WER, fine-tunes a unified normal/fast/turbo LoRA
model on training clips, exports a verified native candidate, and compares both
models on the same DEV clips. It explicitly uses the Mac CPU with four threads
by default. `--threads`, `--steps`, `--runtime-sec` and `--max-rss-gib` set finite
budgets; the supervisor watches only the process group it creates. It stops on
RAM, disk, wall-clock or monitor failure and retains every attempt. No process
on xbabe3 is started by this command.

Prerequisites are a built native `isosyll` and `ultra-engine-prepare`, PyTorch in
`ISOSYLL_TRAIN_PYTHON` (default `python3`), the complete verified native baseline,
and the exact H247 float master retained under
`~/Library/Application Support/isosyll/training-models/h247-step450/step450_ema.pt`.
The helper performs no download. `--base-checkpoint`, `--baseline`,
`--isosyll-bin` and `--prepare-bin` accept explicit local paths. It refuses cloud
URIs and data/model paths inside the checkout. A pre-existing snapshot can be
reused with `--snapshot ABSOLUTE_SNAPSHOT`; its microphone identity is checked.
Recordings can resume after the snapshot is frozen. Activation needs capture to
close again so the profile writer lease is available.

Runs remain under `<personal-dir>/adaptations/PROFILE_ID/RUN_ID/`. `STATUS.json`
shows the stage, `training/STATUS.json` shows completed optimizer steps and loss,
and `paired-eval/REPORT.json` records overall and per-rate intended-prompt WER.
References still need independent transcript checking before being described as
clean ground truth. DEV is never used for optimization, and sealed clips are
not decoded. Run IDs and generations are never overwritten or cleaned up.

Promote a candidate after its paired DEV comparison, or add `--activate` to the
adaptation command to request promotion after successful evaluation:

```sh
isosyll personal model-activate --profile PROFILE_ID \
  --evaluation /absolute/retained-run/paired-eval --rate all
```

Promotion binds a verified generation and evaluation to the exact speaker,
microphone hardware, capture chain and requested rate. It refuses a regression
or unsupported rate rather than replacing the selected model. The shared base
model remains unchanged, and prior generations and activation receipts remain
available. Deactivation changes only the profile pointer:

```sh
isosyll personal model-deactivate --profile PROFILE_ID --rate all
```

The next microphone launch automatically chooses a valid matching promoted
generation before loading both inference engines. It probes the selected device
without starting its stream, pins its stable hardware UID, and checks the full
capture identity again before acquisition. Same-name microphones do not share a
model. Ambiguous or corrupt bindings stop with an explicit error. Switching to a
different microphone requires a new session; a running session never changes
models mid-utterance. `--model DIR` pins that model, and `--no-personal-model`
or `--personal-model off` uses the fallback baseline. `--baseline-model DIR`
sets that fallback without disabling automatic microphone selection.

## Remote storage and preflight

The user approved a specific exception to the data-drive convention: personal
datasets and generations live privately under
`/home/ubuntu/.local/share/isosyll/personal-training`, capped at **8 GiB**, with
at least **22 GiB root free**. Do not broaden this exception or clean foreign data.
Use owned POSIX temporary directories for tests, never exFAT. Keep other models
and checkpoints on the existing data drive.

Install the reviewed Linux binary as `~/.local/bin/isosyll` (or set
`ISOSYLL_REMOTE_BIN`) after exact-fix `rtk just required` and full audit >=88 with zero caps
under an exclusive checkout claim. Provision a complete verified baseline at
`personal-training/baseline`, preserving final/, lm/ and tokenizer bytes. Run
`isosyll model verify --model` on both ends before proceeding.

Build the conversion helper in the existing Linux target tree:

```sh
rtk just pinned-cargo 1.95.0 build --locked --release -p ultra-engine --bin ultra-engine-prepare
```

`cuda-smoke.sh` uses that tree's `release/ultra-engine-prepare`, or an explicit
`ISOSYLL_PREPARE_BIN`; it never upgrades or recreates the CUDA environment.

```sh
rtk proxy bash ops/personal/remote.sh push /absolute/fresh-snapshot SNAPSHOT
rtk proxy bash ops/personal/remote.sh preflight SNAPSHOT
```

`push` reserves room for the incoming copy and verified import, refuses collisions
and leaves interrupted copies isolated. No automated removal is performed.
Both transfer directions pin rsync to SSH and ignore alternate rsync transport
environment variables. Keep private datasets outside release staging directories;
the personal workflow never invokes the generic release packaging helpers.
`preflight` verifies data, H247 checkpoint configuration/keys, canonical tokenizer
hashes/table/dimensions, separate RNNT/CTC vocabularies and LoRA target matches
before any optimizer is created. CUDA is explicit; CPU fallback is refused.

The master is immutable:

```text
/mnt/xbabe3-external/jsr/wer-push/H247/step450/step450_ema.pt
sha256 6f892e05beb69aac4d857eaac9087bfc5bc9b8ddfad162b267bf73f3a9c6b600
```

Training uses canonical `train.tokenizer.Tokenizer`, including its case handling
and blank-zero `piece_id + 1` mapping. Only `split=train` enters optimization;
dev/seal remain unchanged. Choose `--no-replay` explicitly or provide a verified
`--replay-snapshot DIR --personal-share 0.75`. An empty pool cannot claim 75/25
replay. Specify `--base-weights`, `--export-weights` and `--export-wise-alpha`;
saved interpolation candidates do not establish evaluation results.

## Leased smoke and model return

Run this only with an exclusive source checkout claim and an available trainer
lease. Existing GPU jobs are never stopped. If unavailable, record GPU validation
as pending and finish the Mac work.

```sh
rtk proxy bash ops/personal/cuda-smoke.sh \
  /home/ubuntu/.local/share/isosyll/personal-training/SMOKE_SNAPSHOT \
  /home/ubuntu/.local/share/isosyll/personal-training/baseline \
  /home/ubuntu/.local/share/isosyll/personal-training/generations/SMOKE_ID \
  /home/ubuntu/.local/bin/isosyll
```

The smoke uses an isolated permitted fixture, one step, batch one, utterance <=5 s,
wall time <=180 s and VRAM <=20 GiB. It does not authorize long training or model
promotion. Keep its resource receipts, exported model hashes and load results.
Generations start with the entire verified baseline and replace only root
acoustic assets. A fresh MANIFEST and Rust verification/load smoke are required;
final/, lm/ and tokenizer assets must remain byte-identical. POLICY.json is
informational. Return and select a model explicitly:

```sh
rtk proxy bash ops/personal/remote.sh pull SMOKE_ID /absolute/fresh-generation
isosyll tui --model /absolute/fresh-generation
```

Keep receipts in a new ignored `.agent/` task directory: exact commit/tree,
binary/compiler/model hashes, commands, tests, resource measurements, portable
round-trip proof, PTY tiers/views/sizes/monochrome/resize/restoration, ordinary
dictation parity with Train never armed, launch commands and blockers. Validate
the current tier/governor cadence; legacy fixed-50-ms observations are not proof.
Stop on identity, integrity, tokenizer, association, load, audit or resource
failure. Completion requires the installed Mac command, isolated capture/export,
intact portable transfer and returned loadable generation. GPU proof stays
explicitly incomplete until the reserved smoke passes.

## Bounded training and private WER evidence

Use `remote.sh export PROFILE [DATASET_ID]` to make a durable verified portable copy
and adjacent identity receipt, then `remote.sh push DATASET_PATH DATASET_ID` to copy
it over the existing SSH connection. The source, incoming copy and verified remote
dataset remain retained. Use a new ID for new data; no sync stage deletes old files.

`train.sh DATASET_ID RUN_ID --steps N --runtime-sec N --baseline ABS --binary ABS
--prepare-bin ABS` runs only on xbabe3 under the trainer lease, with explicit finite
budgets, a fresh run ID, the existing CUDA environment, and no automatic activation.
Check `train.sh --help` for supported rate options. Training never consumes dev or
sealed rows. Storage limits include retained `.generation-*` work directories,
diagnostics, checkpoints and published candidates. No failed run is automatically
removed. A hard kill can leave the last acknowledged status incomplete, and a run
interrupted before its final checkpoint can lose uncheckpointed training progress.

For an initial frozen dev measurement, or a paired comparison after training:

```sh
isosyll personal evaluate --snapshot DATASET_PATH --baseline VERIFIED_BASELINE \
  --out /absolute/personal/evaluations/baseline-UNIQUE
isosyll personal evaluate --snapshot DATASET_PATH --baseline VERIFIED_BASELINE \
  --candidate VERIFIED_ADAPTED_MODEL --out /absolute/personal/evaluations/paired-UNIQUE
```

This command decodes only eligible dev clips, verifies owned PCM before inference,
and records the frozen dataset, models, executable and live decoder policy before
writing private predictions and Rust `ultra-eval` scores. Session/family clustering
keeps repeated readings dependent; limited cluster evidence is labeled explicitly.
Sealed clips are not decoded, and training-set WER is not used as held-out WER.

These references are the intended prompt text. The >30% acceptance rule can retain
misread words, so results are labeled **intended-prompt WER**, not a claim that every
reference was independently verified. Confirm references independently before
calling a set clean ground truth. Compare baseline and candidate on the same frozen
references and policy. Adaptation replaces root/live acoustics; `--mode final` uses
the preserved separate final model and cannot demonstrate adaptation gains.
