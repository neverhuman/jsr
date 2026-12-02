# Native Mac teacher setup

The CPU teacher is separate from the Isosyll microphone application. Its native
Whisper backend uses the Apple silicon CPU; it does not require CUDA, MLX, or a
replacement of the installed Isosyll baseline. No teacher operation starts
capture or activates an adapted model.

From the checkout, use the explicit helper:

```sh
rtk proxy ops/personal/teacher-mac.sh --help
rtk proxy ops/personal/teacher-mac.sh build
rtk proxy ops/personal/teacher-mac.sh list
rtk proxy ops/personal/teacher-mac.sh verify
```

Coordinate the build with other checkout users. The build uses pinned Rust
1.95.0, `aarch64-apple-darwin`, native CPU optimization, and thin LTO in the
checkout's existing `target/`. It checks at least 24 GiB free and a target size
at most 8 GiB before and after building; failed admission never removes files.
The resulting executable is
`target/aarch64-apple-darwin/release/ultra-teacher`. `ULTRA_TEACHER_BIN` may select
an explicit absolute executable; no PATH-installed fallback is used.

The preferred local model root is `~/.local/share/isosyll/teacher-models`, beside
the student model. Existing caches under
`~/Library/Application Support/isosyll/teacher-models` are discovered without
moving or downloading them again. A mounted xbabe3 external drive keeps
`/mnt/xbabe3-external/jsr/teacher-models`. An explicit `--models-dir` takes
precedence over `JSR_TEACHER_MODELS_DIR`, then the platform default. Weights
belong outside the checkout and `target/`. The helper does not download weights.
`list` reports cache presence, while `verify` checks all retained manifest hashes;
cache presence alone does not establish integrity or inference quality.

The provisioned Whisper cache is pinned to
`TheStageAI/thewhisper-large-v3-turbo` revision
`2495b5a00a3bafe2f9320f99ca8913201f6a7b91`. Its nine declared assets include the
supported `vocab.json` plus `tokenizer_config.json` tokenizer alternative; absence
of the preferred `tokenizer.json` is valid for this cache. The retained
`MANIFEST.sha256` digest is
`b1e66637dc2b2e558eda3e808180aedb29f08d6ff0c4937671094070bfbad69c`.
Full file verification establishes consistency with that pinned retained
identity, not independent upstream authenticity. Preserve the manifest and
original assets; do not regenerate hashes to accept a change.

Watching is a separate explicit command, after selecting an existing native
profile:

```sh
rtk proxy ops/personal/teacher-mac.sh watch PROFILE_ID --threads 4
```

The default input is
`~/Library/Application Support/isosyll/personal/profiles/PROFILE_ID`, containing
`ledger.jsonl` and `audio/pcm16k/`. `--personal-dir` or `ISOSYLL_PERSONAL_DIR`
changes the personal root. Immutable exported datasets are not queue inputs.
The native command validates the ledger and audio identity before loading the
model or writing sidecars. Watch processes active Train recordings only and
stores separate teacher sidecars; Ctrl-C stops the worker. It does not score
held-out clips, benchmark, play audio, run GPU training, or arm recording.

See [teacher readiness](teacher-readiness.md) for cache semantics and the limits
of exploratory benchmark reports. Intended prompts are not independently
verified transcripts, and raw teacher probabilities are not calibrated acoustic
confidence. Building and verifying the cache do not qualify speaker WER.
