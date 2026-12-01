# Teacher queue and personal WER readiness

`ultra-teacher` is a separate CPU inference command. TheWhisper large-v3-turbo is
the currently implemented/downloaded backend on xbabe3; the leaderboard also
lists models whose inference backends are not implemented. A zero-error public
sample demonstrates that sample only. It is not the WER of your speaker dataset.

## Safe inputs and collection

`--profile` is the existing native directory containing `ledger.jsonl` and
`audio/pcm16k/`: `<personal-root>/profiles/<PROFILE_ID>`. It is not a profile ID,
the personal root, or an immutable portable dataset. Queue, check and spot-check
reject portable manifests before writing sidecars. No command imports personal
audio automatically. Preserve immutable Mac exports and original recordings.

Queue/check/watch and spot-check inspect only active **Train** recordings.
Ledger bytes, chain and PCM identity are checked before inference. Malformed,
uncertain or changing input fails closed without repair. The one-worker lock
and content-addressed cache prevent duplicate collection work; precision and
prompt identity must match. A cache corruption error requires inspection, never
a silent reset. Model probabilities are raw model probabilities, not independently
validated acoustic confidence or proof the prompt was spoken correctly.

```sh
ultra-teacher queue --profile /ABS/PERSONAL/profiles/PROFILE_ID \
  --model thewhisper-large-v3-turbo --precision int8 --threads 4 --watch
```

Weights stay under `/mnt/xbabe3-external/jsr/teacher-models`. Run
`ultra-teacher verify-model thewhisper-large-v3-turbo` for a read-only full hash check. Before loading,
the command verifies the pinned revision and retained manifest against every
model asset. This detects changes relative to that retained identity; it does
not add independent upstream authenticity. Do not regenerate the manifest to
accept a changed file.

## Development measurements

```sh
ultra-teacher benchmark --profile /ABS/PERSONAL/profiles/PROFILE_ID \
  --models thewhisper-large-v3-turbo --precision int8 --split dev
```

The default split is dev. Sealed evaluation is a separate explicit action:
`--split seal` or `--split held-out` requires `--allow-sealed-evaluation`.
`all` includes training data and is diagnostic, not held-out WER.

References are **intended prompts**, not independently verified transcripts.
Teachers are freshly decoded for benchmarks; collection-cache predictions are
not reused or written. Without `--isosyll-model`, the Isosyll row uses historical
recorded hypotheses. With that option, it uses raw acoustic-engine decoding.
These reports are exploratory diagnostics: they do not freeze the complete executable,
model-manifest and clip/ledger identities required for promotion evidence.
Neither is a qualified comparison against Isosyll's complete product live
policy. Use the policy-pinned personal evaluator for claims about an adapted
product model. Confidence intervals group linked recording sessions and prompt
families; sparse evidence is labeled limited.

Reports are created privately without overwriting prior results. No model is
activated, no WAV is deleted, and no GPU training is started by these commands.

## Mac and xbabe3 integration status

Do not replace a Mac build with current main solely to obtain focus banks or
teacher review. Preserve its exact ledger/retention fixes and qualified launch
behavior during deliberate integration. A merged PR or passing Linux suite does
not establish the installed Mac binary's feature set.

Before personal training: install matching qualified executables, verify a frozen
dataset transfer outside Git, verify the complete baseline/checkpoint, acquire
the trainer lease, and check current GPU availability. Teacher CPU inference can
work while a CUDA GPU is busy; CUDA fine-tuning must wait for its own reservation.
Portable datasets are accepted by the training pipeline, but must never be passed
to the mutable native-profile teacher queue. No automatic portable-to-profile
conversion is supplied by this command.
