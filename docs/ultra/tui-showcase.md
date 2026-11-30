# FLOW showcase and training instrumentation

Run `isosyll tui --showcase` for the full-width FLOW overview, or press **F9** in an existing session. This explicitly selects V5 Cinema, Ocean colors and no automatic Night view. Recognition, capture, voice control and personal-data saving retain their existing policies. Add `--true-color` only for an RGB-capable terminal whose SSH environment does not advertise `COLORTERM=truecolor`.

FLOW puts the observed waveform, model gate, 80-bin frontend mel, captured attention, sampled encoder summaries and first-observed words on one bounded source-sample timeline. The window starts at eight seconds; **+/-** zoom from two to twenty seconds. **F1** returns to Cockpit. **F2/F3** select X-Ray/Lens and request their observation tier; **Up/Down** scroll X-Ray stages. **Space** freezes the display, **S** exports its styled buffer as SVG, and **q** finishes normally.

The waveform has explicitly labeled display gain; input dBFS remains native. Mel uses centered 10 ms display buckets around the actual 25 ms analysis-window centers, including endpoint and idle resets. Missing model observations remain blank during sleep or loss of visual packets. Encoder fields are sampled chunk summaries over nominal decoded encoder-frame intervals, not saved raw activations. The live source cursor and missing columns remain explicit. Attention is an actual captured kernel distribution; the strip maps its lookback relative to the observation time. Word chips show when each provisional word was first observed, not forced-aligned acoustic token times or calibrated confidence. Corrected suffixes replace earlier word observations while unchanged prefixes retain their times.

Requested Cinema is an upper bound: the governor may lower effects, sampling or FPS. Header and resource metrics expose effective policy. Monochrome and reduced-motion settings are preserved. V0 remains transcript-only. Larger terminals expose more lanes; compact terminals retain readable transcript and controls.

## Training view

F7 Train on terminals at least 105 columns by 32 rows adds measured waveform/mel and profile rate-mix bars at V2 or higher. The prompt remains the reading focus. Smaller terminals and V0 retain the compact prompt layout. Training remains explicitly opt-in through F7/t or `--train`.

Rate bars count collected profile examples. They are not recognition accuracy or frozen-panel coverage. The observed probe-error sparkline covers accepted probe clips; it is not a trained-model learning curve. No training job, score improvement or model activation is implied by this display. Missing audio/mel and initialization errors are stated directly.

## Verification

`cargo test --locked -p isosyll` covers timestamp gaps, delayed packets, bounded retention, word revisions, tier accessibility, complete X-Ray stage access, resize layouts and monochrome parity. `cargo test --locked -p ultra-frontend --test trainer_mel_clock` checks the read-only frontend sample clock across irregular input, resets and buffer compaction.

Set `ISOSYLL_RENDER_ARTIFACTS` to an absolute directory when running renderer tests to export SVG/text/provenance fixtures. These are deterministic synthetic appearance witnesses, not live accuracy or performance evidence. Also capture an actual PTY session and compare final text across visual settings before treating the feature as runtime-qualified.

## Preview provenance

FLOW below is an actual styled terminal frame exported with **S** while the released INT8 model replayed generated English speech. This debug-build capture illustrates appearance; its displayed CPU, memory and timing are not release performance claims.

![FLOW during generated-speech replay](images/flow-showcase.png)

Training below is a deterministic synthetic renderer fixture. It demonstrates layout and chart semantics, not a real user's microphone or training accuracy.

![Training instruments with synthetic fixture data](images/training-instruments.png)

Preview images are generated artifacts. FLOW originates from the **S** completed-frame export, rendered with `rsvg-convert`; Train originates from `ISOSYLL_RENDER_ARTIFACTS=/absolute/output cargo test --locked -p isosyll rich_train_band_contains_measured_audio_mel_and_profile_rate_mix` and its `train-rich-160x48.svg`, rendered with `rsvg-convert`. Preserve those provenance labels when replacing images.
