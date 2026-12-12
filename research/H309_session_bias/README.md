# H309: session lexical memory (`--session-bias`) on real sessions

**Status:** `PRE-REGISTERED`. No decode has run yet.

- [`PREREG.md`](PREREG.md): question, fixed inputs, session/order rules, the two arms, gates K1–K4.
- [`tools/run_sessions.py`](tools/run_sessions.py): decodes one session per `isosyll transcribe` process, in time
  order, and writes ultra-score input.

Opt-in flag only. The default decoding path, the model and the release gates are untouched.
