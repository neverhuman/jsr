# Python Training & Data Surface (`python/ultra/`)

Exception record: [docs/exceptions/2026-11-20-python-ultra-training.md](../docs/exceptions/2026-11-20-python-ultra-training.md) (`EXC-2026-11-20-python-ultra`, expires `2027-06-30`).

## Owns
- Offline PyTorch transducer training, losses, quantisation-aware training, personal multi-rate fine-tuning (`python/ultra/personal/`), dataset preparation, and model bundle export tooling (`python/ultra/tools/`).
- Trainer unit and contract tests under `python/ultra/tests/`.

## Forbidden
- Owning product truth, streaming inference runtime, release scoring, `ultra.receipt/v1` receipts, or release gates (all owned exclusively by Rust under `crates/`).
- Serving HTTP/RPC requests or shipping Python runtime dependencies inside `isosyll` binaries.
- Mutating generated contract zones (`contracts/events/*.schema.json`) directly.

## Proof Lane
- Narrow proof: `just pytest` (`.venv/bin/python -m pytest -q python/ultra/tests` or `bash ops/ci/pytest-light.sh`).
- Full push gate: `just required`.
