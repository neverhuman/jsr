#!/usr/bin/env bash
# Explicit local snapshot, CPU fine-tune and held-out DEV comparison.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd -P)
export PYTHONPATH="$repo/python/ultra"
exec "${ISOSYLL_TRAIN_PYTHON:-python3}" -m personal.mac_adapt "$@"
