#!/usr/bin/env bash
# Runs the last within-day conditions in one recorded run through the Python driver (each condition and
# seed recorded on its own under $RUN_DIR/<condition>/; a failure cannot block the merged metrics.json).
# C6 is not in the list: not run (too slow on CPU, MPS crash; PLAN Changes, amendments 1-2).
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python -I src/run_conditions.py --protocol within --jobs 6 \
  --only C5-hgb,C8-day-plus-residual,C1-plsr-prep-F1,C7-svr-F1s,C7-svr-F3
