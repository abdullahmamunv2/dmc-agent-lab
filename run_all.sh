#!/usr/bin/env bash
# One command, raw Zenodo files -> final tables and figures (PLAN §13).
#   ./run_all.sh            run every step in order, stop at the first failure
#   ./run_all.sh <step>     run one step: fetch | audit | splits | features | check | fits | analysis | index
# Environment: PY (default .venv/bin/python), JOBS (parallel fit processes, default 8),
#              DATA_DIR (default data/; the cubes are read from $DATA_DIR/cubes).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
JOBS=${JOBS:-8}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0
LEDGER_RUN_DIR=${RUN_DIR:-}
unset RUN_DIR                      # sub-steps write no ledger files; only the last step reports
mkdir -p outputs/logs

fetch()    { "$PY" -I src/fetch_data.py; }                 # downloads what is missing, verifies MD5 + SHA-256
audit()    { AUDIT_SKIP_HASH=1 "$PY" -I audit/audit.py > outputs/logs/audit.log; }   # regenerates group file + masks
splits()   { "$PY" -I src/splits.py; }
features() { "$PY" -I src/cube_features.py; }
check()    { "$PY" -I src/check.py > outputs/logs/check.log; }
fits() {                            # wave 2 (C8 under LODO) reads B1's wave-1 output
  for w in 1 2; do "$PY" -I src/run_conditions.py --wave "$w" --jobs "$JOBS"; done
}
analysis() { "$PY" -I src/analysis.py > outputs/logs/analysis.log; }
index()    { RUN_DIR="$LEDGER_RUN_DIR" "$PY" -I src/number_index.py; }

STEPS="fetch audit splits features fits analysis index"
if [ $# -ge 1 ]; then STEPS="$*"; fi
for s in $STEPS; do
  echo "== $s  $(date '+%H:%M:%S')"
  t0=$(date +%s)
  "$s"
  echo "== $s done in $(( $(date +%s) - t0 )) s"
done
