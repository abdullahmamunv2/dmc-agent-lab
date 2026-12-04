#!/usr/bin/env bash
# Waits until every fit listed by src/conditions.py has its output file, then runs the analysis (Stage 5)
# and the number index. Used by the agents so the analysis starts as soon as the last fit lands.
set -euo pipefail
cd "$(dirname "$0")/.."
need=$(.venv/bin/python -I src/conditions.py | awk '{print "outputs/fits/"$1"__"$3"__s"$5".json"}')
while true; do
  missing=0
  for f in $need; do [ -f "$f" ] || missing=$((missing+1)); done
  echo "RUN_PROGRESS $(( $(echo "$need" | wc -l) - missing ))/$(echo "$need" | wc -l) fit"
  [ "$missing" -eq 0 ] && break
  sleep 30
done
.venv/bin/python -I src/analysis.py
cp "$RUN_DIR/metrics.json" outputs/analysis_metrics.json
RUN_DIR= .venv/bin/python -I src/number_index.py
