#!/usr/bin/env bash
# Stage 6 (PLAN §13): fresh copy of the code inside the study folder, fresh pinned environment, the whole
# pipeline from the raw files (data read in place through symlinks, re-verified by fetch_data.py),
# then src/compare.py original vs clean -> outputs/REPRODUCIBILITY-CHECK.md.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf _clean_rerun
mkdir _clean_rerun
rsync -a --exclude data --exclude outputs --exclude runs --exclude .venv --exclude features \
  --exclude _clean_rerun --exclude .git --exclude 'scratch*' ./ _clean_rerun/
mkdir -p _clean_rerun/data
ln -s ../../data/SpectroFood_dataset.csv _clean_rerun/data/SpectroFood_dataset.csv
ln -s "$(readlink data/cubes)" _clean_rerun/data/cubes
cd _clean_rerun
uv venv --python "$(cat .python-version)" .venv
uv pip sync --python .venv/bin/python requirements.lock
.venv/bin/python -V
JOBS=${JOBS:-6} ./run_all.sh fetch audit splits features fits analysis index
cd ..
while [ ! -f outputs/number_index.csv ]; do sleep 30; done   # the original analysis + index must be finished
sleep 10
.venv/bin/python -I src/compare.py . _clean_rerun
