# Mushroom dry matter from Vis-NIR hyperspectral imaging — reproducible pipeline

Predicts the oven dry matter (g/g) of 250 button mushrooms from Vis-NIR spectra and hyperspectral cubes,
and tests honestly whether any method beats "recognise the storage day, output that day's mean" on a day
the model has never seen (leave-one-day-out) and within each day. The pre-registered plan is `PLAN.md`;
the data audit is `audit/AUDIT.md`; every result with its run id is in `RESULTS-RAW.md`.

All code in `src/` (and `audit/audit.py`) was written from scratch for this study.

## Hardware and run time

- Used: Apple M3 MacBook (8 cores, 16 GB RAM), macOS 14.5, CPU only, every fit single-threaded,
  8 fits in parallel. The GPU is not used (determinism).
- Disk: about 10.3 GB for the data + about 0.2 GB for features and outputs.
- Measured run times per step: see "Run times" at the end (from the recorded runs).

## Install (pinned environment)

```bash
uv venv --python $(cat .python-version)          # Python 3.13.14
uv pip sync --python .venv/bin/python requirements.lock   # exact versions, with hashes
# or: python3.13 -m venv .venv && .venv/bin/pip install --require-hashes -r requirements.lock
```
`requirements.in` holds the direct pins; `requirements.lock` the full set with hashes.

## Get the data (not in the repository)

```bash
.venv/bin/python -I src/fetch_data.py            # downloads Zenodo 8362947 (CSV) and 10302438 (5 cubes, ~10.3 GB)
.venv/bin/python -I src/fetch_data.py --verify   # only verify existing files
```
Files go to `data/` (or `$DATA_DIR`): `data/SpectroFood_dataset.csv`, `data/cubes/Mushroom_1.mat … Mushroom_5.mat`.
Each file must match both the MD5 published by the Zenodo API and the SHA-256 in `checksums/inputs.csv`;
a mismatch stops the pipeline. Downloads resume. If Zenodo is unreachable, the saved API records in
`checksums/zenodo_record_*.json` supply the published MD5s.

| file | bytes | MD5 (Zenodo) |
|---|---|---|
| SpectroFood_dataset.csv | 2974737 | 15327c7fb3d5fe10231735a286629715 |
| Mushroom_1.mat | 2197137520 | 2aa6480f051b34f8adc35d46d2e574a1 |
| Mushroom_2.mat | 2218250704 | 8c5db150def4c072639eac4d7c5403fa |
| Mushroom_3.mat | 2306873200 | 5fa29279aeb555a1594c7e1ad073bf19 |
| Mushroom_4.mat | 2073934576 | a336e2a56f19449c4e328aaabdd4a720 |
| Mushroom_5.mat | 1458065104 | dbdbdda6f9f6d1fa14c75f2ddb89513d |

## Run everything (one command)

```bash
./run_all.sh                 # fetch -> audit -> splits -> features -> fits -> analysis -> index
./run_all.sh fits analysis   # or any steps, in the order given
JOBS=4 ./run_all.sh          # fewer parallel fits
```

| step | script | what it does | writes |
|---|---|---|---|
| fetch | `src/fetch_data.py` | download + verify both Zenodo records | `data/`, `outputs/fetch_verification.json` |
| audit | `audit/audit.py` | data audit; near-duplicate groups; cube↔row map; masks | `audit/mushroom_groups.csv`, `audit/masks.npz`, … |
| splits | `src/splits.py` | all folds and the 20 configurations per method | `splits/*.csv`, `splits/heldout_lists.md`, `configs/*.json`, `splits/SHA256SUMS` |
| features | `src/cube_features.py` | label-free cube features (F1, F1s, F3) and 25 pixel spectra per mushroom | `features/cube_features.npz`, `features/pixel_samples.npz` |
| check | `src/check.py` | Stage 1 implementation check (not part of `all`) | `outputs/check/stage1.json` |
| fits | `src/run_conditions.py` → `src/fit.py` for every line of `src/conditions.py` (Python driver, each condition recorded on its own; wave 2 = C8 under leave-one-day-out, which reads B1's output) | nested CV, outer folds scored once | `outputs/fits/<name>__<protocol>__s<seed>.json`, `outputs/logs/` |
| analysis | `src/analysis.py` | selection rule, metrics, bootstrap, Holm, bars, figures | `outputs/analysis.json`, `outputs/tables/*.csv`, `outputs/figures/*.png` |
| index | `src/number_index.py` | map every table number to file/row/column | `outputs/number_index.csv` |
| (rerun check) | `src/compare.py ORIG CLEAN` | compare two runs | `outputs/REPRODUCIBILITY-CHECK.md` |

One fit alone: `.venv/bin/python -I src/fit.py --name C1-plsr-prep --method C1 --protocol lodo --features F0 --seed 0`.

## Seeds, splits and determinism

- Seeds: split seed 0 (leave-one-day-out has no randomness); within-day fold seeds 0, 1, 2; configuration
  sampler seed 0; model seeds as in PLAN §7 (CARS and CNN: 0, 1, 2). `PYTHONHASHSEED=0`.
- Every numeric library is pinned to one thread (`src/common.py` sets `OMP/OPENBLAS/VECLIB/MKL_NUM_THREADS=1`
  before numpy loads); torch uses 1 CPU thread, `manual_seed`, `use_deterministic_algorithms(True)`.
- Splits, folds, held-out samples and configurations are files, hashed in `splits/SHA256SUMS`.
- Expected agreement on the same machine: exact. On another machine: input checksums, split/config files,
  the selected configuration per fold and every verdict must be identical; metrics within 1e-9 g/g
  (numpy/scikit-learn) and 1e-4 g/g (CNN), PLAN §13.

## Which file backs each number

`outputs/number_index.csv` lists every number in `outputs/tables/*.csv` with its file, row and column.
The headline numbers of the report map as follows:

| number in RESULTS-RAW.md | file | row / key |
|---|---|---|
| H1: Δ pooled RMSE headline − B1, CI, p, Holm p, days won | `outputs/tables/hypotheses_primary.csv` | hypothesis=H1: delta, ci_low, ci_high, p_one_sided, p_holm, days_won |
| H2: mean log MSE ratio vs B2, CI, p, days won | `outputs/tables/hypotheses_primary.csv` | hypothesis=H2 |
| Per held-out day RMSE, bias, B1 RMSE, Δ and CI, selected method, training range | `outputs/tables/headline_lodo_per_day.csv` | day=… |
| Within-day RMSE, MSE ratio, R², r per day | `outputs/tables/headline_within_per_day.csv` | day=… |
| Selected method per fold | `outputs/tables/selection.csv` | protocol, seed, fold |
| Pooled RMSE / RPD / SEP of headline and B1, oracle day mean | `outputs/analysis.json` | lodo.headline_overall, lodo.b1_overall, lodo.oracle_day_mean_loo |
| Bars 1–3, SEL needed | `outputs/tables/bars.csv` | single row |
| Secondary family (each C vs B1 / B2, Holm) | `outputs/tables/secondary_family.csv` | condition, protocol |
| H3 cube-feature tests | `outputs/tables/h3_cube_features.csv` | learner, test, protocol |
| H4–H6 | `outputs/tables/literature_family.csv` | hypothesis, protocol |
| Leaderboard (not for choosing) | `outputs/tables/leaderboard_not_for_choosing.csv` | condition |
| Label check per block | `outputs/tables/label_check.csv` | day=… |
| Sensitivity, seed spread | `outputs/analysis.json` | sensitivity.*, seed_spread.* |
| Reproducibility | `outputs/REPRODUCIBILITY-CHECK.md` | written by `src/compare.py` |

Every number is also in the analysis run's ledger entry (`runs/<id>/metrics.json`, copied to `outputs/analysis_metrics.json`).

## Run times

Measured on the Apple M3 (8 cores) on 29 Nov 2026, from the recorded runs. Wall times of the fits were inflated by other work on the machine (load average about 80 at times), so the single-thread figures from the Stage 1 check are the better guide.

| step | measured |
|---|---|
| fetch / verify 10.3 GB | about 30 s of hashing when the files are present (audit hashing took 25.7 s) |
| audit | under 1 minute |
| splits + configs | 2.9 s |
| cube features | 38 s (all 5 cubes, one at a time, about 2.2 GB RAM peak) |
| fits | most conditions take seconds to minutes single-threaded (C3a GPR within-day 519 s, B1 within-day 56 s). The linear SVRs (liblinear) are the long pole: several minutes each on an idle core, hours when the machine is loaded |
| analysis (10,000 bootstrap resamples) | under 1 minute once the fits exist |
| whole pipeline | **estimate, not measured:** about 1–2 hours on an idle 8-core Mac, from the step times above. The one measured end-to-end run (the clean-copy rerun, 08:42 to about 15:20 on 29 Nov 2026) ran on a heavily loaded machine and is not a fair timing. |

The 1D-CNN (C6) is not part of the pipeline: see PLAN.md amendments 1–2.
