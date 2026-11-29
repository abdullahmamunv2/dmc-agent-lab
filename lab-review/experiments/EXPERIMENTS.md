# Pre-registered model comparison, mushroom DMC: where it stands (interim)

Research Engineer, 28 Nov 2026. Protocol: `lab-review/PROTOCOL.md` (not changed). Ledger: `lab-review/experiments/runs/`. Code: `lab-review/experiments/scripts/`.

## Status

**Interim, not final.** 80 of the 90 main runs are finished: 8 of 9 candidates, both protocols, all 5 seeds. The 10 CNN runs are still training on CPU, which takes hours. Every later stage is already queued in the ledger, in protocol order, and starts by itself when its inputs exist:

| Stage | Run | Starts when |
|---|---|---|
| analysis (selection + tests) | `r20261128-062311-7da7` | all 90 CV runs have finished |
| permutation, within day | `r20261128-064132-476e` | `frozen/selected.json` exists |
| permutation, global | `r20261128-064943-8b83` | `frozen/selected.json` exists |
| holdout, opened once | `r20261128-064946-e42b` | both permutation runs have finished |
| ablation, then compile `out/final_results.md` | `r20261128-064950-74f0` | the holdout has finished |
| four-nines sensitivity | `r20261128-063335-20f7` | running now |

The holdout is still sealed. The usefulness bar has been confirmed (see below), so the only thing holding the holdout is the analysis.

The tables below come from an **interim summary** run, `r20261128-060748-188f`. It is descriptive only: it writes nothing to `frozen/` and does not feed the holdout. It covers the six finished candidates. Its "selection" is not the study's selection, because random forest, boosting and the CNN can still change it.

## Setup and checks

- **Setup**, run `r20261128-054554-6cb4`. The data hash matches the audit's file. Twin groups are connected components above the team's correlation threshold on raw spectra (`twin_r_threshold` in `protocol_settings.json`): 104 groups in all, 29 of them with two or more rows, covering 175 rows.
  - The holdout is 50 rows, exactly 10 per block, made of whole twin groups only. No group crosses the boundary (`holdout_groups_crossing` = 0).
  - Frozen files: `frozen/twin_groups.csv`, `frozen/holdout_ids.csv`, `frozen/setup.json`. `setup.json` holds the full hashes.
- **Implementation checks**:
  - `r20261128-054802-3cb7`: the 8 non-CNN candidates × 2 protocols, 1 outer fold, 2 configurations. All passed, and the code asserts that no test index or twin group appears in training.
  - `r20261128-054805-3a78`: the CNN on CPU, passed.
  - `r20261128-054808-4ce0` and `r20261128-055017-7f51`: the CNN on MPS. Both aborted with a Metal NSException in this sandbox.
  - `r20261128-055049-7702` (timing): one 100-epoch CNN fit takes about 10 s on CPU, and more threads do not help.

## What surprised me: the twin rule chains half the development set into one group

The protocol's twin rule (connected components above `twin_r_threshold` on raw spectra) produces one group of 96 rows. It spans blocks 2–5, and all 96 rows are in the development set (diagnostic run `r20261128-054632-b648`).

- **Protocol A.** In every seed, one of the five outer folds holds 104 of the 200 development rows, and the smallest holds 24. That one fold is close to "leave the high-DMC cluster out", so Protocol A is pessimistic and uneven. Its fold RMSEs vary widely (fold SD ≈ 0.04–0.05 g/g), and the pooled RMSE per seed sits well above the mean fold RMSE.
- **Protocol B.** Seven twin groups span blocks. To keep twin groups from crossing a train/test boundary, a training part drops every row whose twin group has a member in the held-out day. That cuts training to 73–98 rows when day 2, 3, 4 or 5 is held out (160 for day 1).
- **Comparison with the stricter four-nines rule used in the audit.** It would give a largest group of 3 rows, with no group spanning blocks.

**Decision (Lumi, then the person, 28 Nov):** the main result stays on the protocol rule as run. The four-nines rule is a declared sensitivity analysis: run `r20261128-063335-20f7`, Protocol A, all 9 candidates, seeds 0 and 1 (2 of 5 seeds, for CPU time), same search, budget and code. It is reported separately and never feeds the selection.

## Usefulness bar (confirmed by the person, 28 Nov)

- U1: Protocol B interior RMSE at most 3 DM points. U2: Protocol A RMSE on fresh mushrooms (days 1–3) at most 2 DM points. U3: C1 and C2 hold. These are the pre-registered values; the person confirmed them, so they are no longer the planner's pick.
- Secondary label only, never used for selection or the verdict: whether fresh-range RMSE is at most 1 DM point ("fruit DM NIR level"; literature context, Walsh 2024 mango).
- The holdout RMSE is reported in g/g and DM points, so anyone can apply a different bar.

## Data-quality finding: byte-identical spectra with different dry matter

Run `r20261128-061222-4505` compared the spectrum text of every row in the CSV. It found exactly 6 sets (13 rows), all on consecutive IDs, each byte-identical (`all_sets_match_claimed` = 1):

| Set | DM values (g/g) | DM range |
|---|---|---|
| M18 / M19 | 0.0713 / 0.0624 | 0.0089 |
| M77 / M78 | 0.1163 / 0.0938 | 0.0225 |
| M88 / M89 | 0.0897 / 0.0973 | 0.0076 |
| M175 / M176 | 0.3042 / 0.2849 | 0.0194 |
| M230 / M231 | 0.8598 / 0.8538 | 0.0060 |
| M248 / M249 / M250 | 0.8686 / 0.8476 / 0.8502 | 0.0210 |

Two spectra that match to the last digit are not two measurements of two mushrooms. Most likely a spectrum was copied onto the neighbouring row (or the labels are shifted). Either way, any model must give these rows the same prediction, so their DM differences are irreducible error for every model. They are kept in the main study, as the protocol says. They sit in the same twin group, so they never straddle a train/test split, and 2 of the 13 rows are in the holdout. No sensitivity run without them was made. Only the data authors can say which value is right.

## Interim leaderboard (6 of 9 candidates; run `r20261128-060748-188f`)

RMSE is in g/g (×100 = DM percentage points). Protocol A has 25 folds (5 seeds × 5). Its interval is the corrected repeated-CV interval, (1/25 + 1/4)·s² with t on 24 df.

| Model | A: mean fold RMSE | A: 95% interval | A: R² | A: RMSE days 1–3 | A: ρ day 4 | B: interior RMSE (days 2–4) | B: 95% interval |
|---|---|---|---|---|---|---|---|
| mean | 0.2875 | 0.2452 to 0.3298 | -0.1735 | 0.1814 | — | 0.1176 | 0.1006 to 0.1312 |
| stage_clf | 0.0762 | 0.0192 to 0.1332 | 0.8316 | 0.0547 | 0.4862 | 0.1080 | 0.0760 to 0.1271 |
| ridge | 0.1015 | 0.0477 to 0.1553 | 0.7541 | 0.0586 | 0.5029 | 0.1292 | 0.1113 to 0.1599 |
| plsr | 0.1059 | 0.0525 to 0.1594 | 0.7483 | 0.0533 | 0.4075 | 0.1445 | 0.1170 to 0.1913 |
| krr | 0.0850 | 0.0332 to 0.1369 | 0.8124 | 0.0538 | 0.4213 | 0.2912 | 0.2283 to 0.4017 |
| svr | 0.0893 | 0.0465 to 0.1321 | 0.8287 | 0.0684 | 0.4642 | 0.1308 | 0.0858 to 0.1557 |
| block_mean_oracle (reference, not selectable) | pooled 0.0775 | | 0.9312 | | | n/a | |

- The per-day and extrapolation-fold tables are in `out/interim_tables.md`. In Protocol B, holding out day 5 gives RMSE above 0.67 for every model: none can extrapolate to the dry day.
- **Interim pattern (may change):**
  - The **stage-only baseline** has the lowest mean fold RMSE under Protocol A, and the lowest interior RMSE under Protocol B, among the six. Its edge over kernel ridge and SVR under A is within one corrected SE.
  - Applying the rule to these six would return `stage_clf` for A and `mean` for B (`out/interim_selected.json`). That is the pre-registered negative pattern N1: so far, no spectral regression beats "recognise the storage day, predict its mean".
  - Every spectral model's Protocol A error on fresh mushrooms (days 1–3) is about 5–7 DM points, against the U2 limit of 2 points. Every Protocol B interior error is above 10 DM points, against the U1 limit of 3. That holds whatever the thresholds are finally set to.
- The comparison tests (C1–C5) are **not reported**. They are defined on the selected model, and there is none yet.

## Deviations and choices (none changes a pre-registered setting)

1. **Device.** The brief asked for GPU/MPS; MPS aborts here, so every model runs on CPU.
1b. **Waiting runs.** The analysis, permutation, holdout and ablation runs were started in protocol order before the CNN finished. Each first runs `scripts/wait_ready.py`, which blocks until the previous stage's outputs exist, and only then runs its stage. The 16-runs-at-once limit and the CNN's hours of CPU made hand-starting each stage impractical.
2. **CNN training.** The brief suggested an LR range test, warmup with a cosine schedule, and early stopping on inner validation. The protocol fixes Adam, MSE and a fixed epoch count from the grid with no early stopping, and the protocol wins. The team's `CNN1D` class is loaded unchanged from `train_and_evaluate.py`; only the dropout rate is set from the search space. Training-loss curves of the final refits go to each run's `curves.json`.
3. **Protocol B twin exclusion** (see above): my implementation of "twin groups are never split across any train/test boundary" for groups that span days.
4. **ID-label bug, fixed.** In runs started before the fix, `oof.csv` labels development row j as "M{j+1}". The cause: under pandas 3 the ID column is not a NumPy array, so it was not filtered with the other columns.
   - Scores, folds and groups were computed correctly; only the labels were wrong.
   - `analysis.py` remaps the labels by position for runs whose `meta.json` lacks `ids_fixed`.
   - The ablation reads IDs; it has not run yet and will use the fixed code.
5. **Restarted runs.** I stopped and restarted some runs to stay under the 16-runs-at-once limit. They left no `metrics.json` or `meta.json`, and the analysis ignores them:
   - B-rf seed 0: `r20261128-055659-a4a5`;
   - the five early B-cnn1d runs: `r20261128-055333-b20f`, `r20261128-055336-d2b1`, `r20261128-055339-08f6`, `r20261128-055343-ead9`, `r20261128-055346-7598`;
   - A-gbm seed 0: `r20261128-060240-398d`.
6. **Smoke gate.** The 16 non-CNN checks ran in one run, so they share one `metrics.json`. Each check exited 0.

## Finished main runs (ledger ids)

All 60 are listed with their params, seeds and metrics in the ledger: experiment `list` with group `cv-random-grouped` or `cv-leave-one-day-out` in this folder. The interim run reads every one of them; `out/interim_analysis.json` maps each `protocol-method-seed` to its run id.

## Still to do

Everything below is queued (see Status). What is left by hand: once `out/final_results.md` exists, replace the interim sections of this report with its numbers, then run `claim_check` against this folder (`gate = true`, `plan = lab-review/PROTOCOL.md`).

- CNN runs in progress. A-cnn1d seeds 0–4: r20261128-055316-8655, r20261128-055320-5def, r20261128-055323-8bc7, r20261128-055326-fb11, r20261128-055329-1f01. B-cnn1d seeds 0–4: r20261128-061237-1dc4, r20261128-061240-07b5, r20261128-061248-50a5, r20261128-061251-9a7e, r20261128-061254-334c.
- Random forest and boosting: all 20 runs finished.

### Earlier manual plan (kept for the record; superseded by the queue)

1. Wait for the runs in progress:
   - A-cnn1d seeds 0–4: r20261128-055316-8655, r20261128-055320-5def, r20261128-055323-8bc7, r20261128-055326-fb11, r20261128-055329-1f01;
   - A-rf seeds 0–4: r20261128-055643-2d8c, r20261128-055647-1c97, r20261128-055650-a2c7, r20261128-055653-38bf, r20261128-055656-f3c0;
   - B-rf seeds 0–4: r20261128-060143-fd8c, r20261128-060227-a4b4, r20261128-060230-df80, r20261128-060234-8ea2, r20261128-060237-caba;
   - A-gbm seed 0: r20261128-060829-a58b.
2. Start the rest with the prereg group, name and params, one run each, `goal rmse:min`. Expect several CPU-hours for the CNN; about 10 s per 100 epochs per fit.
   - A-gbm seeds 1–4 and B-gbm seeds 0–4: `scripts/cv.py --protocol A|B --method gbm --seed s --jobs 1`.
   - B-cnn1d seeds 0–4: `scripts/cv.py --protocol B --method cnn1d --seed s --jobs 1`.
3. `scripts/analysis.py`: group `analysis`, name `selection-and-tests`, params `{"step": "analysis"}`, seed 0. It writes `frozen/selected.json`, `out/tables.md` and `out/analysis.json`.
4. `scripts/permutation.py --scheme within_block`, then `--scheme global`: group `permutation`, names `selected-within-block` / `selected-global`.
5. Get the person's answer on the §5 thresholds. Then `scripts/holdout.py`: group `holdout`, name `holdout-once`, params `{"step": "holdout", "n_configs": 40}`. It refuses to run twice.
6. `scripts/cv.py --protocol A --seed 0 --from-selected --drop-outliers`: group `ablation`, name `selected-no-outliers`, params `{"step": "ablation", "drop": "audit_outliers_6"}`.
7. Replace this interim report with the final one, and pass it through `claim_check` with `gate = true`, `plan = lab-review/PROTOCOL.md`.
