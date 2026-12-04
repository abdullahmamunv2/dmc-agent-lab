# RESULTS-RAW — every result with its run id (29 Nov 2026, Research Engineer)

Every number here comes from a recorded run (`runs/<id>/metrics.json`). The confirmatory numbers come from the **analysis run** (ledger group `analysis`, name `analysis-selection-bootstrap-holm`). That run applies PLAN §8's selection rule in code: inner scores only, 1-SE rule toward the simpler method. It writes `outputs/analysis.json`, `outputs/tables/*.csv` and `outputs/figures/*.png`, and `outputs/number_index.csv` maps every table cell to its file. Blocks 1–5 are storage days 1, 3, 5, 7 and 11. RMSE is in g/g.

## Bottom line

**No method beats "recognise the day, output that day's mean", either on an unseen day or within each day. H1 and H2 are both not supported, and on these data Vis-NIR imaging cannot replace oven drying** (PLAN §11's pre-written statement applies).

- **Unseen day (H1):** the auto-selected headline picked a baseline in every outer fold (B3, B4, B3, B0, B1). Its pooled leave-one-day-out RMSE is 0.3743 against B1's 0.3435. ΔRMSE = +0.0308 (95% CI 0.0120 to 0.0500), one-sided p 0.9997, Holm p 1. It beat B1 on 1 of 5 days. **Not supported.**
- **Within each day (H2):** the headline's mean log MSE ratio against the within-day mean B2 is +0.7401 (95% CI 0.5638 to 0.9234), Holm p 1. It beat B2 on 2 of 5 days (days 5 and 7). **Not supported.**
- **Replacement bars (§9):** 0 of 5 days meet bar 1, 0 of 5 meet bar 2, and pooled RPD is 0.8452 (bar 3 needs 3). Neither the replacement tier nor the screening tier is reached. For comparison, the oven reference error that would make the headline pass the SEP ≤ 2·SEL rule is 0.1751 g/g.

## Data finding: what the target is per block

Source: the CSV only, through the audit run r20261129-072052-416f, repeated in the analysis run (`outputs/tables/label_check.csv`).

Block means of `Dry matter`: 0.0713, 0.0939, 0.1315, 0.2943, 0.8529 g/g (SD 0.0084, 0.0116, 0.0295, 0.0832, 0.0080).
- Days 1 and 3 sit at 7–9% dry matter, normal for fresh button mushrooms.
- The level rises steadily with storage. Day 7 spreads from 0.1587 to 0.6306.
- All 50 day-11 mushrooms lie between 0.8358 and 0.8686, so the day-11 mushrooms are nearly dried. That fits caps drying out on the shelf at 22 °C, which is how REVIEW.md reads the source papers (its quote is not yet tool-verified).
- A different label definition for block 5 cannot be ruled out from the files. Read as moisture, its dry matter would be about 0.15, which would break the monotone rise after day 7 (0.29). So progressive drying fits better. No row was relabelled or dropped.
- **Consequence:** when day 11 is held out, every model must extrapolate from a training maximum of 0.6306. 100% of day-11 mushrooms lie outside the training range (`share_outside_training_range` in `headline_lodo_per_day.csv`). Day 1 is also partly outside its fold's training range (56% of its mushrooms lie below the training minimum of 0.0706). This is reported per day below. The pre-registered headline is unchanged.

## H1 — unseen day, per held-out day (Protocol A, headline vs B1)

From `outputs/tables/headline_lodo_per_day.csv`. Δ = headline − B1, with a 95% bootstrap interval.

| held-out day | day SD | selected in that fold | headline RMSE | headline bias | B1 RMSE | Δ RMSE (95% CI) | note |
|---|---|---|---|---|---|---|---|
| day 1 | 0.0084 | B3 plain PLSR | 0.4405 | −0.4002 | 0.0242 | +0.4163 (0.3613 to 0.4726) | partly below training range |
| day 3 | 0.0116 | B4 size only | 0.2138 | +0.1511 | 0.1802 | +0.0336 (−0.0205 to 0.0896) | |
| day 5 | 0.0295 | B3 plain PLSR | 0.2756 | +0.1985 | 0.2443 | +0.0314 (−0.0134 to 0.0760) | |
| day 7 | 0.0832 | B0 global mean | 0.0826 | −0.0069 | 0.3453 | −0.2627 (−0.3183 to −0.2073) | the one day won |
| **day 11** | 0.0080 | B1 day classifier | 0.6147 | −0.6127 | 0.6147 | 0 | **extrapolation: entirely outside the training range** |

- Oracle day mean (knows the unseen day's mean; reference only): RMSE 0.0406, R² 0.9811.
- Sensitivity (reported, no decision):
  - interior days 3, 5 and 7: headline 0.2070 vs B1 0.2655;
  - end days 1 and 11: headline 0.5348 vs B1 0.4350;
  - without day 11: headline 0.2840 vs B1 0.2302;
  - without the 5 flagged outliers: headline 0.3673 vs B1 0.3440.

## H2 — within each day (Protocol B, headline vs B2, mean of 3 fold-seed repeats)

From `outputs/tables/headline_within_per_day.csv`. In 11 of 15 folds the rule selected C8 (day mean + PLSR on day-centred data); in the other 4 it selected B2.

| day | day SD | headline RMSE | B2 RMSE | MSE ratio vs B2 | within-day R² | Pearson r |
|---|---|---|---|---|---|---|
| day 1 | 0.0084 | 0.0199 | 0.0084 | 5.6026 | −4.5767 | 0.0240 |
| day 3 | 0.0116 | 0.0203 | 0.0118 | 2.9393 | −1.9327 | 0.1737 |
| day 5 | 0.0295 | 0.0243 | 0.0300 | 0.6569 | 0.3416 | 0.6076 |
| day 7 | 0.0832 | 0.0724 | 0.0836 | 0.7508 | 0.2493 | 0.5129 |
| day 11 | 0.0080 | 0.0180 | 0.0081 | 4.9819 | −3.9780 | 0.1722 |

On days 5 and 7, the only days with a real spread, the spectra carry some within-day signal (R² 0.3416 and 0.2493). On the near-constant days they add error. The B1 day classifier under Protocol B is in `outputs/tables/b1_within_per_day.csv`; its mean log ratio is 2.4757.

## Secondary family S (every C condition vs B1 on Protocol A and vs B2 on Protocol B; one Holm family of 34 tests)

From `outputs/tables/secondary_family.csv`. These are per-candidate scores, so they are **descriptive and not the headline**: no inner-score selection protects them from picking the best of many. Holm corrects only the test count.

- Significantly lower pooled leave-one-day-out RMSE than B1 (B1 0.3435):

  | condition | RMSE | Δ vs B1 | Holm p |
  |---|---|---|---|
  | C7 PLSR on F3 (cube features) | 0.2546 | −0.0889 | 0.0032 |
  | C7 SVR on F3 | 0.2794 | −0.0640 | 0.0032 |
  | C7 PLSR on F1s (cube mean + size) | 0.2833 | −0.0602 | 0.0032 |
  | C7 SVR on F1s | 0.3023 | −0.0412 | 0.0032 |
  | C8 day + residual | 0.3258 | −0.0176 | 0.0032 |
  | C2a linear SVR on F1 | 0.3167 | −0.0268 | 0.0081 |

  On day 11, C7 PLSR-F3 still misses by 0.4857 and C7 SVR-F3 by 0.4708.
- The inner folds did not rank these above the simpler baselines by more than one SE, so the selection rule never chose them for the headline.
- Within-day versus B2: no C condition is significant. Every log ratio is positive, from 0.8266 (C8) to 4.2245 (C4b).

## H3 — cube features (8 tests, Holm)

From `outputs/tables/h3_cube_features.csv`.
- **Leave-one-day-out:** F3 beats both F1 and F1s for both learners. PLSR: F3 vs F1 Δ −0.1019, F3 vs F1s Δ −0.0287. SVR: Δ −0.0373 and −0.0229. All Holm p ≤ 0.0180.
- **Within-day:** no test is significant. PLSR F3 is worse than F1 (+0.3540) and than F1s (+0.4213). SVR F3 vs F1 is −0.1549 (Holm p 0.3752).
- **H3 not supported**: the plan requires both protocols.

## Literature family L (Protocol A decides; Holm over 3)

From `outputs/tables/literature_family.csv`.

| hypothesis | test | Δ | 95% CI | Holm p | verdict |
|---|---|---|---|---|---|
| H4 | C2a (MSC) vs C1 (SNV) | −0.0095 | −0.0231 to 0.0054 | 0.3021 | not supported |
| H5 | best of GPR / local PLSR vs C1 | +0.0421 | | 1 | not supported (worse) |
| H6 | CARS-PLSR vs C1 | +0.0323 | | 1 | not supported (worse) |

In our runs, H5 holds within day (Δ log ratio −0.5901, Holm p 0.0003), but PLAN §10 makes Protocol A decide, so this is reported only.

## Seeds and sensitivity

- CARS-PLSR seed spread under leave-one-day-out: RMSE 0.3780, 0.3866 and 0.3505 for seeds 0–2. Mean 0.3717, SD 0.0189. The seed ensemble scores 0.3536.
- F1 instead of F0, all rows / without the 13 copied rows:

  | model | protocol | F0 RMSE | F1 RMSE |
  |---|---|---|---|
  | C1 | leave-one-day-out | 0.3213 / 0.3200 | 0.3565 / 0.3549 |
  | C2a | leave-one-day-out | 0.3360 / 0.3323 | 0.3167 / 0.3111 |

## Descriptive leaderboard (not for choosing)

`outputs/tables/leaderboard_not_for_choosing.csv`, figure `outputs/figures/leaderboard_lodo.png`. Other figures: `pred_vs_obs.png`, `per_day_rmse.png`, `within_day_residuals.png`.

## Implementation check (Stage 1)

Run r20261129-082553-3c32:
- **Within-day label permutation:** dry matter shuffled within each day gives a mean within-day R² of −127.4173, which is ≤ 0. **Pass.**
- **Deliberate ID feature:** rejected by the leakage assertion. **Pass.**
- **Projected run time:** 9.5333 CPU hours with the old libsvm solver. That projection led to amendment 3.

## Runs (ledger)

- **Splits and configurations:** r20261129-075400-7c71.
- **Cube features:** r20261129-075416-64fd. 14 mushrooms used the clipped-glare fallback; mean glare fraction 0.4207.
- **Leave-one-day-out:**
  - B0 r20261129-081911-f3e3, B1 r20261129-081913-b1aa, B3 r20261129-081916-0ba0, B4 r20261129-081918-6f7e;
  - C1 r20261129-081920-73a6, C2b r20261129-081925-9762, C3a r20261129-081927-f696, C3b r20261129-081930-1ac0, C4a r20261129-081932-9671, C4b r20261129-081934-7336, C5 r20261129-081937-ac84, C1-F1 r20261129-081939-b42a;
  - C4c seeds 0–2 r20261129-081944-4688, C7-plsr-F1s r20261129-081949-f283, C7-plsr-F3 r20261129-081952-cbd5, C8 r20261129-082105-6454;
  - linear SVRs (C2a, C2a-F1, C7-svr-F1s, C7-svr-F3, liblinear) r20261129-084140-3266.
- **Within-day (seeds 0–2 inside each run):**
  - B0 r20261129-082004-d6dd, B1 r20261129-082006-114f, B2 r20261129-082008-9bc9, B3 r20261129-082010-d189, B4 r20261129-082014-cad6;
  - C1 r20261129-082019-ff4f, C2b r20261129-082024-df70, C3a r20261129-082026-4de0, C3b r20261129-082029-8c9d, C4a r20261129-082031-735e, C4b r20261129-082033-7bbe, C7-plsr-F3 r20261129-082046-2fe7, C4c r20261129-082108-2a8a, C7-plsr-F1s r20261129-082118-8b83;
  - C5, C8, C1-F1, C2a, C2a-F1, C7-svr-F1s and C7-svr-F3, each condition and seed recorded on its own in the driver run r20261129-084144-a113.

## Failures and nulls

- **C6 1D-CNN: not run** (too slow on CPU; MPS crash). Failed runs r20261129-081404-89b6, r20261129-081643-6bb2, r20261129-081947-8dff. There is no C6 number anywhere. The same-budget reduced CPU CNN that Lumi offered was not possible: about 400 fits per protocol, each taking minutes.
- **Stopped libsvm linear-SVR runs** r20261129-081923-be03, -081942-614d, -081954-cfa5, -082021-a49a and -082041-91ce were replaced under amendment 3. When stopped, the ledger displayed their last fold's partial scores; those are not used.
- **Early Stage 1 failures:** r20261129-075502-7a61 (SNV on flat pixels, fixed). r20261129-075934-2301 and r20261129-080301-baeb were stopped because the CNN was too slow.
- **Duplicate or xargs runs stopped and superseded:** r20261129-082257-04c9, -083048-b4dd, -083208-411b, -083806-fe61, -083803-a973. Clean reruns r20261129-082729-83b4 and -083048-f487 were stopped because they used xargs and would have clobbered each other.
- **Within-day per-condition runs that failed at once** (16-run limit), for example r20261129-082035-3513: these had no work and no result.

## Clean-copy rerun: identical

The clean-copy rerun (ledger group `reproducibility`, `src/clean_rerun.sh`) built a fresh copy in `_clean_rerun/` and a fresh environment from `requirements.lock`, then ran the full `run_all.sh`.
- Its fetch step re-verified all 6 input files against the Zenodo MD5 and the committed SHA-256 (6 of 6 OK, `_clean_rerun/outputs/fetch_verification.json`).
- **Result** (`outputs/REPRODUCIBILITY-CHECK.md`): 130 of 130 files are identical. That covers input checksums, all split and configuration files, the group file, masks and cube features, all 85 fit files (chosen configuration and every prediction), all 11 tables and `analysis.json`. Equality is exact, no tolerance was used, and the largest numeric difference is 0.
- **Differences beyond the plan's tolerance: none.** The only differing fields are run times (`seconds`), which are excluded by design.
- The first comparison inside the rerun printed a largest difference of 1.36e+04. That number came from the run-time fields, which were counted before being excluded. `src/compare.py` was fixed and the comparison alone was rerun (no refits); it gives 0.
- The rerun ran from about 08:42 to 15:20 on a heavily loaded machine (other apps: ffmpeg, the Localoy daemon, WebKit). That is not a clean timing of the pipeline.
- Before this rerun, `splits/SHA256SUMS` was switched to content hashes for `.npz` files, because the zip container stores write times.

## Report gate (claim_check, gate on, against PLAN.md)

**Outcome: NOT PASSED, on pre-registered coverage only.** All numbers match recorded runs. The remaining item is ledger coverage: the gate counts one ledger run per condition × seed, and it found 33 of 93.
- **Why the rest is missing from the ledger:** the within-day fold seeds 1 and 2 of every condition ran inside the same recorded run as seed 0. The leave-one-day-out CARS seeds 1 and 2 did too. The linear-SVR and last within-day conditions ran inside driver runs that record each condition in subfolders. The gate does not count either.
- **The results themselves exist:** all 85 fit files exist and were reproduced exactly by the clean-copy rerun.
- **The one real gap is C6** (3 lodo seeds + 3 within-day seeds): not run, PLAN amendments 1–2.
- **Limitation:** one run per condition × seed was not created, because no new experiments were allowed at this stage.

## Reproducibility checklist

- **Code available, written from scratch?** Yes: `src/`, `audit/audit.py`, one command `./run_all.sh`. No third-party project code.
- **Data available, with checksums?** Yes, from Zenodo 8362947 and 10302438 via `src/fetch_data.py`, checked against the published MD5 and the committed SHA-256 (`checksums/inputs.csv`). The repo does not carry the data.
- **Environment pinned?** Yes: `.python-version` (3.13.14), `requirements.lock` with hashes.
- **Seeds fixed?** Yes: split seed 0, fold seeds 0–2, sampler seed 0, CARS seeds 0–2, `PYTHONHASHSEED=0`, single-threaded BLAS.
- **Splits, folds and held-out samples saved?** Yes: `splits/`, `configs/`, hashed in `splits/SHA256SUMS`.
- **Train/test separation?** Nested CV. Hyperparameters and candidate choice come from inner folds only; outer folds were scored once. Leakage assertions run on every fit, the ID-feature test passed, and the within-day permutation test passed.
- **Error bars?** Paired bootstrap over near-duplicate groups within day, 10,000 resamples, 95% percentile intervals, Holm per family. Day-level evidence is counted separately (wins out of 5).
- **Compute reported?** Hardware and step times are in README.md. The end-to-end time on an idle machine is an estimate, not a measurement.
- **Deviations reported?** Yes: PLAN.md `## Changes`, amendments 1–3 and implementation notes.
- **Negative results reported?** Yes: H1–H6 not supported; C6 is a recorded null.
- **Rerun from a clean copy identical?** Yes: 130 of 130 files, exact.

## Deviations from PLAN.md (all in PLAN.md `## Changes`)

1. **Amendment 1:** C6 reduced for compute.
2. **Amendment 2:** C6 not run.
3. **Amendment 3:** linear SVR solved with liblinear (max_iter 10,000) instead of libsvm, for compute, before any linear-SVR score was used.
4. **Driver:** a Python driver over `src/conditions.py` replaces xargs.
5. **Code location:** code is in `src/`, not `pipeline/`.
6. **npz hashes:** `.npz` files are hashed by array content, because the zip container stores write times.
7. **Implementation notes:** selection pool, seed ensembles, H4/H5 restrictions and iPLS/CARS internal folds.
