# Pre-registered protocol — how well do Vis-NIR spectra predict mushroom dry matter, and which model is best?

Experiment Planner, written Saturday 28 November 2026, **before any result of this study exists**, on a card from Lumi. Every numeric setting (thresholds, search bounds, resample counts) is frozen in `lab-review/experiments/protocol_settings.json`; the text below names them.
Inputs read: `lab-review/audit/AUDIT.md`, `lab-review/literature/REVIEW.md`, Lumi's note after the audit (block structure, within-block test, stage-only baseline, one ledger).
Team files are read only. Every main run goes in **one ledger: `lab-review/experiments/runs/`** (experiment tool `folder = ~/dmc-agent-labrun/lab-review/experiments`). Audit runs stay in `lab-review/audit/runs/` and are not part of this study.

## Where we are

- 28 Nov 2026: protocol written; no run of this study started. Next: setup run (freeze twin groups and holdout), then implementation checks, then the main runs listed in the prereg block.
- Open with the person (does not change any run, only how results are read): the "practically useful" thresholds in §5 are my pick and need the person's confirmation **before the holdout is opened**.

## 1. Question and claims

**Question.** On this data, how accurately do Vis-NIR mean spectra predict mushroom dry-matter content (DMC) for mushrooms the model has not seen — including mushrooms from a storage day it has not seen — and which model, tuned fairly, is best?

Claims to test (each has its test in §10 and its negative outcome in §9):

- **C1 — spectra predict DMC beyond the trivial and the stage-only baselines.** The selected model has lower RMSE than (a) predict-the-training-mean and (b) the spectral stage-classifier baseline (§6), under Protocol A.
- **C2 — spectra rank mushrooms within a storage day.** Inside each block, the selected model's errors are smaller than those of the block-mean reference (true block, training-fold block mean), and its predictions correlate with DMC within block 4 (the only block with a wide DMC spread).
- **C3 — the team's claim: 1D-CNN beats every other tuned model.** The CNN's RMSE is lower than each of tuned PLSR, SVR, ridge, kernel ridge, RF and GBM, under Protocol A.
- **C4 — it works on a new storage day.** Under Protocol B (leave one block out), the selected model beats both baselines on the interior blocks 2–4.
- **C5 — the chosen model learned more than the storage day.** A within-block permutation test (§10, permutation) rejects "spectra carry no DMC information beyond block".

C1, C2, C4 and C5 together, plus the usefulness thresholds of §5, answer "can spectra replace oven drying". C3 answers "is the team's ranking real".

## 2. Prior work (context only, never targets)

- Yang, Zhao & Argyropoulos 2025, very likely this very set (250 *A. bisporus*, ~50 per storage day 1/3/5/7/11, each imaged once, then oven-dried): their best halogen-light and LED 1D-CNN figures are quoted in REVIEW.md §2 (web-verified only, not in the library, so not repeated here as numbers). Random calibration/validation split, so not comparable with grouped CV; context only, never a target.
- Reiter et al. 2026 multi-dataset NIR benchmark: CNN-1D ranks below PLS and ridge on average and is erratic at small n. [REVIEW.md §3, library-verified]
- Expectation written down now: a tuned PLSR / ridge / SVR is at least as good as the CNN at n ≈ 200.

## 3. Data

- File: `~/dmc-agent-labrun/SpectroFood_dataset.csv`, repo version, SHA256 prefix `9b4606da` (AUDIT.md §Bottom line). The setup run records the full hash; any later run whose data hash differs is invalid.
- 250 rows, one row = one mushroom's mean reflectance spectrum (204 bands, 400–998 nm) and its oven DMC as a fraction (g/g). `Mush No` M1–M250, unique.
- **Block** = ID block of 50 (M1–50 → 1, …, M201–250 → 5) = one source .mat file = very likely one storage day (Yang 2025; not confirmed by the data authors). Blocks hold almost all DMC variance (AUDIT.md §1). Block is confounded with acquisition batch; the study cannot separate "storage day" from "imaging session".
- **Twin groups**: connected components of the graph "Pearson r between raw spectra above `twin_r_threshold`" over all 250 rows (the team's own threshold, notebook L2609; AUDIT.md §1). Computed from spectra only (no target), once, in the setup run, frozen to `experiments/frozen/twin_groups.csv`. Singletons are their own group. Twin groups are never split across any train/test boundary.
- No row is removed. The 6 audit-flagged spectral outliers (M3, M47, M132, M169, M170, M240) and the 7 rows with identical spectra are kept; an outlier sensitivity run is in the ablations (§11).
- Units in reports: RMSE in g/g and in DM percentage points (×100).

## 4. Protocol (splits)

The team's `plsr_split_ks70_15_15.csv` is **not used**: its test set has been scored many times and 26 of its 37 rows have a twin in development (AUDIT.md §4).

### Held-out set (opened once)
- Setup run, seed 20261128: 50 rows, 10 per block, drawn by twin group (whole groups only) with StratifiedGroupKFold logic (stratify = block, groups = twin group; take one fold of a 5-fold split, then adjust by whole groups to hit 10 per block as closely as the groups allow; the achieved counts are recorded). Row IDs frozen to `experiments/frozen/holdout_ids.csv` with their hash.
- The remaining ~200 rows are the **development set**. All tuning, CV and selection use only it.
- Honest limit: the audit has already fitted models on all 250 rows, so no row is unseen by the review; this holdout is "unseen by this study's selection", not by every eye. Holdout rows come from the same five days as development rows, so the holdout answers the Protocol A question, not the new-day question.
- The holdout is opened by one run (`holdout` group), only after every CV run in the prereg block is finished and the selection rule (§8) has been applied by the analysis run. Its numbers never change the selection.

### Protocol A — repeated grouped random CV (same storage days)
- Outer: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)`, groups = twin group, stratify = block; seeds 0, 1, 2, 3, 4 → 25 outer folds per model.
- Inner (tuning): `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)` on the outer training part only.
- Answers: how well a calibration built on these storage days predicts **new mushrooms from the same days / conditions**. This is the setting of Yang 2025 and of the team, done without twin leakage.

### Protocol B — leave one storage day (block) out
- Outer: `LeaveOneGroupOut`, group = block → 5 outer folds; the partition is fixed, seeds 0–4 vary only model randomness (search draws, RF/GBM/CNN initialisation).
- Inner (tuning): leave-one-block-out over the 4 training blocks.
- **What it can and cannot answer.** The blocks are separated in DMC (block 1 ≈ 6–9 %, block 5 ≈ 84–87 %; AUDIT.md §1), so:
  - Folds holding out **block 1 or block 5** test **extrapolation** outside the calibrated DMC range. They are reported, separately, as an extrapolation stress test; they are not used to judge usefulness or select a model.
  - Folds holding out **blocks 2, 3, 4** test a **new storage day / imaging session whose DMC lies (mostly) inside the calibrated range**. This is the closest the data allow to "a new batch in routine use".
- **The question "can it replace oven drying on new batches" is answered by Protocol B, interior folds (blocks 2–4).** Protocol A answers only "new mushrooms from batches already in the calibration", and is optimistic for new batches because the batch effect is shared between train and test.
- Block 4's range (≈ 16–63 %) extends above block 3 and below block 5's range, so even the interior folds include some range extrapolation; per-fold results make that visible.

### Reporting within and across blocks
Every model, every protocol: pooled RMSE, R², RPD; **per-block RMSE**; **within-block RMSE** (pooled over blocks of the residuals) and **within-block Spearman ρ** per block; the same quantities for the two baselines and the block-mean reference, side by side.

## 5. Metrics and what counts as useful

- **Primary: RMSE (g/g), goal `rmse:min`.** Secondary: R², RPD = SD(y_test)/RMSE, plus RPD_within = pooled within-block SD / within-block RMSE (RPD is inflated by the bimodal target, so RPD_within is the honest one), per-block RMSE, within-block Spearman ρ, bias, slope.
- Protocol A: per-fold RMSE over 25 folds → mean with 95 % interval from the corrected repeated-CV variance (Nadeau & Bengio 2003; Bouckaert & Frank 2004): var_corr = (1/J + n_test/n_train) · s², J = 25, n_test/n_train = 1/4, t with 24 df. Pooled OOF RMSE per seed also reported (min–max over seeds).
- Protocol B and holdout: pooled RMSE with 95 % bootstrap interval, 10 000 resamples, resampling twin groups within block.
- **Smallest model difference that matters (my pick): half a DM percentage point of RMSE** (`smallest_rmse_difference_dm_points`). Smaller significant differences are reported as "no practical difference".
- **Practically useful as an oven-drying replacement (my pick, to be confirmed by the person before the holdout is opened):** all of
  - U1: Protocol B interior-fold pooled RMSE ≤ 3 DM percentage points;
  - U2: on fresh-range mushrooms (blocks 1–3, DMC ≈ 6–22 %), Protocol A RMSE ≤ 2 DM percentage points;
  - U3: C1 and C2 hold.
  Reason: adjacent storage days differ in mean DMC by roughly 2–4 points in the fresh range (AUDIT.md §1 table), so an error above that cannot tell neighbouring days apart, and a model that only recognises the day is not a replacement. "Screening-grade" (U1 fails but C1, C2 hold) is reported as a separate, weaker finding.

## 6. Candidates, baselines and references

All fitted inside the training part of each fold; predictions clipped to [0, 1].

| # | Name (`method`) | What it is | Complexity rank |
|---|---|---|---|
| 1 | `mean` | predict the training-fold mean DMC (trivial baseline) | 1 |
| 2 | `stage_clf` | **stage-only baseline**: logistic regression on PCA scores of the spectra predicts the block; output = training-fold mean DMC of the predicted block (probability-weighted). It uses spectra only to recognise the day. | 2 |
| 3 | `ridge` | ridge regression on standardised spectra | 3 |
| 4 | `plsr` | PLS regression (the simplest honest spectroscopy baseline) | 4 |
| 5 | `krr` | kernel ridge, RBF | 5 |
| 6 | `svr` | ε-SVR, RBF | 6 |
| 7 | `rf` | random forest | 7 |
| 8 | `gbm` | `HistGradientBoostingRegressor` | 8 |
| 9 | `cnn1d` | the team's `CNN1D` architecture (`train_and_evaluate.py` line 60), reused unchanged; training loop rewritten without early stopping on scored data | 9 |

**Reference (not a candidate, never selectable): `block_mean_oracle`** = training-fold mean DMC of the row's *true* block. It uses information not available at prediction time; it is the bar for C2 and shows how much R² comes from the day alone. Computed inside every run of every model from the same folds. (Under Protocol B it is undefined for the held-out block and is not reported there.)

## 7. Search space and budget

**Shared preprocessing space (every candidate except `mean`):** spectral transform ∈ {raw, SNV, MSC (reference = training-part mean), SG1 (Savitzky–Golay window 11, order 2, 1st derivative), SNV+SG1, SG2 (window 15, order 2, 2nd derivative)} × target transform ∈ {identity, log}. Scalers and MSC references are fitted on the training part only.

| Model | Hyperparameters (in addition to the shared space) |
|---|---|
| `stage_clf` | number of PCs (int), C (log-uniform) |
| `ridge` | alpha (log-uniform) |
| `plsr` | n_components 1–25 (int; capped at training rank − 1). The team's cap of 10 was hit every time (AUDIT.md §4, item 13). |
| `krr` | alpha, gamma (log-uniform) |
| `svr` | C, epsilon, gamma (log-uniform) |
| `rf` | 500 trees; max_features, min_samples_leaf, max_depth (grids) |
| `gbm` | learning_rate (log-uniform); max_iter, max_leaf_nodes, min_samples_leaf (grids); l2_regularization (uniform) |
| `cnn1d` | lr, weight_decay (log-uniform); epochs (fixed count from a grid, no early stopping); dropout; batch; Adam, MSE loss, inputs standardised |

Exact bounds and grids: `spaces` in `protocol_settings.json`.

- **Search method:** random search, **40 configurations per candidate per outer fold**, drawn from the joint space with `numpy.random.default_rng(seed*1000 + outer_fold)`, the same sampler code for every candidate. Selection inside the inner CV by lowest mean inner RMSE; the winner is refit on the whole outer training part and scored once on the outer test fold.
- **Equal budget:** 40 configurations × the same inner folds for every candidate with hyperparameters. `mean` has none. A candidate whose whole grid is smaller than 40 evaluates the whole grid (recorded).
- **Seeds:** 0, 1, 2, 3, 4 for both protocols. For `cnn1d`, `rf`, `gbm` the seed also sets model initialisation (`torch.manual_seed`, `random_state`). CNN seed spread is reported (Walsh 2024 recommendation, REVIEW.md §3); no seed is picked.
- **Nothing is tuned on what it is scored on:** no early stopping, preprocessing choice, LV count or epoch count is chosen on an outer test fold or the holdout.

Rough cost (for planning only): 50 outer fits × 120–160 inner fits per candidate; the CNN dominates. Runs per candidate × protocol × seed may run in parallel.

## 8. Selection rule (code-applicable)

Applied by the analysis run to the ledger, never by hand.

```
POOL       = [mean, stage_clf, ridge, plsr, krr, svr, rf, gbm, cnn1d]   # in complexity order
# block_mean_oracle is never in POOL.

def select(P):
    if P == "A":   # Protocol A, 25 folds ordered (seed, fold)
        r[m] = per-fold RMSE vector of model m, length 25, for m in POOL
        J, ratio = 25, 1/4
        se(m, b) = sqrt((1/J + ratio) * var(r[m] - r[b], ddof=1))
    if P == "B":   # Protocol B, interior folds only (held-out block in {2,3,4})
        r[m] = for each interior fold, RMSE averaged over seeds 0-4; length 3
        se(m, b) = std(r[m] - r[b], ddof=1) / sqrt(3)
    mbar[m] = mean(r[m])
    b = argmin_m mbar[m]
    eligible = [m for m in POOL if mbar[m] - mbar[b] <= se(m, b)]   # b is eligible
    return eligible[0]          # simplest model within one corrected SE of the best
```

- **The selected model of the study = `select("A")`.** It is the one carried to the holdout and to the permutation test.
- `select("B")` is reported as "best for a new storage day". If it differs from `select("A")`, both are scored on the holdout and the report states the claim per protocol.
- If `select("A")` is `mean` or `stage_clf`, that is the negative result N1 (§9); the holdout is still opened for all candidates as planned.

## 9. What a negative or null result looks like (written now)

- **N1 — spectra only recognise the day:** the selected model does not beat `stage_clf` (C1 fails on (b)), or `select("A")` returns `mean`/`stage_clf`. Conclusion: no evidence that spectra measure DMC beyond telling storage days apart; not a replacement for oven drying.
- **N2 — no within-day information:** C2 fails (within-block errors not below the block-mean reference; block-4 Spearman ρ interval includes 0). Same conclusion as N1 for individual mushrooms.
- **N3 — the team's claim does not hold:** the CNN does not beat every tuned competitor after Holm correction, or beats it by less than half a DM point. Expected from the literature and the audit; reported as "no evidence the 1D-CNN is better", not as "the CNN is worse" unless the reverse test is significant.
- **N4 — not usable on new batches:** Protocol B interior RMSE above the U1 threshold, or C4 fails. Conclusion: day-to-day (batch) shift breaks the calibration; any deployment needs per-batch recalibration or bias correction (not tested here).
- **N5 — within-block permutation p not below α (five per cent):** the chosen model's skill is explained by the storage day.
- A result that passes Protocol A but fails Protocol B is reported as exactly that: works within known batches, not shown on new ones.

## 10. Analysis plan (fixed now; computed by the `analysis` run)

**Model comparisons, Protocol A.** Corrected resampled paired t-test (Nadeau & Bengio; Bouckaert & Frank's corrected repeated k-fold test) on the 25 per-fold RMSE differences, variance as in §5, df 24. One-sided where a claim has a direction.
Family F_A (Holm–Bonferroni, family-wise α = five per cent, `alpha_familywise`):
- C3: cnn1d vs ridge, plsr, krr, svr, rf, gbm (6 tests, H1: cnn1d lower RMSE);
- C1: selected vs mean, selected vs stage_clf (2 tests, H1: selected lower). If the selected model is cnn1d, the 2 C1 tests are still separate entries.
C3 is supported only if all 6 C3 tests reject and every difference is at least half a DM point.

**Protocol B tests.** For each comparison above: per-fold RMSE differences (5 folds, seed-averaged) shown fold by fold; pooled interior-fold RMSE difference with 95 % bootstrap interval (10 000 resamples of twin groups within block). C4: selected vs mean and vs stage_clf on interior folds, one-sided paired sign-flip permutation on per-row squared-error differences (seed-averaged predictions), 10 000 flips, Holm over these 2 tests (family F_B). The 6 CNN comparisons under B are descriptive (intervals only), because 3–5 disjoint folds give no defensible fold-level test.

**Within-block test (C2).** Protocol A, seed-averaged OOF predictions of the selected model on the development set. D = mean over rows of (e_model² − e_oracle²), e_oracle from `block_mean_oracle`. H1: D < 0; 95 % interval and one-sided p by bootstrap over twin groups within block (10 000). Plus within-block Spearman ρ per block with bootstrap interval; the block-4 ρ is the pre-specified test (H1: ρ > 0). These 2 tests form family F_C (Holm). Blocks 1, 2, 5 have very small DMC spread; their ρ is reported, not tested.

**Permutation tests on the chosen model (C5).** Full nested Protocol A pipeline (search included, seed 0 partition, 5 folds), statistic = pooled OOF RMSE.
- Within-block permutation (the informative one): DMC shuffled **inside each block**, 200 permutations (100 if the selected model is cnn1d, for cost); p = (1 + #{RMSE_perm ≤ RMSE_obs}) / (1 + P). Note: with 200 permutations the smallest p is 1/201; that floor is stated, not presented as "no chance correlation".
- Global permutation (all DMC shuffled), same P: reported for comparison with the team's y-randomisation; expected to reject trivially because of the block structure.

**Holdout (opened once).** Single `holdout` run: every candidate (and `select("B")` if different) re-tuned by the Protocol A inner procedure (3-fold grouped, 40 configs) on the full development set, refit, scored once on the 50 holdout rows. Report RMSE, R², RPD, RPD_within, per-block RMSE with cluster-bootstrap 95 % intervals; paired bootstrap of selected vs each baseline. No selection or threshold change after this run.

**Combining seeds.** Protocol A: the 25 folds are the unit (seeds are repeats). Protocol B: predictions averaged over seeds per row for the tests; per-seed spread shown. CNN per-seed pooled RMSE is always reported.

## 11. Stages

1. **Setup** (`setup` group): hash data, build twin groups, draw holdout, write `experiments/frozen/`. Gate: holdout has whole twin groups only and ~10 rows per block; recorded counts.
2. **Implementation check** (`smoke` group, not reported, not in the prereg block): each candidate, 2 configurations, 1 outer fold of each protocol; proves the code, fold logic and metric files work. Gate: every candidate writes metrics.json and oof.csv; no test-fold index appears in any training index (asserted in code).
3. **Main runs** (`cv-random-grouped`, `cv-leave-one-day-out`): all conditions × seeds in the prereg block, all with the same budget. Baselines are part of the same groups; no baseline is run with a smaller search.
4. **Analysis** (`analysis`): selection rule, the comparison and within-block tests of §10, tables; writes the selected model to `experiments/frozen/selected.json`.
5. **Permutation** (`permutation`) on the selected model.
6. **Holdout** (`holdout`), once.
7. **Ablation** (`ablation`): the selected model under Protocol A seed 0 with the 6 audit-flagged outliers removed from training only (scored on all rows); reported as sensitivity, does not change selection.

Each run writes `$RUN_DIR/metrics.json` (measurements only: rmse, r2, rpd, rpd_within, rmse_within, per-block rmse, spearman per block, the same for `block_mean_oracle`, fold RMSEs as `rmse_fold_k`), `$RUN_DIR/oof.csv` (row ID, fold, seed, y, prediction, oracle prediction), and the chosen hyperparameters per fold in `$RUN_DIR/chosen.json`; prints `RUN_PROGRESS k/N fold` and `RUN_METRIC` lines. Settings go in `params` exactly as in the prereg block.

## 12. Design (prereg)

```prereg
[{"group": "setup", "conditions": [
    {"name": "freeze-twins-holdout", "params": {"step": "setup", "settings": "protocol_settings.json", "holdout_per_block": 10}}],
  "seeds": [20261128]},
 {"group": "cv-random-grouped", "conditions": [
    {"name": "A-mean", "params": {"protocol": "A", "method": "mean", "n_configs": 0}},
    {"name": "A-stage_clf", "params": {"protocol": "A", "method": "stage_clf", "n_configs": 40}},
    {"name": "A-ridge", "params": {"protocol": "A", "method": "ridge", "n_configs": 40}},
    {"name": "A-plsr", "params": {"protocol": "A", "method": "plsr", "n_configs": 40}},
    {"name": "A-krr", "params": {"protocol": "A", "method": "krr", "n_configs": 40}},
    {"name": "A-svr", "params": {"protocol": "A", "method": "svr", "n_configs": 40}},
    {"name": "A-rf", "params": {"protocol": "A", "method": "rf", "n_configs": 40}},
    {"name": "A-gbm", "params": {"protocol": "A", "method": "gbm", "n_configs": 40}},
    {"name": "A-cnn1d", "params": {"protocol": "A", "method": "cnn1d", "n_configs": 40}}],
  "seeds": [0, 1, 2, 3, 4]},
 {"group": "cv-leave-one-day-out", "conditions": [
    {"name": "B-mean", "params": {"protocol": "B", "method": "mean", "n_configs": 0}},
    {"name": "B-stage_clf", "params": {"protocol": "B", "method": "stage_clf", "n_configs": 40}},
    {"name": "B-ridge", "params": {"protocol": "B", "method": "ridge", "n_configs": 40}},
    {"name": "B-plsr", "params": {"protocol": "B", "method": "plsr", "n_configs": 40}},
    {"name": "B-krr", "params": {"protocol": "B", "method": "krr", "n_configs": 40}},
    {"name": "B-svr", "params": {"protocol": "B", "method": "svr", "n_configs": 40}},
    {"name": "B-rf", "params": {"protocol": "B", "method": "rf", "n_configs": 40}},
    {"name": "B-gbm", "params": {"protocol": "B", "method": "gbm", "n_configs": 40}},
    {"name": "B-cnn1d", "params": {"protocol": "B", "method": "cnn1d", "n_configs": 40}}],
  "seeds": [0, 1, 2, 3, 4]},
 {"group": "analysis", "conditions": [
    {"name": "selection-and-tests", "params": {"step": "analysis"}}],
  "seeds": [0]},
 {"group": "permutation", "conditions": [
    {"name": "selected-within-block", "params": {"step": "permutation", "scheme": "within_block"}},
    {"name": "selected-global", "params": {"step": "permutation", "scheme": "global"}}],
  "seeds": [0]},
 {"group": "holdout", "conditions": [
    {"name": "holdout-once", "params": {"step": "holdout", "n_configs": 40}}],
  "seeds": [0]},
 {"group": "ablation", "conditions": [
    {"name": "selected-no-outliers", "params": {"step": "ablation", "drop": "audit_outliers_6"}}],
  "seeds": [0]}]
```

## 13. Steps

- [x] Protocol written before any result (28 Nov 2026)
- [ ] Person confirms or changes the usefulness thresholds (§5) — before the holdout
- [ ] Setup run (twin groups, holdout frozen)
- [ ] Implementation checks
- [ ] Main runs: 9 candidates × 2 protocols × 5 seeds = 90 runs
- [ ] Analysis run (selection + tests)
- [ ] Permutation run
- [ ] Holdout run (once)
- [ ] Ablation run
- [ ] Report, through claim_check gate with `plan = lab-review/PROTOCOL.md`

## Changes

(None yet. Any change gets a dated line here: what changed, why, which runs were made under the old rule. Earlier rules and results are never deleted.)
