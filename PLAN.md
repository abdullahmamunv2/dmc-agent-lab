# PLAN — Mushroom dry matter from Vis-NIR hyperspectral imaging (pre-registered)

## Where we are
- 29 Nov 2026: plan written and frozen by the Experiment Planner, **before any model result**. The only runs in `runs/` are the two layout probes and the data audit, which fitted no dry-matter model except the audit's reference scores (global mean, block mean, block classifier). Next: Stage 0 (pipeline skeleton, download and checksum script, split files), then the implementation check (Stage 1).
- 29 Nov 2026 (final), Research Engineer: Stage 6 done. The clean-copy rerun is identical to the original: 130 of 130 files, exact equality, largest difference 0 (`outputs/REPRODUCIBILITY-CHECK.md`). Stage 7: the claim_check gate fails only on ledger coverage (33 of 93 condition × seed runs). Seeds 1–2 and the batched conditions ran inside shared runs, and C6 was not run. This is recorded in RESULTS-RAW.md as a limitation; no new experiments were allowed.
- 29 Nov 2026 (later), Research Engineer: Stages 0–5 done. Analysis run r20261129-082745-74e2: H1 and H2 not supported; H3–H6 not supported; no bar met (`RESULTS-RAW.md`). Stage 6 is open: the clean-copy rerun r20261129-084230-b8ab was still on its last fits; when it ends it writes `outputs/REPRODUCIBILITY-CHECK.md`. Stage 7 is open: the claim_check gate.
- 29 Nov 2026 (earlier): Stages 0–4 started. Code is in `src/`, run with `./run_all.sh`. Splits, configurations, cube features and the environment lock are done. Every fit was launched from the frozen files. C6 was not run (amendments 1–2). The analysis run r20261129-082745-74e2 starts by itself when the last fit lands; the clean-copy rerun r20261129-082729-83b4 then compares. Results so far, with run ids, are in `RESULTS-RAW.md`. Open: read the analysis outputs into RESULTS-RAW, check `outputs/REPRODUCIBILITY-CHECK.md`, fill the README run-time and number map, then the claim_check gate (Stage 7).
- Any change from here on goes under `## Changes` with a date and a reason. Earlier rules and their results are kept.

Who decided what: the question, the requirement to beat the day-mean baseline on an unseen day and within each day, the requirement to keep near-identical spectra together, and every reproducibility requirement are **the person's**. The "good enough to replace oven drying" bar is **Lumi's pick, made concrete by me**: no sourced figure exists (see §9). Every other choice in this plan (search spaces, budget, thresholds, decision counts, smallest difference that matters) is **my pick** as planner.

---

## 1. Question and claims

**Question (the person's).** How accurately can the dry matter content (g/g) of button mushrooms be predicted from Vis-NIR hyperspectral imaging, well enough to replace destructive oven drying? Find the best method available and show how far it really gets.

**Why the obvious answer is misleading.** The audit (run r20261129-072052-416f) found that 98% of the dry-matter variance lies between the five blocks (between-block share 0.9819), and that a leave-one-out block-mean predictor already reaches R² 0.9811. The blocks are the storage days 1, 3, 5, 7 and 11 of Yang et al. [@yang2025deep] (see `literature/REVIEW.md`). The spectra recognise the day well above chance (audit: 0.8200 accuracy, chance 0.2). So a pooled R² mostly measures day recognition. The baseline to beat is "recognise the day, output that day's mean".

**Confirmatory hypotheses** (each tested by the rule in §10; primary family = H1, H2):

- **H1 — unseen day.** The selected procedure (§8) predicts dry matter on a storage day absent from training with lower error than the tuned day-recognition baseline B1 (day classifier → that day's training mean), under leave-one-day-out.
- **H2 — within each day.** Within each storage day, the selected procedure predicts dry matter with lower error than the day's own mean (B2, the within-day mean from the training fold), i.e. it ranks and spaces mushrooms inside a day, not just the day.
- **H3 — cube features.** Features derived from the cubes beyond the mean spectrum (region spectra, pixel-distribution, texture and shape) lower the error over the cube mean spectrum alone, **and** over the cube mean spectrum plus mushroom size (size tracks dry matter, audit Spearman −0.5466, and size carries the day).

**Secondary hypotheses from the literature** (family L, §10):

- **H4 (from [@yang2025deep], Table 2):** linear SVR with MSC beats PLSR with SNV — tested here under grouped splits instead of their random 167/83 split.
- **H5 (from [@anderson2021achieving]):** local or nonlinear models (GPR, local PLSR) beat global PLSR when the test batch is unseen (here: an unseen day).
- **H6 (from [@kamruzzaman2021effect]):** CARS variable selection improves PLSR (selection nested inside each training fold).

**Sensitivity question (not a hypothesis):** do results change when the CSV mean spectrum (which contains 13 copied rows and is an unknown scaled mix of mushroom and background, audit §4) is replaced by the mask-mean spectrum computed from the cubes?

## 2. Prior work (three lines)

- The mushroom rows are Yang et al.'s 250 mushrooms, about 50 per storage day; all their numbers come from a random (or index-ordered) 167/83 split across days, so none tests an unseen day [@yang2025deep]. Their halogen-lit results (the SpectroFood images) are the only published comparison point, and their better-known LED results are for other images; the figures are in `literature/REVIEW.md` and `literature/evidence_table.csv` and are not repeated here because their quotes are not yet tool-verified. None is a valid target under a grouped split.
- In mango, when the test set was a whole new season, local and nonlinear models beat global PLS [@anderson2021achieving]. Walsh et al. ask for the reference method and population composition to be reported [@walsh2020visiblenir].
- No grouped-split result exists for these data, and no source for the repeatability of oven-dried mushroom dry matter was found (REVIEW.md round 3; my two extra web searches on 29 Nov 2026 found none either).

## 3. Data

| Item | Value | Source |
|---|---|---|
| Spectra + target | `SpectroFood_dataset.csv`, Zenodo record 8362947, mushroom table only: 250 rows M1…M250, 204 bands 400.0–998.04 nm, target `Dry matter` as a fraction (g/g) | audit §1 |
| Cubes | `Mushroom_1.mat` … `Mushroom_5.mat`, Zenodo record 10302438, MATLAB v5, one cropped array per mushroom, calibrated reflectance, read in place from `data/cubes` | audit §4 |
| Checksums | SHA-256 and MD5 per file in `audit/checksums.csv`; all 6 files match the MD5 Zenodo publishes | audit §4 |
| Group-ID file | `audit/mushroom_groups.csv`: `row_id, csv_id, block, near_dup_group, dry_matter` (242 groups at the audit's threshold; no group crosses blocks) | audit §3 |
| Cube map, masks | `audit/mushroom_cube_map.csv` (row ↔ cube variable, identity order), `audit/masks.npz` (one foreground mask per mushroom) | audit §4 |

**One row** = one mushroom: its mean spectrum (CSV) or its cube, and its oven dry matter.
**Structure:** day = block = cube file = `row_id // 50 + 1`. Days differ hugely in level (block 5 near 0.85 g/g, block 4 the only wide one). 13 CSV rows are copies of a neighbour's spectrum with different labels; they are grouped. The ID and row order encode the day and **are never features**.
**Spectral outliers** (5 rows above the Hotelling 99% limit, audit §5) are kept and flagged in the outputs; none is dropped.

## 4. Protocol (splits)

All split files are generated once by `pipeline/02_splits.py` from `audit/mushroom_groups.csv`, saved under `splits/`, and hashed in `splits/SHA256SUMS`. Every model reads its folds from these files; no code draws folds on the fly.

### 4a Protocol A — leave-one-day-out (H1)
- **Outer:** 5 folds; fold k holds out day k (all 50 mushrooms). `splits/lodo_outer.csv` (`row_id, outer_fold`).
- **Inner (tuning):** inside each outer training set (4 days), leave-one-day-out again: 4 inner folds. `splits/lodo_inner.csv` (`outer_fold, row_id, inner_fold`).
- Near-duplicate groups never cross days, so they are automatically kept together; the split script asserts it.
- **Day classifier under Protocol A:** the held-out day is not among the classes, so B1 outputs one of the four training days' means (hard) or the posterior-weighted mix of them (soft). That is exactly what "recognise the day" can do on a day it has never seen.

### 4b Protocol B — within-day (H2)
- **Outer:** `StratifiedGroupKFold(n_splits=5, shuffle=True)` with stratum = day and group = `near_dup_group`, so each fold holds about 10 mushrooms of every day and no group is split. Repeated with fold seeds 0, 1, 2. `splits/within_outer_seed{0,1,2}.csv`.
- **Inner (tuning):** the same rule with 4 folds inside each outer training set, seeded by the fold seed. `splits/within_inner_seed{0,1,2}.csv`.
- All days are present in training, so the baselines B1 and B2 know every day's training mean.
- Scored **per day**: each day's 50 out-of-fold predictions are compared with that day's training-fold mean.

### 4c Rules common to both
- Every transform that learns from data (SNV is per-spectrum and learns nothing; MSC reference, centring, scaling, PCA, variable selection, the day classifier, the GPR kernel, the network weights) is fitted **inside the training part of each fold only**, as one scikit-learn `Pipeline` (or a wrapper with the same fit/predict contract).
- **Nothing is tuned on what it is scored on:** hyperparameters, and the choice between candidates (§8), are decided on inner folds only. Outer folds are opened once, by the analysis run.
- The split script writes `splits/heldout_lists.md`: for each outer fold, the held-out `csv_id`s.
- Assertions run on every fit (and fail the run): no `near_dup_group` in both train and test; no test `row_id` in any fitted object's training indices; no feature column derived from ID or row order.

## 5. Metrics and goal

**Primary metric:** RMSE in g/g, `rmse:min`.
- Protocol A primary: pooled RMSE over all 250 out-of-fold predictions, **always shown next to the per-held-out-day table** (5 rows).
- Protocol B primary: per-day MSE ratio against B2, summarised as `mean over the 5 days of log(MSE_model,d / MSE_B2,d)` (scale-free, every day weighs the same; pooled within-day RMSE would be dominated by day 4).

**Secondary metrics** (all reported, overall and per day):
- bias = mean(ŷ − y);
- SEP = sqrt(Σ(e − bias)² / (n − 1)), e = ŷ − y;
- R² = 1 − SSE/SST with SST around the mean of the evaluated y;
- RPD = SD(y_reference) / SEP (the usual definition; **not** Yang et al.'s SD of predicted values, which REVIEW.md flags);
- within-day R²_d = 1 − SSE_d / Σ(y − ȳ_d,train)², the within-day skill against the day mean;
- within-day correlation r_d: Pearson (and Spearman) between y − ȳ_d,train and ŷ − ȳ_d,train. On Protocol A, where no training mean exists for the held-out day, r_d = corr(y, ŷ) within the held-out day (offset-free ranking skill, a report-only quantity).
- For reference only (not a competitor): the oracle day mean under Protocol A (leave-one-out within the held-out day itself), the audit's R² 0.9811 level, which no model can be fairly compared to because it knows the unseen day's mean.

**Smallest difference that matters (my pick):** a 5% reduction of RMSE against the baseline. Smaller significant differences are reported as "significant but not practically meaningful".

## 6. Baselines and candidates

Inputs: **F0** = CSV mean spectrum (as published). **F1** = cube mask-mean spectrum (pixels inside the audit mask; pixels whose reflectance exceeds 1 in any band, i.e. glare, excluded; if fewer than 20% of mask pixels remain, all mask pixels are used with values clipped at 1). Feature sets for H3 in §6c.

### 6a Baselines (at their best: tuned with the same budget as the candidates)

| ID | Baseline | Inputs | Tuned |
|---|---|---|---|
| B0 | Global training mean | — | nothing to tune |
| B1 | Day-recognition classifier → that day's training mean | F0 | yes, §7 |
| B2 | Within-day mean of the training fold (knows the day label) | day label | nothing to tune; Protocol B only |
| B3 | Plain PLSR (raw, centred) | F0 | number of latent variables |
| B4 | Size only: linear regression on log(mask area) and its square | mask area | nothing to tune; H3 reference |

### 6b Candidates, ranked from `literature/REVIEW.md`

| Rank | ID | Candidate | Inputs | Evidence |
|---|---|---|---|---|
| 1 | C1 | PLSR + preprocessing grid | F0 | field default; REVIEW rank 1 [@yang2025deep] |
| 2 | C2a | Linear SVR + preprocessing grid | F0 | beat PLSR on every preprocessing [@yang2025deep] |
| 2 | C2b | RBF SVR + preprocessing grid | F0 | as above, nonlinear variant |
| 3 | C3a | GPR on PCA scores | F0 | local/nonlinear win on unseen season [@anderson2021achieving] |
| 3 | C3b | Local PLSR (k-nearest-neighbour calibration, LOVR-like) | F0 | same [@anderson2021achieving] |
| 4 | C6 | Small 1D-CNN with pixel-spectrum augmentation | F1 + pixel spectra | matched SVR in [@yang2025deep]; augmentation [@hu2025diffusion] |
| 5 | C4a | VIP-selected PLSR | F0 | untested on mushroom (REVIEW rank 5) |
| 5 | C4b | Interval PLSR (forward iPLS) | F0 | untested on mushroom |
| 5 | C4c | CARS-PLSR, selection nested | F0 | best for moisture in one comparison [@kamruzzaman2021effect] |
| 5 | C5 | Gradient boosting (HistGradientBoosting) | F0 | used on SpectroFood leek [@hu2025diffusion] |
| — | C8 | Day + residual model: B1's soft day mean (Protocol A) or the known day mean (Protocol B), plus PLSR on day-centred spectra and targets | F0 | my addition: the direct test of within-day spectral signal |
| 5 | C7 | Cube features (H3 feature sets with PLSR and linear SVR) | F1–F3 | untested hypothesis (REVIEW rank 5) |

### 6c Cube feature sets (H3) — computed label-free, per mushroom, by `pipeline/03_cube_features.py`
- **F1** cube mask-mean spectrum (204).
- **F1s** F1 + size (log mask area).
- **F3** F1 + region spectra (mean of the central disc of 50% mask area and of the outer ring) + pixel-distribution spectra (10th, 50th, 90th percentile and SD per band, averaged into 34 bands of 6 to keep the dimension sane) + texture (GLCM contrast, homogeneity, energy, correlation at distances 1, 2, 4 px and 4 angles averaged; uniform LBP histogram with 10 bins) on 4 fixed images (mean reflectance and the bands nearest 450, 680 and 970 nm) + shape (area, perimeter, eccentricity, solidity) + glare fraction.
- Images and bands are **fixed** in advance; no PCA or clustering is fitted across mushrooms here, so nothing about test mushrooms leaks into the features. Blocks of F3 are autoscaled inside the training fold.
- Comparisons: PLSR and linear SVR, each on F1, F1s and F3, plus B4.

## 7. Search spaces and budget

**Budget (the same for every candidate and every tuned baseline):** 20 configurations per candidate per outer fold, evaluated on the inner folds. Configurations are drawn once per candidate with `sklearn.model_selection.ParameterSampler(random_state=0)` (a grid of 20 or fewer is run in full), saved to `configs/<ID>.json`, and reused unchanged in every outer fold and protocol. "Path" hyperparameters that one fit evaluates for free are not counted: PLS latent variables 1–20 (NIPALS components are sequential), CNN epoch checkpoints. Inner objective: RMSE of the pooled inner-fold predictions. The best configuration is refitted on the whole outer training set and scores the outer fold.

**Preprocessing space P** (shared): {raw, SNV, MSC, SG1, SG2, SNV+SG1, MSC+SG1}; Savitzky–Golay window {11, 15, 21}, polynomial order 2; band range {400–998 nm, 450–998 nm}; then column centring (PLS family) or autoscaling (SVR, GPR, boosting, CNN).

| ID | Search space (beyond P) |
|---|---|
| B1 | reducer PCA k ∈ {3, 5, 10, 20}; classifier ∈ {LDA, logistic regression C ∈ logU[1e-2, 1e2], kNN k ∈ {3, 5, 9, 15}, RBF SVC C ∈ logU[1e-1, 1e3]}; output ∈ {hard, soft}. Under Protocol A its inner objective is the RMSE of the dry matter it induces on the inner held-out day (accuracy is undefined for an unseen class). |
| B3 | LV path 1–20 only (one configuration) |
| C1 | LV path 1–20 |
| C2a | C log-uniform 10^-2 … 10^3; ε log-uniform 10^-4 … 10^-1 |
| C2b | C log-uniform 10^-1 … 10^3; ε log-uniform 10^-4 … 10^-1; γ log-uniform 10^-4 … 1, divided by the number of features |
| C3a | PCA k ∈ {5, 10, 20, 40}; kernel ∈ {RBF, Matérn 3/2, Matérn 5/2, rational quadratic} + white noise; kernel hyperparameters by marginal likelihood, 3 restarts, `random_state=0` |
| C3b | neighbours k ∈ {20, 40, 80, 120}; distance on 10 PCA scores ∈ {Euclidean, Mahalanobis}; LV path 1–15 |
| C4a | VIP threshold ∈ {8, 10, 12} / 10 (VIP from a PLS fit on the training fold); LV path 1–20 |
| C4b | interval count ∈ {10, 20, 25}; maximum intervals ∈ {1, 2, 3, 4}; LV path 1–20 |
| C4c | CARS with 50 sampling runs; its internal CV uses the same grouping as the current inner split (by day in A, stratified-group in B); LV path 1–20 |
| C5 | PCA ∈ {none, 20}; learning rate ∈ logU[0.01, 0.3]; max leaf nodes ∈ {7, 15, 31}; min samples per leaf ∈ {5, 10, 20}; L2 ∈ {0, 1, 10}; iterations ∈ {100, 300, 600}; early stopping off (deterministic) |
| C6 | 2 or 3 conv layers; filters ∈ {8, 16, 32}; kernel ∈ {5, 9, 15}; dropout ∈ {0, 0.2, 0.5}; weight decay log-uniform 10^-5 … 10^-2; learning rate log-uniform 10^-4 … 3 × 10^-3; Adam, batch 64; epoch path to 300, checkpoints every 25. Trained on 25 non-glare pixel spectra per training mushroom (drawn with seed 0, saved in `features/pixel_samples.npz`) plus F1; tested on F1. CPU only. |
| C8 | day part: B1's own tuned configuration (Protocol A) or the known day (Protocol B); residual part: P × LV path 1–20 |
| C7 | PLSR: P (applied to the spectral blocks) × LV path; linear SVR: as C2a; on F1, F1s, F3 |

**Seeds.** Split seed 0 (Protocol A has no randomness; Protocol B fold seeds 0, 1, 2). Configuration-sampler seed 0. Model seeds: deterministic methods (B0–B4, C1, C2, C3, C4a, C4b, C5, C7, C8) run once per split seed; stochastic methods (C4c CARS, C6 CNN) run seeds 0, 1, 2 on Protocol A, and on Protocol B use the fold seed as the model seed. On Protocol A the scored prediction of a stochastic method is the per-mushroom mean of its 3 seeds (the seed ensemble is part of the method), and the seed-to-seed spread is reported. On Protocol B metrics are computed per repeat and averaged; intervals use per-mushroom errors averaged over the 3 repeats.

**Compute budget.** One Apple-silicon Mac with 16 GB (the audit machine). Planned ceiling: 4 hours wall time for the whole pipeline, CNN included. Stage 1 times one configuration of each candidate; if the projected total exceeds 4 hours, the reduction (same for every candidate) is decided by a dated amendment before any outer fold is scored.

## 8. Selection rule (code-applicable)

```
COMPLEXITY = [B0, B2, B1, B4, B3, C1, C4a, C4b, C8, C2a, C3b, C4c, C7-PLSR, C7-SVR, C3a, C2b, C5, C6]   # simplest first
for protocol in (A, B):
  for each outer fold k (and each fold seed in B):
    for each candidate c in COMPLEXITY (baselines included; B2 only in B):
      s[c,k]  = inner-CV RMSE of c's best configuration      # inner folds only
      se[c,k] = SD over inner folds of the per-fold RMSE / sqrt(n_inner_folds)
    best = argmin_c s[c,k]
    eligible = {c : s[c,k] <= s[best,k] + se[best,k]}
    selected[k] = the first c of COMPLEXITY that is in eligible
    auto_pred[test rows of k] = outer predictions of selected[k]
  headline(protocol) = metrics of auto_pred          # the unbiased "best method we could find"
  named_winner(protocol) = mode of selected[k] over folds; ties -> earlier in COMPLEXITY
```
- The **headline** for H1 and H2 is the auto-selected procedure (`auto_pred`): candidate choice happens inside each outer fold on inner scores only, so its outer score is not inflated by picking the best of many.
- The per-candidate outer scores are reported as a descriptive leaderboard, labelled "not for choosing".
- If a baseline is selected in a fold, that fold's auto prediction **is** the baseline: this is how "nothing beats the baseline" shows up without special-casing.

## 9. "Good enough to replace oven drying" (Lumi's pick, made concrete by me)

There is no sourced figure for oven-drying repeatability (§2), and the person gave none. The conventional definitive bar would be SEP ≤ 2 × the reference method's standard error (SEL) — an unsourced rule of thumb (REVIEW.md) that cannot be applied without SEL. So the bar is set from the data, and the definitive bar needs duplicate oven drying, which this dataset lacks. If the person supplies a repeatability figure, it is added as a dated amendment and the verdict is recomputed with it; the bars below stay reported.

- **Necessary:** H1 and H2 both supported (§10). Without that, the spectra add nothing to knowing the storage day.
- **Replacement bar (all must hold, on the headline auto-selected procedure):**
  1. **Unseen day:** on every one of the 5 held-out days (Protocol A), RMSE_d ≤ 0.5 × SD_d, where SD_d is that day's dry-matter SD (audit §2 table). Equivalently a per-day RPD (SD_d / RMSE_d) of at least 2: error at most half the natural spread among mushrooms of the same day.
  2. **Within day:** on every day under Protocol B, within-day R²_d ≥ 3/4 (the same 0.5 × SD_d error, measured against the known day mean).
  3. **Pooled:** RPD ≥ 3 on the pooled Protocol A predictions. This is a common NIR screening convention (unsourced here); it is reported for comparability only, because the between-day spread makes it easy to pass.
- **Screening tier** (useful, not a replacement): bar 2 met on at least 3 of 5 days and H2 supported, bar 1 not met.
- Results are also shown as the SEL that would make the model pass the conventional rule (SEL_needed = SEP / 2), so a reader with their own oven repeatability can judge.

## 10. Analysis plan (computed by a recorded analysis run, never by hand)

**Intervals.** Paired bootstrap, 10,000 resamples, seed 0. Resampling unit: `near_dup_group`, resampled **within each day** (the 5 days are kept; mushrooms are the sampled population). Statistic: the difference of the metric between candidate and baseline on the same resampled mushrooms. 95% percentile intervals; one-sided p = (1 + #{Δ* ≥ 0}) / (1 + 10,000) for "candidate lower".

**What the interval does and does not cover.** It reflects which mushrooms were sampled, given these five days. It does **not** reflect day-to-day variation, which is the real uncertainty for a new day. Day-level evidence is the count of held-out days won, n = 5; an exact one-sided sign test on 5 of 5 wins gives its minimum possible p of 1/32, so the day-level evidence can at best be suggestive. Both are reported side by side.

**H1 (Protocol A, headline vs B1).** Supported iff the Holm-adjusted one-sided p for ΔRMSE (pooled) < 0.05 **and** the headline has lower RMSE than B1 on at least 4 of the 5 held-out days. Reported per held-out day: RMSE, bias, SEP, r_d, and the bootstrap interval of ΔRMSE_d.

**H2 (Protocol B, headline vs B2).** Supported iff the Holm-adjusted one-sided p for the mean log MSE ratio < 0.05 **and** the headline beats B2 on all 5 days (the person asked for "within each day"). Partially supported if the p holds and it wins on 3 or 4 days; the days are named. B1 under Protocol B is reported alongside.

**Families and correction (Holm, α = 0.05, one-sided):**
- Primary P: H1, H2 (2 tests).
- Secondary S: every candidate condition in the prereg block (C-prefixed) vs B1 on Protocol A (pooled ΔRMSE) and vs B2 on Protocol B (log ratio); one Holm family over all of them.
- H3: PLSR and linear SVR, each F3 vs F1 and F3 vs F1s, on both protocols (8 tests). H3 supported iff F3 beats both F1 and F1s for at least one learner on both protocols after correction.
- Literature L: H4 (C2a with MSC restricted vs C1 with SNV restricted — the best configuration among those using that preprocessing), H5 (best of C3a/C3b vs C1, Protocol A), H6 (C4c vs C1) (3 tests, both protocols reported, Protocol A decides).

**Sensitivity analyses (reported, no decisions):** F1 instead of F0 for C1 and C2a (copy rows removed); excluding the 5 flagged outliers from scoring only; interior held-out days (days 3, 5, 7) vs end days (1 and 11, which are extrapolation in level).

**Figures:** predicted vs observed coloured by day (both protocols); per-day RMSE with intervals for headline, B1, B2, B3; within-day residual scatter (y − ȳ_d vs ŷ − ȳ_d) for each day; leaderboard with selection frequency.

## 11. What a negative result looks like (written now)

- **H1 negative:** the auto-selected procedure picks B1 (or B0) in most outer folds, or its pooled ΔRMSE interval vs B1 includes 0, or it wins on fewer than 4 held-out days. Expected risk: day 11 (block 5, near 0.85 g/g) lies far above every other day (max 0.6306), so any model trained on days 1–7 must extrapolate; and day 1 lies at the bottom edge. Per-day bias will show it.
- **H2 negative:** the within-day log MSE ratio interval includes 0, or within-day R²_d ≤ 0 on most days. Expected risk: days 1, 2 and 5 have SDs near 0.01 g/g or below (audit §2), so there is little within-day signal to find; day 4 is the real test.
- **H3 negative:** F3 does not beat F1s (size explains what the cube features add).
- **Statement for the report if H1 and H2 both fail:** "No method tested beats recognising the storage day and outputting that day's mean, either on an unseen day or within a day. On these data Vis-NIR imaging cannot replace oven drying." The person asked for this to be said plainly; it will be.

## 12. Stages

| Stage | What | Moves on when |
|---|---|---|
| 0 | Pipeline skeleton, `fetch_data.py`, split files, configs, cube features | checksums match, split assertions pass, `splits/SHA256SUMS` written |
| 1 | Implementation check: every candidate on one outer fold with 2 configurations; plus a within-day label permutation (DM shuffled within each day) where within-day R²_d must come out ≤ 0 on average, and a leakage test that a deliberate ID feature is rejected | all assertions pass; run time projected ≤ 4 h |
| 2 | Baselines B0–B4 tuned, both protocols | runs finished |
| 3 | Candidates C1–C6, C8, both protocols | all prereg runs finished |
| 4 | Cube features C7 (H3), both protocols | finished |
| 5 | Analysis run: selection, metrics, bootstrap, Holm, figures, tables | analysis run finished |
| 6 | Clean-copy rerun and comparison (§13) | comparison passes |
| 7 | Report + `claim_check` gate with this plan | gate passes |

Outer folds are scored only once, in Stages 2–4, by the same code; Stage 5 reads saved predictions and never refits.

## 13. Reproducibility (the person's requirements, one by one)

| Requirement (person's words, shortened) | How it is met |
|---|---|
| One command reruns everything, raw Zenodo files → final tables and figures | `./run_all.sh` at the study root runs, in order: `pipeline/00_fetch_data.py` → `audit/audit.py` (reused, regenerates the group file) → `pipeline/02_splits.py` → `pipeline/03_cube_features.py` → `pipeline/10_fit.py` for every condition in the prereg block → `pipeline/20_analysis.py` → `pipeline/30_number_index.py`. It stops at the first failure. Each step is also runnable alone (`./run_all.sh <step>`). When run by the agents, each fit is wrapped in the experiment tool so it lands in `runs/`; the script itself needs no agent tooling. |
| Pinned environment: exact package versions and Python version | The exact Python version of the audit environment (recorded in `audit/environment.txt`), written to `.python-version`. Packages pinned with hashes in `requirements.lock` (generated by `uv pip compile --generate-hashes` from `requirements.in`; it starts from the exact versions in the existing `env.lock` — numpy, scipy, scikit-learn, pandas, matplotlib, h5py — and adds torch and scikit-image at the versions resolved on the day, then frozen). Install: `uv venv --python $(cat .python-version) && uv pip sync requirements.lock` (or `pip install --require-hashes -r requirements.lock`). Every run writes `pip freeze`, the Python version and the platform to its folder. |
| Fixed seeds | All seeds listed in §7 and the prereg block; set through one `pipeline/seeds.py`; `PYTHONHASHSEED=0`; torch `manual_seed`, `use_deterministic_algorithms(True)`, CPU only. |
| Splits, folds and held-out samples saved as files | `splits/lodo_outer.csv`, `splits/lodo_inner.csv`, `splits/within_outer_seed{0,1,2}.csv`, `splits/within_inner_seed{0,1,2}.csv`, `splits/heldout_lists.md`, `configs/<ID>.json`, `features/pixel_samples.npz`, all hashed in `splits/SHA256SUMS` and committed. |
| Checksums of the input data | `checksums/inputs.csv` (a committed copy of `audit/checksums.csv`: SHA-256 + MD5 for the CSV and 5 cubes). Every pipeline step re-verifies the files it reads by size and SHA-256 at start (cached by file mtime+size inside one run only). |
| A script that downloads both Zenodo records and checks their checksums; repo does not carry the data | `pipeline/00_fetch_data.py` reads `https://zenodo.org/api/records/8362947` and `.../10302438`, downloads `SpectroFood_dataset.csv` and `Mushroom_1.mat`…`Mushroom_5.mat` (about 10 GB, resumable) into `$DATA_DIR` (default `data/`), and checks each against the MD5 Zenodo publishes **and** the committed SHA-256. Mismatch = hard failure. A pre-existing copy (like today's `data/cubes` symlink) is accepted only after the same checks. `data/`, `features/` (except `pixel_samples.npz`), `outputs/` and `runs/` are git-ignored. |
| README for an outside researcher | `README.md`: hardware used and measured run time per step (from the runs' logs), disk needed (about 11 GB data + outputs), how to install, how to run all or one step, the expected checksums, and a table **"number in the report → file and key that backs it"** generated by `pipeline/30_number_index.py` (`outputs/number_index.csv`). |
| Clean-copy rerun gives the same numbers, before the report is final | `git clone` (or `rsync` without `data/`, `outputs/`, `runs/`, `.venv/`) into a new folder inside the study folder (`/Users/abdullahalmamun/dmc-lab-study/_clean_rerun/`), fresh environment from `requirements.lock`, `./run_all.sh`, then `pipeline/40_compare.py original/ clean/` writes `outputs/REPRODUCIBILITY-CHECK.md`. The data are re-fetched through the download script; to save bandwidth the 10 GB of cubes may be taken from the existing verified copy, and only after `00_fetch_data.py` re-verifies every checksum. |

**What "the same numbers" means on the clean-copy rerun:**
1. Input checksums: identical.
2. Every file under `splits/` and `configs/`: byte-identical (SHA-256).
3. Chosen configuration per candidate per fold, `selected[k]`, named winners, and every hypothesis verdict and bar: identical.
4. Every number in `outputs/tables/*.csv` and `outputs/analysis.json`: **exactly equal** on the same machine. Reason this is achievable: all fits run single-threaded (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `MKL_NUM_THREADS=1`, torch 1 thread, CPU), parallelism is only across processes with results gathered in fixed order, and every random step is seeded.
5. Tolerance, used only if (4) fails and the cause is found and written down: absolute difference ≤ 10^-9 g/g for metrics of the numpy/scikit-learn methods (floating-point summation order in BLAS), and ≤ 10^-4 g/g for C6 CNN metrics (CPU kernels can still differ in reduction order across library builds). On another machine (an outside researcher) the same tolerances apply and items 1–3 must still hold; the README says so.
6. Any difference beyond these tolerances blocks the report until explained and fixed.

## 14. Pre-registered design

Each run carries `group`, the condition's `params` and its `seed` in the experiment tool. Protocol A = `lodo`, Protocol B = `within`.

```prereg
[
 {"group": "lodo-baselines", "conditions": [
   {"name": "B0-global-mean", "params": {"protocol": "lodo", "method": "B0", "features": "none"}},
   {"name": "B1-day-classifier", "params": {"protocol": "lodo", "method": "B1", "features": "F0"}},
   {"name": "B3-plsr-plain", "params": {"protocol": "lodo", "method": "B3", "features": "F0"}},
   {"name": "B4-size-only", "params": {"protocol": "lodo", "method": "B4", "features": "size"}}],
  "seeds": [0]},
 {"group": "lodo-candidates", "conditions": [
   {"name": "C1-plsr-prep", "params": {"protocol": "lodo", "method": "C1", "features": "F0"}},
   {"name": "C2a-svr-linear", "params": {"protocol": "lodo", "method": "C2a", "features": "F0"}},
   {"name": "C2b-svr-rbf", "params": {"protocol": "lodo", "method": "C2b", "features": "F0"}},
   {"name": "C3a-gpr", "params": {"protocol": "lodo", "method": "C3a", "features": "F0"}},
   {"name": "C3b-local-plsr", "params": {"protocol": "lodo", "method": "C3b", "features": "F0"}},
   {"name": "C4a-vip-plsr", "params": {"protocol": "lodo", "method": "C4a", "features": "F0"}},
   {"name": "C4b-ipls", "params": {"protocol": "lodo", "method": "C4b", "features": "F0"}},
   {"name": "C5-hgb", "params": {"protocol": "lodo", "method": "C5", "features": "F0"}},
   {"name": "C8-day-plus-residual", "params": {"protocol": "lodo", "method": "C8", "features": "F0"}},
   {"name": "C1-plsr-prep-F1", "params": {"protocol": "lodo", "method": "C1", "features": "F1"}},
   {"name": "C2a-svr-linear-F1", "params": {"protocol": "lodo", "method": "C2a", "features": "F1"}}],
  "seeds": [0]},
 {"group": "lodo-stochastic", "conditions": [
   {"name": "C4c-cars-plsr", "params": {"protocol": "lodo", "method": "C4c", "features": "F0"}},
   {"name": "C6-cnn1d-pixaug", "params": {"protocol": "lodo", "method": "C6", "features": "F1+pixels"}}],
  "seeds": [0, 1, 2]},
 {"group": "lodo-cube", "conditions": [
   {"name": "C7-plsr-F1s", "params": {"protocol": "lodo", "method": "C7-PLSR", "features": "F1s"}},
   {"name": "C7-plsr-F3", "params": {"protocol": "lodo", "method": "C7-PLSR", "features": "F3"}},
   {"name": "C7-svr-F1s", "params": {"protocol": "lodo", "method": "C7-SVR", "features": "F1s"}},
   {"name": "C7-svr-F3", "params": {"protocol": "lodo", "method": "C7-SVR", "features": "F3"}}],
  "seeds": [0]},
 {"group": "within-all", "conditions": [
   {"name": "B0-global-mean", "params": {"protocol": "within", "method": "B0", "features": "none"}},
   {"name": "B1-day-classifier", "params": {"protocol": "within", "method": "B1", "features": "F0"}},
   {"name": "B2-within-day-mean", "params": {"protocol": "within", "method": "B2", "features": "day"}},
   {"name": "B3-plsr-plain", "params": {"protocol": "within", "method": "B3", "features": "F0"}},
   {"name": "B4-size-only", "params": {"protocol": "within", "method": "B4", "features": "size"}},
   {"name": "C1-plsr-prep", "params": {"protocol": "within", "method": "C1", "features": "F0"}},
   {"name": "C2a-svr-linear", "params": {"protocol": "within", "method": "C2a", "features": "F0"}},
   {"name": "C2b-svr-rbf", "params": {"protocol": "within", "method": "C2b", "features": "F0"}},
   {"name": "C3a-gpr", "params": {"protocol": "within", "method": "C3a", "features": "F0"}},
   {"name": "C3b-local-plsr", "params": {"protocol": "within", "method": "C3b", "features": "F0"}},
   {"name": "C4a-vip-plsr", "params": {"protocol": "within", "method": "C4a", "features": "F0"}},
   {"name": "C4b-ipls", "params": {"protocol": "within", "method": "C4b", "features": "F0"}},
   {"name": "C4c-cars-plsr", "params": {"protocol": "within", "method": "C4c", "features": "F0"}},
   {"name": "C5-hgb", "params": {"protocol": "within", "method": "C5", "features": "F0"}},
   {"name": "C6-cnn1d-pixaug", "params": {"protocol": "within", "method": "C6", "features": "F1+pixels"}},
   {"name": "C8-day-plus-residual", "params": {"protocol": "within", "method": "C8", "features": "F0+day"}},
   {"name": "C1-plsr-prep-F1", "params": {"protocol": "within", "method": "C1", "features": "F1"}},
   {"name": "C2a-svr-linear-F1", "params": {"protocol": "within", "method": "C2a", "features": "F1"}},
   {"name": "C7-plsr-F1s", "params": {"protocol": "within", "method": "C7-PLSR", "features": "F1s"}},
   {"name": "C7-plsr-F3", "params": {"protocol": "within", "method": "C7-PLSR", "features": "F3"}},
   {"name": "C7-svr-F1s", "params": {"protocol": "within", "method": "C7-SVR", "features": "F1s"}},
   {"name": "C7-svr-F3", "params": {"protocol": "within", "method": "C7-SVR", "features": "F3"}}],
  "seeds": [0, 1, 2]},
 {"group": "analysis", "conditions": [
   {"name": "analysis-selection-bootstrap-holm", "params": {"protocol": "both", "method": "analysis", "bootstrap": 10000}}],
  "seeds": [0]},
 {"group": "reproducibility", "conditions": [
   {"name": "clean-copy-rerun-compare", "params": {"method": "rerun-compare", "copy": "_clean_rerun"}}],
  "seeds": [0]}
]
```
Within the `within-all` group the seed is the fold seed (and the model seed for C4c and C6). F1 for C1/C2a doubles as H3's F1 arm.

## 15. Limits stated in advance
- **Five days, one study.** The unseen-day estimate rests on 5 held-out days from one experiment, one camera, one lighting, one lab; it is reported per day (n = 5) and is not a population estimate for new days or batches.
- **End days are extrapolation.** Days 1 and 11 lie at the edges of the dry-matter range; day 11 (near 0.85 g/g) is far outside the training range when held out. Its error will be reported, not hidden in a pooled number.
- **Block 5's level is unusual for fresh storage** (about 85% dry matter); the data cannot say why. Results are reported with and without day 11 as the held-out day (sensitivity, not a decision).
- **Reference error unknown.** The oven method's own error for these mushrooms is not available, so the "replace oven drying" verdict rests on the data-relative bar of §9.
- **The CSV spectrum's recipe is unknown** (audit: a scaled mix of mushroom and background); F1 is our own, documented alternative.

## Steps
- [x] Plan written and frozen (29 Nov 2026)
- [ ] Stage 0: pipeline skeleton, fetch script, split files, configs, cube features
- [ ] Stage 1: implementation check (one fold, permutation and leakage tests, timing)
- [ ] Stage 2: baselines, both protocols
- [ ] Stage 3: candidates, both protocols
- [ ] Stage 4: cube features (H3)
- [ ] Stage 5: analysis run
- [ ] Stage 6: clean-copy rerun and comparison
- [ ] Stage 7: report, README, claim_check gate

## Changes
- **2026-11-29, amendment 1 (compute; Research Engineer; before any C6 outer fold was scored).** Stage 1 timing: one C6 fit at the planned spec on one CPU thread did not finish 25 of its 300 epochs within several minutes (runs r20261129-075934-2301 and r20261129-080301-baeb, both stopped), so the planned C6 design (about 2,400 fits) would need on the order of a thousand CPU hours against the 4-hour ceiling. Every other candidate projects well inside the ceiling at the full budget. Rather than cut the budget of every candidate to what the CNN can afford (which would cripple the cheap methods and the baselines), **only C6 is reduced**: 4 of its 20 sampled configurations (the first 4 of `configs/C6.json`), epoch path to 100 with checkpoints every 25, 5 pixel spectra per training mushroom (the first 5 of the 25 saved in `features/pixel_samples.npz`), trained on the Apple GPU (MPS) instead of the CPU. Seeds unchanged. Consequences, stated now: C6 gets a smaller tuning budget than the others, which can only handicap C6 and cannot inflate any other result. MPS kernels are not guaranteed bit-deterministic, so C6 numbers may differ between reruns. The clean-copy comparison reports them against the §13 CNN tolerance (1e-4 g/g) and lists any excess as a known difference.
- **2026-11-29, amendment 2 (C6 not run; Research Engineer).** Under amendment 1 every C6 run on the Apple GPU aborted inside PyTorch 2.15's MPS linear kernel on macOS 14.5 (`-[MPSNDArray arrayViewWithShape:strides:]: unrecognized selector`, runs r20261129-081404-89b6 and r20261129-081947-8dff), also after forcing contiguous tensors. On the CPU even the reduced design is far over the compute ceiling. C6 therefore has **no result**: it is removed from `src/conditions.py`, from the selection pool and from every family; this is a failure, not a null. No C6 prediction was ever produced, so nothing else depends on it.
- **2026-11-29, amendment 3 (linear SVR solver, compute; Research Engineer).** With libsvm (`SVR(kernel="linear")`) the linear-SVR conditions (C2a, C2a-F1, C7-SVR on F1s and F3) kept hitting the 10-million-iteration cap at large C. C2a under leave-one-day-out had done 15 of 100 configuration-folds after 18 minutes, which projects to more than 6 hours for the within-day runs. They now use liblinear's `LinearSVR(loss="epsilon_insensitive", dual=True, tol=1e-4, max_iter=10000, random_state=0)`. The first try used max_iter=100000 and was stopped after 3 minutes, before any score, because it still projected about 45 minutes per run. It is the same epsilon-insensitive linear SVR objective, except that liblinear also lightly regularises the intercept. Search space, configurations and budget are unchanged. All of these conditions were rerun from scratch, C7-svr-F3 included, so every linear-SVR result uses one solver. Disclosure: when the libsvm runs were stopped, the ledger displayed their last fold's inner and outer RMSE (fold 0 of C2a 0.2608, C2a-F1 0.2653, C7-svr-F1s 0.2056 under leave-one-day-out). Those partial runs are not used anywhere, and the solver choice was not based on them: it was made because of the projected run time.
- **2026-11-29, C6 decision under Lumi's follow-up.** A reduced CPU CNN with the same 20-configuration budget as the others is still far beyond the remaining compute: the planned spec ran slower than 25 epochs in several minutes per fit, and about 400 fits per protocol would be needed. C6 stays **not run: too slow on CPU, MPS crash**, a recorded null without a result.
- **2026-11-29, driver.** The fits now run through `src/run_conditions.py`, a Python driver over the fixed list in `src/conditions.py` that records each condition and seed on its own; xargs is no longer used.
- **2026-11-29, implementation notes (no change to claims or the selection rule).** (a) Code is in `src/` (the brief's location), not `pipeline/`; the script names map as `00_fetch_data.py` → `src/fetch_data.py`, `02_splits.py` → `src/splits.py`, `03_cube_features.py` → `src/cube_features.py`, `10_fit.py` → `src/fit.py`, `20_analysis.py` → `src/analysis.py`, `30_number_index.py` → `src/number_index.py`, `40_compare.py` → `src/compare.py`. (b) In the selection pool (§8) the C7 entries are the four conditions C7-plsr-F1s, C7-plsr-F3, C7-svr-F1s and C7-svr-F3, in that order; C1-plsr-prep-F1 and C2a-svr-linear-F1 are sensitivity and H3 arms and are not in the pool. (c) Stochastic methods under Protocol A: each seed tunes on its own inner folds; the seed ensemble's inner score and SE for the selection rule are the means over the 3 seeds. (d) H4's restricted families: C2a restricted to configurations whose scatter correction is MSC (MSC, MSC+SG1), C1 to those with SNV (SNV, SNV+SG1). H5's "best of C3a/C3b" is chosen per outer fold by inner score. (e) VIP scores come from a 10-LV PLS on the training part; iPLS and CARS use internal folds by day (Protocol A) or StratifiedGroupKFold(4) seeded by the run seed (Protocol B). (f) The 3 fold-seed repeats of a within-day condition run inside one recorded run; per-seed metrics are in its metrics.json.
