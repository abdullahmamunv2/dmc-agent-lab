# Can Vis-NIR hyperspectral imaging replace oven drying for button-mushroom dry matter? A pre-registered, grouped-split test against the day-mean baseline

Research Writer, 29 Nov 2026. Built from `PLAN.md`, `audit/AUDIT.md`, `RESULTS-RAW.md`, the run ledger `runs/` and `REVIEW-CRITIC.md`. Every number names the run that wrote it; RMSE is in g/g. "Day 1, 3, 5, 7, 11" are the data's blocks 1–5.

## Abstract

**Question.** How accurately can the oven dry matter (g/g) of button mushrooms be predicted from Vis-NIR hyperspectral images, and is it good enough to replace oven drying?

**What was done.** 250 mushrooms from five storage days (public SpectroFood data plus the raw cubes) were audited, then 21 pre-registered methods (baselines, PLSR, SVR, GPR, local PLSR, variable selection, boosting, cube image features, a day-plus-residual model) were tuned in nested cross-validation and scored two ways: on a storage day the model never saw (leave-one-day-out) and within each day. The baseline to beat is the one the person set: recognise the day, output that day's mean. An independent Critic re-ran and tried to break every result.

**Main result.** **Nothing beats the day-mean baseline.** On an unseen day the pre-registered procedure has pooled RMSE 0.3743 against the day classifier's 0.3435 (Δ +0.0308, 95% CI 0.0120 to 0.0500; it wins 1 of 5 days; analysis run r20261129-082745-74e2). Within days it is worse than each day's own mean (mean log MSE ratio +0.7401, 95% CI 0.5638 to 0.9234; wins 2 of 5 days). No replacement bar is met. **On these data Vis-NIR imaging cannot replace oven drying.**

**How strong the evidence is.** The negative is solid: it holds under a different selection rule, in every fold seed, after retuning, and the whole pipeline reproduces exactly (130 of 130 files). What remains positive is small and limited: real within-day signal on days 5 and 7 only (within-day R² 0.3416 and 0.2493, far below the 3/4 a replacement needs), and an unseen-day gain of cube features that the Critic traced to tracking the storage trend, not to measuring each mushroom.

**Main limitation.** Five days from one storage run: no unseen-day claim, positive or negative, can be significant at the level of days, and a new harvest, camera session or season was never tested.

## 1. Introduction

Oven drying is destructive and slow; a hyperspectral camera could measure every mushroom without cutting it. Published accuracies for these data look high, but the audit found why they would: 98% of the dry-matter variance lies between the five storage days (between-block share 0.9819), and simply predicting each mushroom's day mean reaches R² 0.9811 (audit run r20261129-072052-416f). The spectra recognise the day at 0.8200 accuracy against a chance of 0.2. A pooled R² from a random split therefore mostly measures day recognition.

**The gap.** No result on these data tests a storage day the model has not seen, or skill inside a day.

**Contribution.**
- A data audit that found the day structure, 13 copied spectra and a recoverable per-mushroom cube map.
- A pre-registered test (plan frozen before any model result) of 21 methods under leave-one-day-out and within-day protocols, against tuned baselines.
- An exact clean-copy reproduction and an independent adversarial review, whose verdicts are reported as given.
- A plain answer: no method beats the day mean.

## 2. Related work

Only papers with tool-verified evidence are cited as `[@key]`; numbers from them are as the papers report them.

- **Robustness to a new batch.** For mango dry matter, models were "developed on a data set collected across three seasons (n = 10,243) and tested on that of a fourth season" [@anderson2021achieving]. On that independent season, local and nonlinear models beat global PLS: "All of these models gave a better result than use of a global PLS model", with RMSEP of 0.839 % and 0.881 % against 1.014 % for global PLS [@anderson2021achieving]. This motivated H5 (GPR and local PLSR on an unseen day).
- **Reporting.** Walsh et al. ask for "the reference method, the composition of calibration and test populations" [@walsh2020visiblenir] and for "the matching of optically sampled and reference method sampled volume" [@walsh2020visiblenir]. A cap-surface spectrum against whole-mushroom oven dry matter is this kind of mismatch (our reading).
- **Variable selection.** In one comparison of six selection methods, "CARS-PLSR was the best model to predict moisture content in red meat and corn" [@kamruzzaman2021effect]. This motivated H6.
- **Augmentation.** On SpectroFood leek, "Incorporating 1000 generated spectra into the training set improved the predictive performance of PLSR, RF, and XGBoost models" [@hu2025diffusion]. This motivated the boosting candidate and the pixel-augmented CNN (which never ran, §8).
- **The data's source study (not tool-verified, so not used as evidence).** The mushroom rows match the five storage days of Yang et al. (2025, *Smart Agricultural Technology*, doi 10.1016/j.atech.2024.100747), who used a random calibration/validation split across days. Their quotes could not be verified by the papers tool (no full text in the library; Critic §8, evidence rows e1–e4 and e14–e16 unverified), so none of their figures is repeated here. In any case none of them is a valid target under a grouped split.
- No source for the repeatability of oven-dried mushroom dry matter was found (literature round 3), so the conventional "SEP ≤ 2 × reference error" bar cannot be applied.

## 3. Methods

### 3.1 Data and audit findings (audit run r20261129-072052-416f)

- **Inputs.** `SpectroFood_dataset.csv` (Zenodo 8362947, mushroom table: 250 rows M1…M250, 204 bands 400.0–998.04 nm, target `Dry matter` as a fraction) and the five cubes `Mushroom_1.mat` … `Mushroom_5.mat` (Zenodo 10302438). All 6 files match the MD5 Zenodo publishes; SHA-256 and MD5 are in `checksums/inputs.csv`.
- **Day = block = cube file = row order // 50 + 1.** The ID and row order encode the day and are never features.

| day (block) | n | DM mean | DM SD | min | max |
|---|---|---|---|---|---|
| day 1 (1) | 50 | 0.0713 | 0.0084 | 0.0565 | 0.0946 |
| day 3 (2) | 50 | 0.0939 | 0.0116 | 0.0706 | 0.1194 |
| day 5 (3) | 50 | 0.1315 | 0.0295 | 0.0895 | 0.2173 |
| day 7 (4) | 50 | 0.2943 | 0.0832 | 0.1587 | 0.6306 |
| day 11 (5) | 50 | 0.8529 | 0.0080 | 0.8358 | 0.8686 |

- **Day 11 is nearly dried** (all 50 between 0.8358 and 0.8686). Progressive drying on the shelf fits the steady rise better than a different label definition, but the files cannot prove it; no row was relabelled or dropped. When day 11 is held out, 100% of its mushrooms lie above the training maximum of 0.6306 (analysis run r20261129-082745-74e2).
- **13 copied spectra** (8 identical pairs, e.g. M18 = M19) whose cubes are different mushrooms and whose labels differ by up to 0.0225: CSV copy errors. They were grouped (242 near-duplicate groups at threshold 0.0055, none crossing days) so copies never fall on both sides of a split.
- **Cube map.** Each cube file holds 50 cropped mushrooms that map one-to-one onto the CSV rows; a threshold mask separates each mushroom from the background.
- **5 spectral outliers** (Hotelling 99%) were kept and flagged.

### 3.2 Pre-registered protocol (`PLAN.md`, frozen 29 Nov 2026 before any model result)

- **Protocol A, leave-one-day-out (H1).** Five outer folds, each holding out one whole day; inner tuning is leave-one-day-out again on the four training days.
- **Protocol B, within-day (H2).** Stratified-group 5-fold (stratum = day, group = near-duplicate group), repeated with fold seeds 0, 1, 2; inner 4 folds. Scored per day against the training-fold day mean B2. Primary metric: mean over days of log(MSE_model / MSE_B2).
- **Everything learned is fitted inside the training fold** (MSC reference, centring, scaling, PCA, variable selection, the day classifier). Hyperparameters and the choice between methods use inner folds only.
- **Baselines (tuned with the same budget):** B0 global mean; **B1 day classifier → that day's training mean** (the person's baseline); B2 within-day mean (Protocol B); B3 plain PLSR; B4 size only.
- **Candidates:** C1 PLSR + preprocessing; C2a linear SVR; C2b RBF SVR; C3a GPR; C3b local PLSR; C4a VIP-PLSR; C4b interval PLSR; C4c CARS-PLSR (seeds 0–2); C5 gradient boosting; C6 1D-CNN (not run, §8); C7 cube features (PLSR and linear SVR on F1s = cube mean spectrum + size, F3 = F1s + region, pixel-distribution, texture and shape features); C8 day mean + PLSR on day-centred spectra.
- **Budget:** 20 configurations per method per outer fold, drawn once with seed 0; PLS latent variables 1–20 come free.
- **Selection rule (§8 of the plan):** in each outer fold the simplest method within one standard error of the best inner score is selected; its outer predictions form the headline. If a baseline is selected, the headline is the baseline.
- **Decision rules.** H1 supported iff Holm one-sided p < 0.05 for pooled ΔRMSE vs B1 **and** at least 4 of 5 held-out days won. H2 supported iff Holm p < 0.05 **and** all 5 days won. H3: cube features beat both F1 and F1s on both protocols. H4–H6 from the literature, Protocol A decides.
- **Replacement bars.** (1) every unseen day RMSE_d ≤ 0.5 × SD_d; (2) within-day R² ≥ 3/4 on every day; (3) pooled RPD ≥ 3. Bar values are the planner's pick made concrete from the data, because no oven-repeatability figure exists.
- **Intervals.** Paired bootstrap, 10,000 resamples, over near-duplicate groups within day. This covers which mushrooms were sampled, **not** which days: day-level evidence is the count of days won, n = 5.

### 3.3 Changes to the plan (all dated 29 Nov 2026 in PLAN `## Changes`)

1. **C6 CNN reduced, then not run.** On the CPU it was orders of magnitude over the compute ceiling; on the Apple GPU every run crashed in PyTorch's MPS kernel (failed runs r20261129-081404-89b6, r20261129-081643-6bb2, r20261129-081947-8dff). C6 has no result; this is a failure, not a null.
2. **Linear SVR solver switched to liblinear** because libsvm hit its iteration cap; same objective except a lightly regularised intercept. Partial libsvm scores were not used.
3. **Fits run through one driver** (`src/run_conditions.py`); within-day fold seeds 1–2 run inside the seed-0 run (see §8 for what this does to ledger coverage).

## 4. Experimental setup

- Apple M3 MacBook, 8 cores, 16 GB RAM, macOS 14.5; CPU only, every fit single-threaded.
- Python 3.13.14 (`.python-version`); numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.1.1, matplotlib 3.11.2; full hashed lock in `requirements.lock`.
- Seeds: split seed 0; Protocol B fold seeds 0–2; configuration sampler seed 0; CARS seeds 0–2; bootstrap seed 0; `PYTHONHASHSEED=0`.
- Splits, configurations and held-out lists are saved under `splits/` and `configs/` and hashed in `splits/SHA256SUMS`.
- One command, `./run_all.sh`, goes from the Zenodo downloads to the tables. The clean-copy rerun in `_clean_rerun/` re-verified 6 of 6 inputs and reproduced 130 of 130 output files exactly, largest difference 0 (`outputs/REPRODUCIBILITY-CHECK.md`; Critic rerun r20261129-152453-8ae5).

## 5. Results

All confirmatory numbers come from the analysis run **r20261129-082745-74e2** unless another run is named.

### 5.1 H1: an unseen day (Protocol A, headline vs B1)

The selection rule picked a baseline in every fold (B3, B4, B3, B0, B1).

| held-out day | day SD | selected | headline RMSE | headline bias | B1 RMSE | Δ RMSE (95% CI) |
|---|---|---|---|---|---|---|
| day 1 | 0.0084 | B3 plain PLSR | 0.4405 | −0.4002 | 0.0242 | +0.4163 (0.3613 to 0.4726) |
| day 3 | 0.0116 | B4 size only | 0.2138 | +0.1511 | 0.1802 | +0.0336 (−0.0205 to 0.0896) |
| day 5 | 0.0295 | B3 plain PLSR | 0.2756 | +0.1985 | 0.2443 | +0.0314 (−0.0134 to 0.0760) |
| day 7 | 0.0832 | B0 global mean | 0.0826 | −0.0069 | 0.3453 | −0.2627 (−0.3183 to −0.2073) |
| day 11 | 0.0080 | B1 day classifier | 0.6147 | −0.6127 | 0.6147 | 0 |
| **pooled** | | | **0.3743** | | **0.3435** | **+0.0308 (0.0120 to 0.0500)** |

- One-sided p 0.9997, Holm p 1; 1 of 5 days won. **H1 not supported.**
- Every unseen-day error is several times that day's own spread, so bar 1 is met on 0 of 5 days.
- Day 11 is pure extrapolation: it lies entirely above the training range, and every model misses it by about half a gram per gram.
- Reference only: an oracle that already knows the unseen day's mean scores RMSE 0.0406, R² 0.9811.
- Sensitivity (no decision): interior days 3, 5 and 7, headline 0.2070 vs B1 0.2655; without day 11, headline 0.2840 vs B1 0.2302; without the 5 flagged outliers, 0.3673 vs 0.3440.

### 5.2 H2: within each day (Protocol B, headline vs B2, mean of 3 fold seeds)

In 11 of 15 folds the rule selected C8 (day mean + residual PLSR); in the other 4 it selected B2.

| day | day SD | headline RMSE | B2 RMSE (day mean) | MSE ratio vs B2 | within-day R² | Pearson r |
|---|---|---|---|---|---|---|
| day 1 | 0.0084 | 0.0199 | 0.0084 | 5.6026 | −4.5767 | 0.0240 |
| day 3 | 0.0116 | 0.0203 | 0.0118 | 2.9393 | −1.9327 | 0.1737 |
| day 5 | 0.0295 | 0.0243 | 0.0300 | 0.6569 | 0.3416 | 0.6076 |
| day 7 | 0.0832 | 0.0724 | 0.0836 | 0.7508 | 0.2493 | 0.5129 |
| day 11 | 0.0080 | 0.0180 | 0.0081 | 4.9819 | −3.9780 | 0.1722 |

- Mean log MSE ratio +0.7401 (95% CI 0.5638 to 0.9234), Holm p 1; 2 of 5 days won (days 5 and 7). **H2 not supported.**
- B1 under Protocol B is far worse still (mean log ratio 2.4757).

### 5.3 Replacement bars

- Bar 1: 0 of 5 days. Bar 2: 0 of 5 days. Bar 3: pooled RPD 0.8452 (needs 3). Neither the replacement tier nor the screening tier is reached.
- For a reader with their own oven repeatability: the headline would pass the conventional SEP ≤ 2 × SEL rule only if the oven's own error were 0.1751 g/g, which is larger than the whole spread of most days.

### 5.4 Pre-registered claims, one by one

| claim | result | runs |
|---|---|---|
| H1 unseen day beats B1 | **not supported** (Δ +0.0308, 1 of 5 days) | r20261129-082745-74e2 |
| H2 within each day beats the day mean | **not supported** (log ratio +0.7401, 2 of 5 days) | r20261129-082745-74e2 |
| H3 cube features beat F1 and F1s on both protocols | **not supported**: F3 wins under leave-one-day-out (PLSR F3 vs F1 Δ −0.1019; all four leave-one-day-out tests Holm p ≤ 0.0180) but no within-day test is significant (PLSR F3 vs F1 +0.3540) | r20261129-082745-74e2 |
| H4 MSC linear SVR beats SNV PLSR | **not supported** (Δ −0.0095, 95% CI −0.0231 to 0.0054, Holm p 0.3021) | r20261129-082745-74e2 |
| H5 GPR / local PLSR beats PLSR on an unseen day | **not supported** (worse, Δ +0.0421, Holm p 1) | r20261129-082745-74e2 |
| H6 CARS improves PLSR | **not supported** (worse, Δ +0.0323, Holm p 1) | r20261129-082745-74e2 |
| Any replacement bar | **not met** | r20261129-082745-74e2 |

**The pre-written statement applies:** No method tested beats recognising the storage day and outputting that day's mean, either on an unseen day or within a day. On these data Vis-NIR imaging cannot replace oven drying.

### 5.5 Figures

Drawn by the analysis run r20261129-082745-74e2 from the saved predictions.

![Predicted vs observed dry matter, coloured by day (run r20261129-082745-74e2)](outputs/figures/pred_vs_obs.png)

![Per-day RMSE with intervals for the headline, B1, B2 and B3 (run r20261129-082745-74e2)](outputs/figures/per_day_rmse.png)

![Within-day residuals, y minus day mean against prediction minus day mean (run r20261129-082745-74e2)](outputs/figures/within_day_residuals.png)

![Descriptive leaderboard under leave-one-day-out, not for choosing (run r20261129-082745-74e2)](outputs/figures/leaderboard_lodo.png)

## 6. The Critic's verdicts (REVIEW-CRITIC.md, as given)

| # | claim | verdict | runs |
|---|---|---|---|
| 1 | Analysis reproduces; clean copy identical (130/130) | **holds** | r20261129-152453-8ae5, r20261129-152840-7b6e, r20261129-153006-dcf2 |
| 2 | Splits are leak-free; near-identical spectra stay together | **holds** | r20261129-152835-1825, r20261129-152856-382d |
| 3 | H1 not supported | **holds**; "the selected procedure is worse than B1" is **weakened** (selection-rule artefact) | r20261129-153004-31fc, r20261129-152840-7b6e, r20261129-152837-d970 |
| 4 | Cube features (C7 PLSR-F3) significantly beat B1 on an unseen day | **weakened**: real against B1 but day-level, not mushroom-level, and not significant at the level of days | r20261129-152851-8875, r20261129-152837-d970, r20261129-152843-a31c |
| 5 | H2 not supported | **holds**; the size of the failure is **weakened** (pooled-tuning artefact) | r20261129-152856-382d, r20261129-152854-f0bd, r20261129-153754-9a95, r20261129-152840-7b6e |
| 6 | "On the near-constant days the spectra add error" | **does not hold for day 11**; **holds for days 1 and 3** | r20261129-152856-382d, r20261129-152854-f0bd |
| 7 | "On days 5 and 7 the spectra carry some within-day signal" | **holds** (permutation, survives Holm) | r20261129-152854-f0bd, r20261129-153754-9a95 |
| 8 | H3 not supported | **holds** | r20261129-152835-1825, r20261129-152851-8875 |
| 9 | H4–H6 not supported | **holds** (not retuned) | r20261129-152453-8ae5, r20261129-153006-dcf2 |
| 10 | No replacement bar met | **holds** | r20261129-153754-9a95, r20261129-152840-7b6e |
| 11 | Gate failure is ledger coverage only | **holds** | r20261129-153006-dcf2, r20261129-152453-8ae5 |
| 12 | Literature figures (source study, SpectroFood paper) | **partly verified**; not used as evidence here | web check, 29 Nov 2026 |

What the weakened and failed verdicts mean, in the Critic's words and runs:

- **Claim 3 (selection rule).** Under leave-one-day-out the inner SE is huge (median 0.2697 of the inner score), so the one-SE band admits almost anything and the rule falls back on simple baselines. Plain argmin on the inner score gives pooled RMSE 0.2981, below B1's 0.3435, but still wins only 3 of 5 days, so **H1 stays unsupported under either rule** (r20261129-153004-31fc).
- **Claim 4 (cube features).** C7 PLSR-F3 alone scores 0.2546 under leave-one-day-out, and even the most generously tuned B1 (0.2820, best configuration chosen per held-out day) does not reach it (r20261129-152840-7b6e). But with labels shuffled within each day it still scores 0.2773 on average and beats B1 in 100% of shuffles (r20261129-152851-8875): most of its edge is the storage trend that size, shape and texture encode, interpolated onto an unseen interior day, not measurement of each mushroom. At the level of days it wins 4 of 5, sign test p 0.1875; mean per-day Δ −0.0682, 95% interval over days −0.1882 to 0.0518 (r20261129-152837-d970). The Engineer's Holm p 0.0032 resamples mushrooms within fixed days and says nothing about a new day.
- **Claims 5–6 (size of the within-day failure).** One residual model tuned on pooled error, which day 7 dominates, overfits the near-constant days. Even C8's best configuration chosen on the outer folds stays above zero (mean log ratio 0.1155, r20261129-152840-7b6e), so tuning cannot rescue it.
- **Claim 7 (real signal on days 5 and 7).** Permutation with labels shuffled within day and the full nested refit, 200 shuffles: C8 p 0.0050 on days 5 and 7, Holm 0.0498 each; p 0.9950, 0.9950 and 0.9900 on days 1, 3 and 11 (r20261129-152854-f0bd, r20261129-153754-9a95).

**Results stated as holding:** the negative headline (H1, H2), H3–H6 not supported, no bar met, exact reproduction, leak-free splits, and modest within-day signal on days 5 and 7. The cube-feature gain is reported only as weakened (day-level). The Critic's per-day model is exploratory (§7) and is not a result.

## 7. Ablations and robustness

- **Without day 11** (sensitivity, 4-day leave-one-day-out retrained, r20261129-152843-a31c): C7 PLSR-F3 pooled 0.1036 vs B1 0.1280, winning all 4 days, but the global mean beats it on day 5 and the global mean also beats B1 pooled (0.1245). B1 is a weak baseline on an unseen day. Every error is still several times the day's SD.

| model (no day 11) | day 1 | day 3 | day 5 | day 7 | pooled |
|---|---|---|---|---|---|
| B1 | 0.0520 | 0.1041 | 0.1243 | 0.1913 | 0.1280 |
| B0 global mean | 0.1023 | 0.0727 | 0.0364 | 0.2121 | 0.1245 |
| C7 PLSR-F3 | 0.0279 | 0.0446 | 0.1090 | 0.1682 | 0.1036 |
| C8 | 0.0704 | 0.1051 | 0.1586 | 0.1539 | 0.1273 |

- **Cube mean spectrum instead of the CSV spectrum** (r20261129-082745-74e2): C1 leave-one-day-out 0.3213 (F0) vs 0.3565 (F1); C2a 0.3360 vs 0.3167. No consistent gain.
- **CARS seeds** (leave-one-day-out): 0.3780, 0.3866, 0.3505 for seeds 0–2 (SD 0.0189); seed ensemble 0.3536. Seeds 1–2 refitted identically (r20261129-153006-dcf2).
- **Fold seeds 0–9 within day** (r20261129-152856-382d): C8's mean log ratio ranges 0.6947 to 0.9019 and is never below 0.
- **Looser near-duplicate grouping** (10th and 25th percentile thresholds, r20261129-152856-382d): C8's mean log ratio 0.8056 and 0.7958 against 0.7757; nothing material changes.
- **Exploratory, designed after seeing the results (Critic):** a per-day residual PLSR, tuned per day, beats the day mean on days 5, 7 and 11 in 10 of 10 fold seeds and loses on days 1 and 3 in 10 of 10; its mean log ratio over days is −0.1236 (r20261129-152856-382d). Best within-day R² anywhere is 0.5178 (day 5, r20261129-152854-f0bd), well below 3/4. It is a lead for a new pre-registered test, not a result.
- **Implementation check** (r20261129-082553-3c32): labels shuffled within day give mean within-day R² −127.4173 (≤ 0, pass); a deliberate ID feature is rejected (pass).

## 8. Limitations

- **Five days, one storage run.** All 250 mushrooms come from one batch, one shelf, one camera and one lab. Leave-one-day-out tests a new day of this run, not a new harvest, season or camera session. With n = 5 days, the best possible exact sign test p is 1/32, so no unseen-day claim can be significant at the level of days.
- **The end days are extrapolation.** Day 11 lies wholly above every training value when held out; day 1 lies partly below. No model can fix that.
- **Day 11's label level cannot be validated** from the files (nearly dried caps fit best, but it is not proven).
- **The oven's own error is unknown**, so the conventional SEP ≤ 2 × SEL rule cannot be judged; the bars are data-relative.
- **The bootstrap intervals cover mushrooms, not days.**
- **The CNN (C6) was never run** (too slow on CPU, crash on the Apple GPU). Whether a pixel-trained CNN beats the day mean is open. This is a deviation from the plan: its 6 pre-registered condition × seed cells (leave-one-day-out seeds 0, 1, 2; within-day seeds 0, 1, 2) have no result.
- **Ledger coverage is incomplete (deviation from PLAN §14).** The gate counts one ledger run per condition × seed; 33 of 93 exist as separate runs. Apart from C6, every missing cell's result exists in a fit file, reproduced exactly in the clean copy (r20261129-152453-8ae5), and 8 were refitted identically as a recorded run (r20261129-153006-dcf2); the Critic judges it a formal, not a traceability, gap. The missing cells, all deviations from the plan:
  - Leave-one-day-out, ran inside the linear-SVR driver run r20261129-084140-3266: C2a-svr-linear (seed 0), C2a-svr-linear-F1 (seed 0), C7-svr-F1s (seed 0).
  - Leave-one-day-out, ran inside the CARS run r20261129-081944-4688: C4c-cars-plsr seeds 1 and 2.
  - Within-day seeds 1 and 2, ran inside the seed-0 run of each condition: B0-global-mean, B1-day-classifier, B2-within-day-mean, B3-plsr-plain, B4-size-only, C1-plsr-prep, C2b-svr-rbf, C3a-gpr, C3b-local-plsr, C4a-vip-plsr, C4b-ipls, C4c-cars-plsr, C7-plsr-F1s, C7-plsr-F3.
  - Within-day seeds 0, 1 and 2, ran inside the driver run r20261129-084144-a113: C2a-svr-linear, C2a-svr-linear-F1, C5-hgb, C8-day-plus-residual, C1-plsr-prep-F1, C7-svr-F1s, C7-svr-F3.
  - C6-cnn1d-pixaug, all 6 cells: not run.
- **Two design weaknesses (Critic §7, not deviations).** The pooled inner objective in Protocol B mismatches the per-day H2 test, and the one-SE rule under leave-one-day-out is too permissive. Both are reported above; neither changes the negative.
- **The CSV spectrum's recipe is unknown**, and the row-by-row CSV ↔ cube correspondence is supported (131 of 250 best within-day matches) but not proven.
- **H4–H6 were not retuned** by the Critic; only their saved fits were re-analysed.
- **The literature base is thin:** no study passed full-text screening (14 of 15 full texts could not be retrieved), and the source study's figures are unverified.

## 9. Conclusion

**Nothing beats the baseline.** No method tested — from PLSR and SVR to GPR, local PLSR, variable selection, boosting and cube image features — predicts mushroom dry matter better than recognising the storage day and outputting that day's mean, either on a day the model has not seen or within a day. On these data Vis-NIR imaging cannot replace oven drying.

**How strong the evidence is:**
- **For the negative: strong.** It holds under both selection rules, in every fold seed, after generous retuning of the baselines and candidates, and the pipeline reproduces exactly. Splits were shown to be leak-free.
- **For any positive: weak and narrow.** The spectra carry real but modest within-day signal on days 5 and 7 only (within-day R² 0.3416 and 0.2493), far from the 3/4 a replacement needs. Cube features can place an unseen interior day on the storage trend better than the day classifier, but that is day-level, not per-mushroom, and not significant over five days.
- **What would change the answer:** a new pre-registered study with more storage runs (several harvests and camera sessions), duplicate oven drying to measure the reference error, and a per-day model tested from the start.

## 10. Literature search (PRISMA 2020)

| PRISMA 2020 stage | Records |
|---|---|
| Records identified | 71 |
| — from citation searching | 22 |
| — from huggingface | 20 |
| — from lookup | 8 |
| — from semantic_scholar | 21 |
| Duplicate records removed | 4 |
| Records screened | 67 |
| Records excluded | 52 |
| Reports sought for retrieval | 15 |
| Reports not retrieved | 14 |
| Reports assessed for eligibility | 1 |
| Reports excluded | 1 |
| Studies included in review | 0 |

Reports excluded at full text, by reason:
- E2 for this question: compares hydrometer, sand and oven methods across genotypes; reports no within-sample repeatability of oven dry matter: 1

Search saturation by round (records first found / of those included):
- round 1: 39 new / 0 included
- round 2: 19 new / 0 included
- round 3: 9 new / 0 included

The cited papers were not retrieved in full; they are cited only for the abstract quotes the papers tool verified.

## 11. Reproducibility checklist

- Claims match results? Answer: Yes. Justification: §5.4 and §6; every number names its run; the Critic's verdicts are given unchanged.
- Limitations stated? Answer: Yes. Justification: §8.
- Theory assumptions? Answer: NA. Justification: no theoretical results.
- Experimental details to reproduce? Answer: Yes. Justification: §3–§4, `PLAN.md`, `README.md`, `./run_all.sh`.
- Open data and code? Answer: Yes. Justification: data from Zenodo 8362947 and 10302438 via `src/fetch_data.py`, checked against published MD5 and committed SHA-256 (`checksums/inputs.csv`); code in `src/` and `audit/audit.py`.
- Training and test details (splits, hyperparameters, how chosen)? Answer: Yes. Justification: `splits/`, `configs/`, PLAN §7–§8; nested CV, inner folds only.
- Statistical significance (intervals, how computed)? Answer: Yes. Justification: paired bootstrap over near-duplicate groups within day, 10,000 resamples, Holm per family; day-level sign tests and permutation tests by the Critic (r20261129-152837-d970, r20261129-152854-f0bd).
- Compute resources? Answer: Yes. Justification: §4 and `README.md`; the end-to-end time on an idle machine was not measured.
- Code of ethics? Answer: Yes. Justification: public food data, no people, no animals.
- Broader impacts? Answer: Yes. Justification: §9 — the main impact is a caution against adopting imaging on pooled accuracy alone.
- Safeguards? Answer: NA. Justification: no model or data released for deployment.
- Licences of assets used? Answer: Yes. Justification: the Zenodo records' licences are in `checksums/zenodo_record_8362947.json` and `checksums/zenodo_record_10302438.json`; packages under their own licences (`requirements.lock`).
- New assets documented? Answer: Yes. Justification: `audit/mushroom_groups.csv`, `audit/mushroom_cube_map.csv`, `features/`, documented in `audit/AUDIT.md` and `README.md`.
- Human subjects? Answer: NA. Justification: none.
- Every pre-registered condition × seed run as its own ledger run? Answer: No. Justification: 33 of 93; seeds and batched conditions ran inside shared runs, C6 not run (§8).

## 12. References

Built from `literature/references.bib` (cited papers only).

- [@anderson2021achieving] N. Anderson, K. Walsh, J. R. Flynn, J. P. Walsh (2021). Achieving robustness across season, location and cultivar for a NIRS model for intact mango fruit dry matter content. II. Local PLS and nonlinear models. doi 10.1016/j.postharvbio.2020.111358.
- [@hu2025diffusion] C.-X. Hu et al. (2025). Diffusion Probabilistic Models for NIR Spectral Data Augmentation in Precision Agriculture. *Agronomy*. doi 10.3390/agronomy15112648.
- [@kamruzzaman2021effect] M. Kamruzzaman et al. (2021). Effect of variable selection algorithms on model performance for predicting moisture content in biological materials using spectral data.
- [@walsh2020visiblenir] K. Walsh, J. Blasco, M. Zude-Sasse, X.-D. Sun (2020). Visible-NIR 'point' spectroscopy in postharvest fruit and vegetable assessment: The science behind three decades of commercial use. doi 10.1016/j.postharvbio.2020.111246.

Not cited as evidence (unverified): Yang, Zhao, Argyropoulos (2025), doi 10.1016/j.atech.2024.100747; Malounas et al. (2024), SpectroFood dataset, *Data in Brief*, doi 10.1016/j.dib.2024.110040.

## 13. Appendix: runs

| run id | what it is |
|---|---|
| r20261129-071452-f6b3, r20261129-071522-a57f | layout probes (no model) |
| r20261129-072052-416f | data audit |
| r20261129-075400-7c71 | splits and configurations |
| r20261129-075416-64fd | cube features |
| r20261129-082553-3c32 | Stage 1 implementation check |
| r20261129-081911-f3e3, -081913-b1aa, -081916-0ba0, -081918-6f7e | leave-one-day-out B0, B1, B3, B4 |
| r20261129-081920-73a6, -081925-9762, -081927-f696, -081930-1ac0, -081932-9671, -081934-7336, -081937-ac84, -081939-b42a | leave-one-day-out C1, C2b, C3a, C3b, C4a, C4b, C5, C1-F1 |
| r20261129-081944-4688, -081949-f283, -081952-cbd5, -082105-6454 | leave-one-day-out C4c seeds 0–2, C7-plsr-F1s, C7-plsr-F3, C8 |
| r20261129-084140-3266 | leave-one-day-out linear SVRs (C2a, C2a-F1, C7-svr-F1s, C7-svr-F3) |
| r20261129-082004-d6dd, -082006-114f, -082008-9bc9, -082010-d189, -082014-cad6 | within-day B0, B1, B2, B3, B4 (seeds 0–2 inside) |
| r20261129-082019-ff4f, -082024-df70, -082026-4de0, -082029-8c9d, -082031-735e, -082033-7bbe, -082046-2fe7, -082108-2a8a, -082118-8b83 | within-day C1, C2b, C3a, C3b, C4a, C4b, C7-plsr-F3, C4c, C7-plsr-F1s |
| r20261129-084144-a113 | within-day driver: C5, C8, C1-F1, C2a, C2a-F1, C7-svr-F1s, C7-svr-F3 |
| r20261129-082745-74e2 | analysis: selection, bootstrap, Holm, bars, tables, figures |
| r20261129-084230-b8ab | clean-copy rerun |
| r20261129-152453-8ae5 | Critic: analysis rerun and clean-copy comparison |
| r20261129-152835-1825 | Critic: leakage checks |
| r20261129-152837-d970 | Critic: day-level evidence |
| r20261129-152840-7b6e | Critic: refits and baselines at their best |
| r20261129-152843-a31c | Critic: without-day-11 retrain |
| r20261129-152851-8875 | Critic: leave-one-day-out permutation tests |
| r20261129-152854-f0bd | Critic: within-day permutation tests |
| r20261129-152856-382d | Critic: per-day model, 10 fold seeds, regrouping |
| r20261129-153004-31fc | Critic: selection-rule check |
| r20261129-153006-dcf2 | Critic: CARS seed refits |
| r20261129-153754-9a95 | Critic: Holm over 10 per-day tests |
| r20261129-081404-89b6, -081643-6bb2, -081947-8dff | C6 CNN, failed |
