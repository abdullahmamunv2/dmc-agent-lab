# Audit of the SpectroFood mushroom DMC data and reproduction of the team's results

Folder: `lab-review/audit/` · run ledger: `lab-review/audit/runs/` · team files read only, never changed.
Team numbers are quoted from the notebook's saved outputs (`nb_extract/final_trial_extract.py.txt`, line given as L<n>) and recorded in run `r20261128-053406-3577`. Every number of ours names its run.

## Bottom line

1. **The repo's data files are not the files the notebook ran on.** The notebook's Gate 1 prints dataset SHA256 `a8627654…` and split SHA256 `9f019c57…` (L3786–3787); the repo files hash to `9b4606da…` and `ea983ec1…` (run `r20261128-052757-4f33`: `dataset_sha_matches_notebook` = 0, `split_sha_matches_notebook` = 0). The split statistics also differ (below). Exact reproduction is therefore impossible; what follows reruns the team's code on the files that are in the repo.
2. **On the repo's files the team's code runs only after a one-line fix** (ID lookup; the unpatched script crashes with KeyError, run r20261127-211950, "train_and_evaluate.py as-is").
3. **The headline "1D-CNN wins" does not hold up.** SVR — removed from RESULTS.md (its line 3) — is not significantly worse than the CNN in the team's own notebook (L3484: t = 0.949, p = 0.34347), beats the CNN for 3 of 4 CNN seeds in our reruns, and is the model nested CV picks in every outer fold. The CNN result depends heavily on the seed, and seed 42 (the team's) is the best of the four we ran.
4. **The data are five drying-stage blocks, and plain KFold leaks spectral twins.** 0.9819 of DMC variance lies between the five 50-row blocks; a model that only knows the block beats every spectral model. Group-aware folds lower every model's score.

## 1. Data audit

Runs: `r20261127-211710-cd79` (structure, twins, split, references), `r20261127-211838-532e` (blocks/stages, split mapping), `r20261128-053109-0e1e` (are rows the same mushrooms across blocks?).

**Shape and provenance.** 250 rows × 204 bands, 400.0–998.04 nm (mean step 2.9460 nm), no missing cells, reflectance 0.0831–0.8723, no constant bands. `Mush No` is M1…M250: 250 unique IDs in order, never repeated. Per the Literature Reviewer, it is the public SpectroFood set (Malounas et al., Data in Brief 2024; Zenodo 10302438), shipped as 5 .mat files of 50 samples.

**Target.** Dry matter (fraction) 0.0565–0.8686, mean 0.2887, median 0.1251, SD 0.2959; quartiles 0.0889 / 0.3350. The target is bimodal: a low cluster of 196 rows starting at 0.0565 and an upper cluster of 51 rows from 0.6306 to 0.8686, with the largest gaps in the target ending at 0.6306 and at 0.8358 (cluster bounds in `out/audit_details.json`). The 53 rows the robust z-score flags (above three and a half) are this upper cluster, not errors.

**Drying-stage / block structure.** The ID blocks of 50 (M1–50, …, M201–250) are the drying stages in order:

| Block (IDs) | DMC mean | DMC SD | DMC range |
|---|---|---|---|
| 1 (M1–50) | 0.0713 | 0.0084 | 0.0565–0.0946 |
| 2 (M51–100) | 0.0939 | 0.0116 | 0.0706–0.1194 |
| 3 (M101–150) | 0.1315 | 0.0295 | 0.0895–0.2173 |
| 4 (M151–200) | 0.2943 | 0.0832 | 0.1587–0.6306 |
| 5 (M201–250) | 0.8529 | 0.0080 | 0.8358–0.8686 |

Spearman(ID, DMC) = 0.9460; 0.9819 of the DMC variance is between blocks. A "predict the block's mean" reference scores KFold OOF R² 0.9791 (RMSE 0.0429) on the 213 development rows and R² 0.9936 (RMSE 0.0232) on the 37-row holdout — higher than any spectral model below. The block is not known at prediction time, but it shows that most of the R² the team reports comes from telling drying stages apart; error within a stage is what matters and is never reported. Each block is also one .mat file, so stage is confounded with acquisition batch.

**Are the 250 rows 50 mushrooms × 5 stages? Not settled.** IDs never repeat, so the data carry no mushroom identity. After removing each block's mean spectrum and SNV, row *i* in one block is nearest to row *i* in the next at mean rate 0.0300 (chance 0.0200), and an optimal one-to-one matching recovers the same position at rates 0.0200, 0.0800, 0.0200 and 0 for the four block pairs. The same-position spectral correlation is above chance for blocks 1→2 (mean r 0.1557, permutation p 0.0205) and 2→3 (mean r 0.2471, p 0.0005), not for 3→4 (p 0.2239) or 4→5 (p 0.2089). DMC rank by position does not carry across blocks (Spearman 0.0716, −0.0820, 0.0823, 0.0546). So row order may weakly follow the same samples across the early stages, but individual mushrooms cannot be linked from the data. Only the data authors can say whether the five files are the same 50 mushrooms.

**Duplicates and twins.** No duplicate full rows, but 7 rows have spectra identical to another row's with a different DMC. Spectral near-duplicates are common: 275 pairs with r > 0.9995 (the team's own twin threshold) forming 29 groups that cover 175 rows; 10 pairs at the stricter four-nines threshold (8 groups, 17 rows). The team's notebook reports "104 twin groups audited … LEAKAGE-FREE" (L2609) at the same threshold; we find 29.

**Outliers.** PCA (5 PCs, 0.9696 of variance): Hotelling T² above the 99th percentile for M47, M132, M169, M170; Q residual above mean + 3 SD for M3, M240. None look like gross errors; keep them and report sensitivity.

**The split the structure requires.**
- Group-aware folds on spectral twin groups (r > 0.9995), stratified by stage block (StratifiedGroupKFold), as the minimum. With plain KFold, 19 of 25 development twin groups are split across folds and 0.5822 of development rows have a twin in their training fold.
- Rebuild the holdout so no twin group crosses it: today 12 twin groups link test to development and 26 of 37 test rows have an r > 0.9995 twin in development.
- Report per-stage RMSE and the block-mean reference next to every model.
- Leave-one-stage-out only if the claim is predicting an unseen drying stage.
- If the authors confirm the 50 × 5 design, group by mushroom.

How much the leakage matters: a 1-nearest-neighbour reference on raw spectra scores OOF R² 0.4601 with KFold and 0.2236 with twin-group folds (run `…cd79`); the team's models drop as well (section 3).

## 2. Why the CV uses N = 213, and what `plsr_split_ks70_15_15.csv` is

- The split file labels each row `cal` / `val` / `test`: 175 / 38 / 37. Table 4B and the nested CV run KFold over **cal + val = 213 rows** and leave the 37 test rows out (notebook L1281: "213 development cohort samples"). Preprocessing is fitted on cal and applied to all 213 (per-spectrum transforms, so this leaks nothing).
- The file's `Mush No` is an integer (1…250) while the dataset uses "M1"…"M250". The team's lookup `.loc[df["Mush No"]]` (train_and_evaluate.py line 180; notebook L65) therefore raises KeyError on the repo files. Run `…532e` checked that the split file rows are in ID order (`split_file_rows_in_id_order` = 1) and mapped integer k → "Mk" (patch P1).
- **The repo split is not the one the notebook used.** The notebook prints DMC mean ± SD (np.std) of cal 0.2666 ± 0.2897, val 0.2711 ± 0.2666, test 0.4116 ± 0.3190 (L96–98). The repo files give cal 0.2698 ± 0.2803, val 0.3831 ± 0.3463, test 0.2815 ± 0.2895 (run `…532e`). Three other plausible ID mappings come no closer (total absolute error 0.2745–0.3698 against 0.3639 for k → Mk). Together with the hash mismatch, the files were changed after the notebook ran.
- **"KS" is not reproducible.** Our own Kennard–Stone selection of 175 calibration rows shares only 120 rows with the file's cal set on raw spectra (118 on snv_sg1, 121 on y); the val set shares 4–6 of 38. The val set is skewed toward stage 5 (stage counts cal 38/32/38/37/30, val 6/9/4/6/13, test 6/9/8/7/7), which is why val mean DMC is 0.3831 against cal 0.2698.

## 3. Team's headline numbers vs our reruns

Common patches (all recorded in the scripts' headers and `repro/train_and_evaluate.patch`):
- **P0:** WORKSPACE_ROOT points at the repo so the patched copy runs from `lab-review/`.
- **P1:** ID lookup "Mk" ↔ k.
- **P2:** metrics written to `$RUN_DIR/metrics.json` and printed as RUN_METRIC lines; torch threads taken from `$RUN_THREADS`.
- **P3:** CPU instead of the team's CUDA RTX 4090 (no code change).

The LLM (Qwen/Ollama) steps were not run; their recorded choices, `snv_sg1` and `CNN1D` (L396, L833), are fixed in. Cell 1B was skipped because `data_mat/M160.mat` is not in the repo. Scripts: `scripts/repro_table4b.py`, `scripts/repro_part1.py`.

### 3a. Table 4B — KFold(5, shuffle, rs = 42) on N = 213

Team: L3382–3385. Ours: faithful run `r20261128-053036-d8df` (CNN seed 42).

| Model | Team mean R² ± SD | Ours mean R² ± SD | Team OOF R² | Ours OOF R² | Team OOF RMSE | Ours OOF RMSE |
|---|---|---|---|---|---|---|
| PLSR | 0.6843 ± 0.1170 | 0.7449 ± 0.0668 | 0.7251 | 0.7676 | 0.1498 | 0.1429 |
| SVR | 0.7833 ± 0.0587 | 0.8248 ± 0.0523 | 0.8025 | 0.8405 | 0.1270 | 0.1183 |
| Random forest | 0.6271 ± 0.0689 | 0.6409 ± 0.1195 | 0.6437 | 0.6688 | 0.1705 | 0.1706 |
| 1D-CNN (seed 42) | 0.8050 ± 0.0538 | 0.8368 ± 0.0570 | 0.8230 | 0.8525 | 0.1202 | 0.1138 |

The ranking matches the team's (CNN ≥ SVR > PLSR > RF), and all our scores are a little higher. That is expected because the input files differ.

**CNN seed spread** (same folds, only the CNN seed changed):

| CNN seed | OOF R² | OOF RMSE | Run |
|---|---|---|---|
| 1 | 0.7793 | 0.1392 | `r20261128-052804-3c67` |
| 2 | 0.5409 | 0.2008 | `r20261128-052807-d14c` |
| 3 | 0.7939 | 0.1345 | `r20261128-052811-f8be` |
| 42 (team) | 0.8525 | 0.1138 | `…d8df` |

The CNN beats SVR's OOF R² of 0.8405 only with seed 42.

**Paired tests on per-sample squared errors** (the team's method):
- CNN vs PLSR: team p = 1.6422e-04 (L3483); ours p = 2.940e-04.
- CNN vs SVR: team p = 0.34347 (L3484); ours p = 0.4960. Not significant in either.
- Fold-level paired t-test, CNN vs SVR: ours p = 0.4637.

**Twin-group folds** (GroupKFold on r > 0.9995 groups, run `r20261128-052801-9925`, a diagnostic and not faithful) give OOF R² PLSR 0.7171, SVR 0.7719, RF 0.5854, CNN 0.5287. The CNN collapses in one fold (fold RMSE 0.2870), and SVR stays best.

### 3b. Holdout-37 and the preprocessing table

Team: L985–988. Ours: run `r20261128-052757-4f33`, notebook Part I logic.

| Model | Team test R² | Ours test R² | Team test RMSE | Ours test RMSE | Team val R² | Ours val R² |
|---|---|---|---|---|---|---|
| PLSR | 0.7861 | 0.7754 | 0.1475 | 0.1372 | 0.7905 | 0.8007 |
| SVR | 0.8096 | 0.8241 | 0.1392 | 0.1214 | 0.8663 | 0.8508 |
| Random forest | 0.7238 | 0.6647 | 0.1677 | 0.1676 | 0.7108 | 0.5835 |
| 1D-CNN (live) | 0.8491 | 0.8858 | 0.1239 | 0.0978 | 0.9041 | 0.8762 |

The deployed package (team 0.8554, L1431) needs the saved model, which is not in the repo, so it was not rerun. `train_and_evaluate.py` (patched, run `r20261127-211954-dead`) is a separate pipeline and gives test R² PLSR 0.7664, SVR 0.7851, RF 0.6819, CNN 0.8064.

**Preprocessing table** (PLSR, max 10 LVs; team L298–316):

| Method | Team RMSECV | Ours RMSECV | Team RMSEV | Ours RMSEV |
|---|---|---|---|---|
| raw | 0.1433 | 0.1392 | 0.1178 | 0.1656 |
| snv | 0.1574 | 0.1489 | 0.1152 | 0.1699 |
| msc | 0.1532 | 0.1477 | 0.1210 | 0.1687 |
| sg_smooth | 0.1463 | 0.1415 | 0.1280 | 0.1686 |
| sg_deriv1 | 0.1541 | 0.1474 | 0.1244 | 0.1673 |
| snv_sg1 | 0.1481 | 0.1424 | 0.1220 | 0.1546 |
| msc_sg1 | 0.1505 | 0.1436 | 0.1263 | 0.1570 |

`raw` has the lowest RMSECV in both. Every method picks 10 LVs, the top of the search range.

**Nested CV** (5 outer × 3 inner):
- Team (L1334): pooled RMSE 0.1229, R² 0.8150; SVR selected in 4 of 5 outer folds.
- Ours: pooled RMSE 0.1144, R² 0.8511; SVR selected in all 5 folds.

**Y-randomization:**
- Team (L3554–3556): mean permuted R² −0.2270, max 0.0721, p 0.0099.
- Ours: mean −0.0163, max 0.2008, p 0.0099.
- The same pipeline unpermuted scores test R² 0.5409 (raw-spectrum PLSR with 5 LVs, not the CNN).

## 4. Methodological problems in the team's code and reporting

1. **Inputs changed after the reported run.** Hash and split statistics differ (section 2), so no reported number can be traced to the files in the repo.
2. **The code fails on its own files.** The `.loc[df["Mush No"]]` lookup (train_and_evaluate.py:180, notebook L65) raises KeyError.
3. **The split is labelled Kennard–Stone but cannot be reproduced as KS**, and its validation set over-represents stage 5.
4. **Replicate leakage in Table 4B.** Plain KFold splits spectral twin groups (0.5822 of development rows have a twin in training). The README (line 109) and notebook (L3239) claim KFold "balances all 5 drying stages … without replicate leakage". KFold does neither: it does not stratify and it does not use groups. L2609 ("LEAKAGE-FREE") describes group-aware CV that Table 4B does not use.
5. **The holdout is not independent.** 26 of 37 test rows have an r > 0.9995 twin in development. The test set has also been scored many times: pre-review, post-review, the deployed package and the manual baselines (L1426–1431), so it is no longer "single-access".
6. **The CNN was selected on the set it is scored on.**
   - The live CNN is early-stopped on the 38-row validation set, and that best validation RMSE is stored as its "RMSECV" (L651).
   - It is then compared with the real cross-validated RMSECV of PLSR and SVR to pick the CNN (L825, L835).
   - `train_and_evaluate.py` line 246 also early-stops on validation.
   - Its validation scores are therefore optimistic, and the selection compares unlike quantities.
7. **Nested CV early-stops the outer CNN on the outer test fold** (L1169). This did not matter here because the CNN was rarely selected.
8. **One CNN seed.** OOF R² ranges from 0.5409 to 0.8525 across four seeds; the reported seed is the best of them.
9. **SVR was dropped from RESULTS.md** ("All SVR metrics have been excluded", line 3), even though the team's own table puts SVR level with the CNN (L3383, L3484), and nested CV — the less biased procedure — selects SVR.
10. **The significance tests treat 213 dependent per-sample errors as independent** (twins, shared folds). Fold-level or corrected resampled tests are needed; the fold-level CNN-vs-SVR test gives p = 0.4637.
11. **Y-randomization tests the wrong thing and overclaims.**
    - It permutes for raw PLSR with 5 LVs, not the CNN.
    - It compares against a hard-coded 0.835 (L3540) rather than the model's own score.
    - p = 0.0099 is simply the floor for 100 permutations (1/101).
    - "100% absence of chance correlation" is not something a permutation test can show.
12. **Hard-coded result strings.** The verification table writes holdout R² "0.8351" as a literal (L3846) instead of computing it.
13. **PLSR is under-searched.** The best LV count is always 10, the cap of the search, so PLSR may be under-fitted relative to its optimum. RESULTS.md calls the CV "10-fold"; the code (modeling.py line 82) uses RepeatedKFold(10 × 3).
14. **Stage structure is not acknowledged.** Most of the R² comes from separating drying stages (block-mean reference R² 0.9936 on the holdout). The bimodal target inflates R² and RPD. Per-stage errors are not reported, and stage is confounded with acquisition file.
15. **Seven rows have identical spectra but different DMC.** These need checking against the source .mat files.
16. **Environment.** The team ran on CUDA and we ran on CPU, so the CNN's numbers will differ slightly even with identical inputs. This is minor next to items 1 and 8.

## What stays unknown

- Whether the 250 rows are 50 mushrooms × 5 stages: there is weak positional signal in the early stages, but no identity can be recovered.
- Which dataset and split files the notebook actually used.
- The deployed CNN package's numbers, because the saved model is not in the repo.
