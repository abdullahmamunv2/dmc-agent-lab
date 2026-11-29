# Literature review — SpectroFood mushroom dry matter (DM) from Vis-NIR

Literature Reviewer, 27 Nov 2026. Protocol: `PLAN-literature.md`. Library and screening log: `library/` (papers.jsonl, searches.jsonl, evidence.jsonl).

**Verification key.** [L] = quote verified by the library tool against the paper's full text or abstract (evidence row id given). [W] = exact words confirmed on the open web page with a find check (PMC or Zenodo), but not verifiable inside the library because the PDF could not be downloaded. Nothing else is cited.

## The three things that change the plan

1. **The dataset is confirmed, and its structure is now very likely known (update 28 Nov).** Yang, Zhao & Argyropoulos 2025 (same UCD group, same Specim IQ camera, same 245 W halogen lamps, n = 250) describe "A total of 250 mushrooms", with "About 50 samples were collected on selected days: on day 1, 3, 5, 7, and 11" of shelf storage, each imaged once and then oven-dried at 103 °C for 24 h [W ScienceDirect, find check]. So the 5 × 50 files are most likely 5 storage days (not drying stages) of **distinct** mushrooms, and the measurement is destructive, so no mushroom appears twice. Identity leakage in shuffled K-fold is therefore unlikely; the remaining risk is batch/day structure. Neither paper states that the SpectroFood mushroom files *are* the Yang 2025 set; that link is my inference from the matching details. Earlier text, kept for the record: **The dataset is confirmed, but its structure is not documented.** `SpectroFood_dataset.csv` is the public SpectroFood meta-dataset (Malounas et al., *Data in Brief* 52, 2024, doi 10.1016/j.dib.2024.110040; Zenodo 10.5281/zenodo.8362947; mushroom cubes at 10.5281/zenodo.10302438). Neither source says there were "5 drying stages", how many individual mushrooms there were, or whether the same mushroom was imaged more than once. The only structure they give is 5 files of 50 samples each. If the 250 rows are 50 mushrooms each measured at 5 stages, a shuffled 5-fold CV leaks mushroom identity between folds, and the team's R² ≈ 0.80 is optimistic. **This has to be settled (ask the data authors or open the .mat sample labels) before any result is trusted.**
2. **There is a close published benchmark after all: Yang et al. 2025.** No paper reports a model on the SpectroFood mushroom files as such, and Malounas et al. 2024 (abstract only) left mushroom out. But on what are very likely the same 250 mushrooms, Yang 2025 report, on a random held-out validation set, a best tungsten-halogen model of "R p ² of 0.868, RMSEP of 10.69 %", and under LED light a 1D-CNN of "R p ² of 0.972, RMSEP of 4.70 %" [W]. SpectroFood lists 245 W halogen lighting, so the halogen figure (0.868 / 10.69 % moisture, the same scale as DM points) is the number to compare with. The team's CNN (R² ≈ 0.80, RMSE ≈ 12 DM points) is below it, and its PLSR is further below. The team's result has to stand on its own validation.
3. **"CNN beats PLSR" is not the expected result at ~250 samples.** In the widest recent benchmark I could read in full, 1D-CNN ranked last on average among regression methods, was "globally below PLS" except on larger datasets, and gave both big gains and big losses against PLS. Where CNNs did win (mango DM, Cui & Fearn's NIR sets), they had hundreds to thousands of training spectra and an independent test set. A CNN win on 250 samples under random K-fold needs grouped CV, repeated seeds and a PLS tuned just as carefully before it can be claimed.

## 1. Where the data come from

| Item | What the source says | Source |
|---|---|---|
| Data paper | "This dataset contains extracted mean reflectance spectra for each sample (n=1028) and their respective dry matter content (%)." | [@malounas2024spectrofood] Abstract [L e14] |
| Camera | "SpecimIQ for mushroom", 25 cm from the sample (Table 1), with 245 W Specim halogen lighting (§4.1.1) | [@malounas2024spectrofood] Specs table [W PMC] |
| Mushroom measurements and bands | Table 2: 250 measurements, 400–998 nm, 204 bands, FWHM 7 nm. This matches the team's CSV, whose header runs from 400 to 998.04 nm. | [@malounas2024spectrofood] Table 2 [W PMC] |
| File structure | "Mushroom_1-Mushroom_5.mat" (PMC); "The data set contains cubes of 250 samples with 50 samples in one mat file" (Zenodo) | [W PMC], [W Zenodo 10302438] |
| Reference method | Samples were weighed fresh, then oven-dried in a convective air dryer to constant mass. "One moisture content value (% wet basis (w.b.)) was recorded for each sample, and then the dry matter was calculated by subtracting moisture percentage (%) from 100%." | §4.2 [W PMC] |
| Sample selection | "All samples were selected to have a reasonable variation in dry matter" | Specs table [W PMC] |
| Mushroom DM range | Table 3: mushroom DMC min 5 %, max 87 %, average 29 %. The other crops span only 8–20 %, which means mushroom must include partly dried samples. | Table 3 [W PMC] |
| Warning from the authors | "due to the relatively small number of samples for each crop, parties interested in applying machine learning models should pay attention to avoid data overfitting" | Limitations [W PMC] |
| Spectra preparation | Mean spectra; dead pixels and spikes removed by fixed thresholds; background removed by manual segmentation or Otsu | §4.3 [W PMC] |

**What the data paper does not say.** It gives no drying stages, no count of individual mushrooms, no repeated-measurement design, and no drying temperature or duration. The team's README states "5 progressive drying stages". That claim does not come from the data paper. Yang 2025 (§2.1–2.3, [W]) fills the gap: 250 distinct *A. bisporus* (cap 5 ± 0.5 cm, Dublin farm), stored on a lab shelf at 22 °C for 11 days, about 50 taken on each of days 1, 3, 5, 7 and 11, imaged, then oven-dried at 103 ± 2 °C for 24 h. So the five groups are storage days with natural moisture loss, not drying stages, and each row is a separate mushroom.

**Units.** The paper reports DM in %. The team's CSV stores it as a fraction (for example M1 = 0.085), so an RMSE of 0.12 g/g equals 12 percentage points of DM. The paper gives the mushroom DM range as 5–87 %.

## 2. Published results on this dataset and on close tasks

| Study | Data | Model | Validation | Metrics | Status |
|---|---|---|---|---|---|
| Malounas et al. 2024, *Biosystems Eng.* 247:153-161 [@malounas2024evaluation] | SpectroFood apple, broccoli and leek, n = 779 (**no mushroom**) | PLS vs ARD | 10×5-fold CV | "The PLS regression model obtained Root Mean Square on Prediction (RMSEP) = 0.0137, outperforming ARD regression (RMSEP = 0.0140) on a 10x5-fold cross-validation protocol." | Abstract from Europe PMC [W]; full text not retrieved |
| Walsh et al. 2024 [@walsh2024evaluation] | Mango DM, NIR | CNN vs ANN vs PLS on identical splits | Independent test set + new-season test | Benchmark RMSEP 0.77 %FW; new season: "RMSEPs of 1.18, 2.62, and 1.87 … %FW" (CNN, ANN, PLS) | [L e12] abstract |
| Yang, Zhao & Argyropoulos 2025 [@yang2025deep] | 250 *A. bisporus*, Specim IQ, LED and tungsten-halogen (TH) light; very likely the SpectroFood mushroom set | 1D-CNN vs SVMR vs PLSR, five pre-treatments | Random calibration/validation split ("random data splitting") | LED: 1D-CNN raw Rp² 0.972, RMSEP 4.70 %, RPDp 6.29; SVMR+MSC Rp² 0.977, RMSEP 4.27 %. TH: best Rp² 0.868, RMSEP 10.69 %, RPDp 2.75 (moisture, % w.b.) | Read in full on the open-access CC BY HTML page; quotes find-checked [W]; PDF blocked, so the library cannot verify them (rows e15–e19 stored unverified) |
| Meena et al. 2024 [@meena2024noninvasive]; Desandros et al. 2025 [@desandros2025sparse] (EnCCA vs LARS on SpectroFood) | Mushroom moisture HSI; SpectroFood | stacking; sparse regression | not reached | not reached | IEEE papers, not retrieved; **no numbers cited** |

These were found in search but not added or read: Taghizadeh et al. 2009 (*Agaricus* moisture HSI, doi 10.1007/s11694-009-9088-y), Lin, Xu & Sun 2019 (NIR-HSI of microwave-vacuum-dried mushroom), and a 2024 *Food Control* paper on freeze-dried *A. bisporus* slices. These are the closest primary mushroom studies and the next thing to retrieve.

## 3. CNN vs PLSR/SVR on small spectral datasets

- Reiter et al. 2026, a multi-dataset NIR benchmark under one protocol: "TabPFN-opt achieves the best average rank (1.800), followed by Ridge (3.075), Catboost (3.650), TabPFN-Raw (3.875), PLS (4.050), and CNN-1D (4.550)." [L e7]. They also write that "CNN-1D shows noticeable improvements as well as major degradations compared to PLS." [L e9], and that "CNN-1D exhibits a more favorable trend on larger datasets, although it remains globally below PLS for the rest of the datasets in this benchmark." [L e8]
- Cui & Fearn 2018: CNN beat PLSR, but with far more data: "6998, 1000 and 415 training and 618, 597 and 108 validation samples … compared to the PLSR models, the CNN models are more accurate and less noisy." [L e10, abstract]
- Walsh et al. 2024 recommend reporting seed sensitivity: "The quantification of the sensitivity of neural network model training to use of differing seeds for pseudo-random sequence generation is also recommended." [L e13]

**What the sources show and what they only claim.** Cui & Fearn and Walsh show CNN gains measured on held-out test sets, with at least 415 training samples. Reiter shows that at small n, CNN-1D results are erratic against PLS. No source in the library shows a CNN beating PLS on a dataset of about 250 samples with repeated measurements.

## 4. The team's claim, in context

The team reports CNN R² ≈ 0.80–0.82 and RMSE ≈ 0.12 g/g, against PLSR R² ≈ 0.68–0.73, from shuffled 5-fold CV on N = 213 (README). Against the literature:
- Shuffled K-fold is only valid if each row is an independent mushroom. The sources do not establish that (see §1).
- No published mushroom-only SpectroFood result exists to compare against.
- An RMSE of 12 DM percentage points sits on a target that runs from 5 to 87 %. With values spread that widely, much of the R² can come from separating fresh mushrooms from dried ones (a pattern visible across the whole range) rather than from precise prediction within each drying stage. That is an inference, not a published finding.
- A CNN beating PLS at this sample size runs against the broadest benchmark [L e7, e8].

## PRISMA 2020 flow (from `papers prisma`)

| Stage | Records |
|---|---|
| Identified | 36 (Semantic Scholar 10, arXiv 1, direct lookup 3, forward citations of the data paper 22) |
| Duplicates removed | 0 |
| Screened (title/abstract) | 36 |
| Excluded at title/abstract | 24 (18 off-topic, E1; 6 reviews with no primary results, E2) |
| Sought for full text | 12 |
| Not retrieved into the library | 10 (PDFs blocked or paywalled). Two of these were read in full on the open web instead: malounas2024spectrofood (PMC, Zenodo) and yang2025deep (ScienceDirect open access); their quotes are marked [W]. |
| Full text assessed | 2 |
| Included at full text | 2 (reiter2026tabular, cui2018modern) |
| Awaiting a decision | 0 |

Saturation: round 1 found 14 new records (1 included at full text); round 2 (forward citations) found 22 new. **The search is not saturated.** Several Semantic Scholar searches timed out, and the backward citation round was not run.

## What stays unknown (review closed 28 Nov 2026)
- Whether the SpectroFood mushroom files are exactly the Yang 2025 tungsten-halogen set. The details match (UCD, Specim IQ, 245 W halogen, 250 samples, 5 × 50), but no source says so, and SpectroFood gives a 25 cm sample distance while Yang gives 35 cm camera / 50 cm lamp. Confirming it needs the Mushroom_1-5.mat labels or the authors.
- Whether each Mushroom_k file is one storage day. If it is, grouped CV by file (leave-one-day-out) is the honest check of generalisation across days.
- Yang's exact calibration/validation sizes (their Table 1) and whether their split was stratified by day; not extracted.
- Walsh 2024, Malounas 2024 (Biosystems Eng.), Mishra 2021/2022, Guo 2024, Meena 2024, Desandros 2025, Illanes 2024: full text not retrieved (paywalled or blocked). Only the abstract-level statements above are used.
- The search is not saturated (no backward-citation round). The brief closed it here.
