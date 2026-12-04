# Review: predicting mushroom dry matter from Vis-NIR hyperspectral imaging

Status: **partial** (29 Nov 2026, updated after a focused round 3).

**Quote status.** Each quote has one of three statuses:
- **Tool-verified:** checked by the papers tool against the paper's abstract. These are anderson2021achieving, walsh2020visiblenir, hu2025diffusion and kamruzzaman2021effect.
- **HTML-read only:** copied word for word from the open full-text web page into `library/text/`, but not tool-verified because no PDF route worked. These are yang2025deep and malounas2024spectrofood.
- **Europe PMC abstract only:** read from the Europe PMC record; the tool failed to verify it against its stored abstract. This is malounas2024evaluation.

**claim_check is not available to me in this session, so this file has not passed claim_check.** The Critic should run it. Library, protocol and counts are in `PLAN-literature.md`, `library/`, `references.bib`; per-study rows in `evidence_table.csv`.

## The three things that change the plan
1. **The SpectroFood mushroom rows come from one published study, and its numbers use a random split across storage days.** Yang et al. imaged 250 mushrooms kept 11 days at 22 °C, with "About 50 samples were collected on selected days: on day 1, 3, 5, 7, and 11" [@yang2025deep]. That matches the five blocks of 50. They split at random: "167 mushroom samples were randomly selected for the calibration dataset and the remaining 83 samples were used for the validation dataset" [@yang2025deep]. Their Table 1 lists the sample indices as 1–167 for calibration and 168–250 for validation, which contradicts "random". My reading: either way, the validation never tests a storage day it has not seen. Each day can appear in both calibration and validation (random), or the last days fall only in validation (an ordered split by index, i.e. extrapolation).
2. **The published accuracy for the SpectroFood-type data (halogen lamps) is modest, and the headline numbers are for different images.** On the halogen (TH) data, the best model reached "R p ² of 0.868, RMSEP of 10.69 %, and RPD p of 2.75", and PLSR + SNV reached RMSEP 12.85 % moisture, Rp² 0.808, RPD 2.29 (Table 2) [@yang2025deep]. The well-known numbers (SVMR + MSC: RMSEP 4.27 %, Rp² 0.977, RPD 6.89; 1D-CNN: RMSEP 4.70 %, RPD 6.29) were measured on LED-lit images [@yang2025deep]. The SpectroFood paper names halogen lamps for mushroom ("Mushroom: 245W from Specim") [@malounas2024spectrofood], so the LED numbers are not a valid target for our data. Moisture is in % wet basis and dry matter = 100 − moisture [@malounas2024spectrofood]. So, as my conversion, 10.69 % moisture RMSEP = 0.107 g/g dry matter.
3. **The dry-matter range is extreme, so R² and RPD flatter any model.** Mushroom dry matter runs from 5 % to 87 % with a mean of 29 % (Table 3) [@malounas2024spectrofood], because the caps dry out on the shelf. A model that only recognises the storage day already explains most of that variance. The honest test is leave-one-day-out, plus RMSE within each day.

## What a source shows vs what it claims
- Yang et al. *claim* "exceptional predictive accuracy"; what they *show* is accuracy on a random (or index-ordered) hold-out of the same 5 days. They also define RPD with "SD is the standard deviation of the predicted values in the validation set" [@yang2025deep]. That is not the usual SD of the reference values, so their RPDs cannot be compared directly with other papers.
- For mango, when the test set is a whole new season, local and nonlinear models beat PLS: "All of these models gave a better result than use of a global PLS model" [@anderson2021achieving]. The numbers were RMSEP 0.839 % for the ensemble and 0.881 % for LOVR, against 1.014 % for global PLS [@anderson2021achieving]. This is the clearest evidence in the library that the method ranking holds under an independent-batch test. It is mango and abstract-only.
- Walsh et al. ask papers to report "the reference method, the composition of calibration and test populations" and to match "optically sampled and reference method sampled volume" [@walsh2020visiblenir]. A mean cap-surface spectrum versus whole-mushroom oven dry matter is exactly that kind of mismatch (my reading).

## Candidate methods, ranked for this study (my ranking, from the evidence above)
1. **PLSR on mean spectra with SNV or MSC, components chosen inside a leave-one-day-out loop: the honest baseline.** It is the field's default, and its published halogen-data result is the comparison point (RMSEP 12.85 % moisture, random split) [@yang2025deep].
2. **Linear SVR with MSC.** It beat PLSR on every preprocessing in the source study, on both lightings (Table 2) [@yang2025deep]. Test it under the same grouped split.
3. **Local or nonlinear models (LOVR, local PLS, GPR, ANN ensembles).** These were the strongest under a new-season test in mango [@anderson2021achieving]. GPR also gives a predictive uncertainty.
4. **1D-CNN on raw spectra, with pixel spectra as augmentation.** It matched SVMR in the source study [@yang2025deep]. Spectral augmentation is reported to help on SpectroFood leek [@hu2025diffusion]. With 5 days of about 50 mushrooms each, it is the most at risk of learning the day.
5. **Variable selection (VIP, CARS, iPLS), spatial or texture features from the cubes, calibration transfer or batch correction.** This review read no primary study testing these on mushrooms. Treat them as untested hypotheses, not known gains.

## Results flagged as random or leaky splits
- yang2025deep: all results in Tables 2–3 and the abstract use the 167/83 split across storage days. **High leakage risk** for day effects.
- malounas2024spectrofood: dataset only, no model results.
- Not read, so their split is unknown: taghizadeh2009prediction, bai2024prediction, meena2024noninvasive, desandros2025sparse, malounas2024evaluation, hu2025diffusion (full text not retrieved).

## Honest baseline and target
- **Baseline to beat:** the predict-the-day-mean model and PLSR + SNV, both under leave-one-day-out, reported as RMSE in g/g overall and within days. The literature gives no grouped-split number for these data. The only published figure, 0.107–0.129 g/g on the halogen data (my conversion of [@yang2025deep]), comes from a split we expect to be optimistic.
- **Target "good enough to replace oven drying":** **not established by this review.** I found no primary source giving the repeatability of oven-dry dry matter for mushrooms or fresh produce. The one candidate read (potato method comparison) does not report within-sample repeatability, so it was excluded. Until a source is found, the study should measure it directly, for example by duplicate drying of split caps. A common rule of thumb compares SEP with about 2× the reference error, but I have no verified source for it here.

## Round 3 (focused retry) — what it added
- **Oven-drying repeatability: still no number.** I searched for AOAC/ISO precision statements and for replicate-SD reports in mushroom and produce papers.
  - ISO 1026:1982 (fruit and vegetable dry matter) exists, but its precision clause sits in a paywalled or PDF-only standard I could not read.
  - A mandarin NIR calibration paper (guthrie2005assessment) and a durian NIR paper report a standard error of the laboratory (SEL) for dry matter. They were PDF-only or returned 403, so I have no value to cite.
  - So the target "good enough to replace oven drying" still has no sourced number. The study should measure its own reference error by duplicate drying of split caps. It should then judge the spectral model's SEP against that error.
- **Malounas et al. 2024 (Biosystems Engineering): closed access.** Unpaywall shows no open copy, and Europe PMC has the abstract only. The abstract changes one thing: the SpectroFood authors' own multi-crop dry-matter model used "apples, broccoli and leek (n = 779)", so **mushroom was left out**. They report PLS RMSEP 0.0137 against ARD 0.0140 "on a 10x5-fold cross-validation protocol". That is a random-fold CV, and the tool did not verify the quote. So there is still no published grouped-split result for the mushroom rows.
- **Meena et al. 2024 (IEEE ICPRS): closed access.** Unpaywall shows no open copy, so its validation scheme is unknown.
- **Variable selection:** in a comparison of six methods for moisture prediction, "The model based on competitive adaptive reweighted sampling-partial least squares regression (CARS-PLSR) was the best model to predict moisture content in red meat and corn" [@kamruzzaman2021effect]. The red-meat data were VNIR HSI at 400–1000 nm. This is abstract-only and not on mushrooms. Its split is unknown, and CARS is known to overfit small sets (my note). So CARS should only be tried with selection nested inside the leave-one-day-out loop.
- **Calibration transfer / day-to-day batch correction:** the retry returned nothing usable (arXiv: 0 hits; Semantic Scholar timed out). There is still no primary evidence on this in the library.

## Gaps and open work
- Full texts not retrieved (paywalled, or the PDF could not be downloaded in this session). Top priority: malounas2024evaluation (the SpectroFood authors' own dry-matter pipeline), meena2024noninvasive (mushroom moisture on HSI), taghizadeh2009prediction, desandros2025sparse.
- The quotes from yang2025deep and malounas2024spectrofood were copied verbatim from the open HTML into `library/text/`. The papers tool still did not register them as full text, so it could not verify them. The rows from anderson2021achieving, walsh2020visiblenir and hu2025diffusion are verified, but against abstracts only.
- Not yet searched successfully (searches timed out): calibration transfer, CARS/iPLS, oven-method repeatability standards (AOAC/ISO).

## PRISMA 2020 flow (from `papers prisma`)
| Stage | Records |
|---|---|
| Identified | 71 (Semantic Scholar 21, Hugging Face 20, DOI lookup 8, citation searching 22) |
| Duplicates removed | 4 |
| Screened (title/abstract) | 67 |
| Excluded at screening | 52 (E1 off-topic, E4 review) |
| Sought for retrieval | 15 |
| Not retrieved | 14 |
| Assessed at full text | 1 (excluded: no repeatability data) |
| Included with verified full text | 0; evidence above rests on 2 HTML-read full texts and 3 abstracts |

Saturation: round 1 found 39 new records, round 2 (forward citations of SpectroFood) found 19 new, and round 3 (focused retry) found 9 new. The stop rule was not reached; the search ended on the step budget.
