# PLAN — literature review: dry matter / moisture from Vis-NIR and HSI

## Where we are
29 Nov 2026, round 3 done (71 identified, 67 screened, 15 sought, 14 not retrieved; no oven-repeatability number found; Malounas 2024 eval and Meena 2024 closed access). Earlier: rounds 1–2 done (62 records, 58 screened, 13 sought, 12 not retrieved). REVIEW.md and evidence_table.csv written; partial. Next: retrieve malounas2024evaluation, meena2024noninvasive, taghizadeh2009prediction, desandros2025sparse; search oven-drying repeatability (AOAC/ISO) and calibration transfer; get the fulltext tool to register the HTML copies so quotes verify.

## Literature protocol (PRISMA 2020 / PRISMA-P)

**Review question.** How accurately can dry matter content (g/g) of button mushrooms (Agaricus bisporus) be predicted from Vis-NIR spectroscopy / hyperspectral imaging, under honest validation, and which methods are strongest?

**Sub-questions**
1. SQ1 Mushroom: Vis-NIR / HSI prediction of moisture or dry matter in mushrooms.
2. SQ2 SpectroFood: the SpectroFood dataset (Zenodo 8362947) and the mushroom HSI cubes (Zenodo 10302438), and their papers.
3. SQ3 Produce: dry matter from Vis-NIR / HSI in fruit and vegetables (apple, potato, mango, kiwifruit, avocado...) — accuracies and validation schemes.
4. SQ4 Methods: preprocessing (SNV/MSC/derivatives), variable selection (CARS, iPLS, VIP), PLSR vs SVR/GPR/boosting/1D-CNN, spatial/texture features from HSI.
5. SQ5 Robustness: calibration transfer, batch/season/day effects, independent-set validation.
6. SQ6 Reference error: repeatability of oven-drying dry matter / moisture measurement.

**Inclusion.** Empirical studies or benchmark/dataset papers reporting prediction of dry matter, moisture or water content of food/produce from Vis-NIR (≈400–2500 nm) spectroscopy or HSI with an error metric (RMSE/SEP/R²/RPD); method papers comparing chemometric/ML models on such data; studies of oven-drying reference repeatability. 2000–2026, English.

**Exclusion.** E1 off-topic (not food/produce, or not moisture/dry matter); E2 no quantitative prediction results; E3 not Vis-NIR/HSI (e.g., only MIR, LF-NMR, microwave); E4 review/opinion without new results (kept only as pointers); E5 duplicate/superseded; E6 full text not obtainable (recorded as not retrieved).

**Sources.** arXiv, Semantic Scholar, Hugging Face papers (via `papers`); web search to find dataset pages and open copies. No OpenAlex key given.

**Search strings (round 1)**
- SQ1: "mushroom moisture hyperspectral imaging"; "Agaricus bisporus near infrared dry matter"; "mushroom NIR spectroscopy moisture content"
- SQ2: "SpectroFood dataset"; "hyperspectral dataset apple broccoli leek mushroom dry matter"
- SQ3: "dry matter prediction near infrared fruit"; "hyperspectral imaging dry matter potato"; "mango dry matter NIR"
- SQ4: "deep learning 1D CNN NIR spectra regression"; "CARS variable selection hyperspectral moisture"
- SQ5: "calibration transfer NIR fruit dry matter season"; "independent validation NIR dry matter robustness"
- SQ6: "oven drying moisture determination repeatability"

**Stop rule.** Stop when a citation round adds new included papers < 10% of the included set, or the step budget (40) ends.

## Extraction form
material; instrument and range (nm); n samples; target; preprocessing; model; validation scheme (random / grouped / independent set / other batch, season or day); RMSE/SEP; R²; RPD; leakage note. Each value with an exact verified quote and location.

## Appraisal items
leakage risk (split type vs batch structure), baselines, variance reported, code and data, reference method error stated.
