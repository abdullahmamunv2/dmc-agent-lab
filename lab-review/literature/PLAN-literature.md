# PLAN — Literature: SpectroFood mushroom dry matter

## Where we are
Closed 2026-11-28. REVIEW.md is final: 2 included at full text, 10 not retrieved (2 of them read on the open web), no open decisions. Key late finding: Yang 2025 describes the 250 mushrooms as distinct, about 50 taken on each of days 1, 3, 5, 7, 11. No further search rounds (brief).

## Literature protocol (PRISMA 2020 / PRISMA-P)

**Review question.** Where does the SpectroFood mushroom data come from, and what do honestly validated published models achieve when predicting mushroom (and close food) dry matter / moisture from Vis-NIR spectra?

**Sub-questions**
1. Origin: data paper and repository of SpectroFood; mushroom acquisition (camera, bands), drying stages, number of individual mushrooms, repeated measurements, reference method.
2. Benchmarks on SpectroFood (any crop, especially mushroom).
3. Mushroom moisture / dry matter / drying from Vis-NIR or hyperspectral imaging: model, validation scheme, R2/RMSE/RPD.
4. Close food tasks: dry matter / moisture of fruit and vegetables from Vis-NIR (benchmarks such as mango DM).
5. CNN vs PLSR/SVR on small spectral datasets (hundreds of samples).
6. Validation pitfalls: repeated measurements / replicates leaking across CV folds in chemometrics.

**Inclusion.** Empirical results or dataset descriptions on the above; 2005–2026; English; peer-reviewed or arXiv/preprint with methods stated.
**Exclusion.** E1 off-topic (not spectroscopy/food or not moisture/DM, not ML-on-spectra); E2 no quantitative results; E3 not English; E4 superseded version; E5 full text not readable (recorded as not retrieved).

**Sources.** arXiv, Semantic Scholar, Hugging Face papers via the `papers` tool; web search to locate open copies (PMC, publisher OA). No OpenAlex key given.

**Stop rule.** Stop when a citation round adds under 10% new includes, or at the 40-step budget.
