# REVIEW-CRITIC: independent review of the mushroom dry-matter study

Scientific Critic, 29 Nov 2026. I did not do this work. I tried to break every result. Each verdict below is backed by my own recorded runs (ledger groups `critic-*` in `runs/`). Code is in `critic/rerun_analysis.py` and `critic/critic.py`, and raw outputs are in `critic/out/`. Nothing in `outputs/` was changed. RMSE is in g/g. "Day 1…day 11" are blocks 1–5.

## Bottom line

- **The headline negative holds.** No method beats "recognise the day, output that day's mean" on an unseen day by the plan's rule. Nothing beats the known day mean within every day either. Vis-NIR cannot replace oven drying on these data.
- **But the negative is partly an artefact of how it was measured, in both directions:**
  1. **Unseen day.** The pre-registered 1-SE rule picked baselines worse than B1. That is why the headline (0.3743) is *worse* than B1 (0.3435). Plain inner-score selection gives 0.2981, but it still wins only 3 of 5 days. My permutation tests show that the cube-feature model's pooled edge over B1 is mostly a storage-level trend that it interpolates. It is not mushroom-level skill.
  2. **Within day.** The large within-day failure (mean log MSE ratio +0.7401) comes mostly from fitting one residual model across all days, tuned on pooled error, which day 7 dominates. A per-day residual model, which I built after seeing the results (exploratory), beats the day mean on days 5, 7 and 11 in 10 of 10 fold seeds. It still loses on days 1 and 3 in 10 of 10 seeds. So "within each day" still fails, but there is real within-day signal on days 5 and 7 (permutation p 0.0050 each, Holm 0.0498).

## Verdicts per claim

| # | Claim (RESULTS-RAW.md) | Verdict | Runs behind it |
|---|---|---|---|
| 1 | The analysis reproduces and the clean copy is identical (130/130) | **holds** | r20261129-152453-8ae5, r20261129-152840-7b6e, r20261129-153006-dcf2 |
| 2 | Splits are leak-free; near-identical spectra stay together | **holds** | r20261129-152835-1825, r20261129-152856-382d |
| 3 | H1 not supported (headline 0.3743 vs B1 0.3435, 1 of 5 days) | **holds**, but "the selected procedure is worse than B1" is **weakened** (selection-rule artefact) | r20261129-153004-31fc, r20261129-152840-7b6e, r20261129-152837-d970 |
| 4 | Cube features (C7 PLSR-F3) significantly beat B1 on an unseen day (secondary, Holm p 0.0032) | **weakened**: the gain is real against B1 but day-level, not mushroom-level, and not significant at the level of days | r20261129-152851-8875, r20261129-152837-d970, r20261129-152843-a31c |
| 5 | H2 not supported (log ratio +0.7401, 2 of 5 days) | **holds** as a verdict; the size of the failure is **weakened** (pooled-tuning artefact) | r20261129-152856-382d, r20261129-152854-f0bd, r20261129-153754-9a95, r20261129-152840-7b6e |
| 6 | "On the near-constant days the spectra add error" | **does not hold for day 11** (a per-day model beats B2 there in 10 of 10 seeds); **holds for days 1 and 3** | r20261129-152856-382d, r20261129-152854-f0bd |
| 7 | "On days 5 and 7 the spectra carry some within-day signal" | **holds**: confirmed by permutation, survives Holm | r20261129-152854-f0bd, r20261129-153754-9a95 |
| 8 | H3 not supported | **holds**. The LODO gain of F3 is day-level (claim 4) | r20261129-152835-1825, r20261129-152851-8875 |
| 9 | H4–H6 not supported | **holds** (re-derived through the analysis rerun; CARS seeds 1–2 refitted identically). I did not retune these models. | r20261129-152453-8ae5, r20261129-153006-dcf2 |
| 10 | No replacement bar met | **holds**: even the best within-day result I found is far from the plan's within-day R² of 3/4 | r20261129-153754-9a95, r20261129-152840-7b6e |
| 11 | Gate failure is ledger coverage only, not a real traceability gap | **holds**: the content of the in-driver seeds is traceable and reproduces exactly | r20261129-153006-dcf2, r20261129-152453-8ae5 |
| 12 | Literature figures (Yang 2025, Malounas 2024) | **partly verified**: see §8 | web check, 29 Nov 2026 |

## 1. Rerun of the final analysis and the clean copy (claim 1: holds)

- **Analysis rerun** (r20261129-152453-8ae5). I re-executed `src/analysis.py` from the saved fits into `critic/outputs_rerun/`. `analysis.json` is identical (0 differing fields) and 11 of 11 tables are identical, with a largest difference of 0.
- **Independent clean-copy check** (same run). I compared `outputs/` with `_clean_rerun/outputs/` with my own comparer: 85 of 85 fit files identical, 0 missing, 0 extra; 11 of 11 tables and `analysis.json` identical; largest difference 0.
- **Refits from the raw files** (r20261129-152840-7b6e). B1 (leave-one-day-out), C7 PLSR-F3 (leave-one-day-out) and C8 (within-day, seed 0) were refitted by my own nested loop from the split and configuration files. Every out-of-fold prediction equals the saved one (largest difference 0).
- **Limit:** the clean copy ran on the same machine and read the same verified cube copy. It shows determinism, not portability.

## 2. Leakage (claim 2: holds)

From r20261129-152835-1825:
- **Split files.** Leave-one-day-out outer folds equal the day (1). Protocol B: 0 violations across seeds 0–2 (no group split across outer or inner folds, every outer fold holds all 5 days, inner rows = outer training rows). All three within-day split files regenerate exactly from the group file (1, 1, 1).
- **Near-identical spectra across folds.** 0 test mushrooms in any seed have a training spectrum closer than the audit threshold. With a much looser bar (the 25th percentile of nearest-neighbour distance, 0.0134), 37, 44 and 41 test mushrooms (seeds 0–2) do have a closer training neighbour.
  - That did not matter. Within a day, spectral distance does not predict label distance (Spearman per day −0.0121, −0.0893, 0.0423, 0.0341, 0.1318).
  - A 1-nearest-neighbour regressor inside the day is worse than the day mean on every day (log ratio 0.8092, 0.5311, 0.9353, 0.4808, 0.2889). Close spectra do not carry close labels, so they cannot leak them.
  - Regrouping with looser components (10th and 25th percentile thresholds) and rerunning the within-day models changed nothing material (r20261129-152856-382d: mean log ratio for C8 0.8056 and 0.7958 against 0.7757 with the original groups; for my per-day model −0.1831 and −0.1420 against −0.1236).
- **Copied rows.** 7 multi-member groups. Their labels differ by up to 0.0225 (median 0.0089). They stay in one fold, as required.
- **Transforms fitted outside the fold.** Predicting test mushrooms one at a time and as a batch gives the same result (largest difference 1.621e-14, for C8, MSC-PLSR and B1). So no test-set statistic enters the transform. Code reading agrees: MSC reference, centring, scaling, PCA, VIP, iPLS and CARS selection are all fitted in `fit()` on training rows only.
- **Cube-pixel leakage.** Not possible in any reported result. The pixel samples feed only the CNN (C6), and there are 0 C6 fit files. 2 pixel spectra are shared across mushrooms (clipped glare pixels), which is irrelevant.
- **ID and row order.** F1s and F3 pass the ID/block assertion (1, 1).
- **Cube ↔ CSV mapping.** Only 131 of 250 CSV spectra have their own cube spectrum as the best within-day match. That is far above chance and supports the mapping, but it does not prove it row by row. It can only add noise to F1/F3; it cannot leak.

## 3. Unseen day (H1; claims 3 and 4)

**The baselines at their best** (r20261129-152840-7b6e, outer-fold tuning, deliberately optimistic for the baselines):

| | pooled RMSE |
|---|---|
| B1, inner-tuned (as reported) | 0.3435 |
| B1, best single configuration chosen on the outer folds | 0.3159 |
| B1, best configuration chosen separately for each held-out day | 0.2820 |
| Plain PLSR B3, best LV chosen on the outer folds | 0.3207 |
| PLSR with any preprocessing, best chosen on the outer folds | 0.2965 |
| C7 PLSR-F3, honestly nested | 0.2546 |

Even the most generous B1 does not reach the honestly tuned cube-feature model on pooled error.

**Selection rule** (r20261129-153004-31fc):
- The pre-registered 1-SE rule reproduces exactly: 0.3743, 1 of 5 days won.
- Under leave-one-day-out the inner SE is huge (median 0.2697 of the inner score), so the 1-SE band admits almost anything. The rule then picks B3, B4, B3, B0 and B1, which are worse than B1 on average.
- **Plain argmin on the inner score** (same pool, no 1-SE) picks C7 PLSR-F3 in 3 folds, C7 PLSR-F1s in 1 and C2a in 1. It gives pooled RMSE 0.2981, below B1's 0.3435.
  - It beats B1 on only 3 of 5 days. It loses day 1 (0.1089 vs 0.0242) and day 3 (0.1947 vs 0.1802).
  - H1 needs at least 4 of 5 days, so **H1 stays unsupported under either rule**. The negative does not depend on the 1-SE choice; only the claim that the auto procedure is worse than B1 does.

**Is the cube-feature gain real, or day recognition?** Permutation tests on the actual model, the full nested pipeline refitted every time (r20261129-152851-8875):
- **Labels shuffled within each day** (100 shuffles: day means kept, mushroom-level link destroyed). C7 PLSR-F3 still scores 0.2773 on average (5th–95th percentile 0.2628 to 0.2956), against 0.2546 observed (p 0.0099, the smallest possible with 100 shuffles).
  - In 100% of the shuffles it still beats B1's 0.3435.
  - So the mushroom-level information adds only a little. The bulk of its advantage over B1 survives without it.
- **Day labels swapped between days** (all 119 other assignments of the five days' label sets, exact test). C7 PLSR-F3 beats B1 in only 27.73% of them, with median Δ +0.0380. The real assignment is unusual (p 0.0250).
- **Reading:** the cube features (size, shape, glare, texture; the non-spectral columns encode the day with η² up to 0.6848, log area 0.5494; r20261129-152835-1825) track the storage trend, so the model can **interpolate** the level of an unseen interior day. B1 cannot do that by construction: it can only output a training day's mean. This beats the person's baseline on pooled error, but it is **day-level skill (estimating where a batch sits in storage), not measuring each mushroom**.

**Day-level evidence** (r20261129-152837-d970). C7 PLSR-F3 beats B1 on 4 of 5 held-out days (all but day 1). Exact sign test p 0.1875, Holm across all conditions 1. The mean per-day ΔRMSE is −0.0682, with a 95% interval over the 5 days of −0.1882 to 0.0518. The Engineer's Holm p 0.0032 comes from resampling mushrooms within fixed days; it says nothing about a new day. With five days, no unseen-day claim can reach significance at the level of days.

**Without day 11** (sensitivity only, not a new headline; retrained as a 4-day leave-one-day-out with 3-day inner folds, r20261129-152843-a31c):

| model | day 1 | day 3 | day 5 | day 7 | pooled | days beating B1 |
|---|---|---|---|---|---|---|
| B1 | 0.0520 | 0.1041 | 0.1243 | 0.1913 | 0.1280 | — |
| B0 global mean | 0.1023 | 0.0727 | 0.0364 | 0.2121 | 0.1245 | 2 |
| B3 plain PLSR | 0.1047 | 0.1036 | 0.1836 | 0.1914 | 0.1517 | 1 |
| C1 PLSR + preprocessing | 0.1773 | 0.1014 | 0.1290 | 0.2004 | 0.1569 | 1 |
| C7 PLSR-F1s | 0.0667 | 0.1053 | 0.1037 | 0.1924 | 0.1258 | 1 |
| C7 PLSR-F3 | 0.0279 | 0.0446 | 0.1090 | 0.1682 | 0.1036 | 4 |
| C8 | 0.0704 | 0.1051 | 0.1586 | 0.1539 | 0.1273 | 1 |

- C7 PLSR-F3 beats B1 on all 4 days, but the global mean beats it on day 5.
- B1 is a weak baseline on an unseen day: even the global mean is lower pooled.
- Every error here is still several times the day's own SD (day SDs 0.0084, 0.0116, 0.0295, 0.0832), so bar 1 is nowhere near.
- **Day 11 itself:** every model misses by about 0.5 (C7 PLSR-F3 0.4857, B1 0.6147). This is pure extrapolation and cannot be fixed by modelling.

## 4. Within each day (H2; claims 5–7)

**Is the failure real?** It is partly an artefact of the design:
- C8 fits one residual PLSR across all days, and its LV count is tuned on pooled inner RMSE, which day 7 (SD 0.0832) dominates. That LV count then overfits the near-constant days.
- Evidence: with labels shuffled within days, C8's null median log ratio is 0.1380, far *better* than its real 0.7552 (seed 0). With real labels the tuning chases the day-7 signal and hurts days 1, 3 and 11 (r20261129-152854-f0bd).
- **Tuning cannot rescue the pooled C8.** Even its best configuration chosen on the outer folds has mean log ratio 0.1155 (r20261129-152840-7b6e). B1 under Protocol B at its best: 2.4678.

**A fairer model** (my addition, designed after seeing the results, so exploratory). It is a per-day residual PLSR fitted on that day's training mushrooms only, with LV 0 = the day mean allowed and chosen per day on the inner folds. Over 10 fold seeds (r20261129-152856-382d):

| day | C8 mean log ratio vs B2 | per-day model mean log ratio | seeds where per-day model beats B2 |
|---|---|---|---|
| day 1 | 1.8128 | 0.2757 | 0 of 10 |
| day 3 | 1.1861 | 0.1411 | 0 of 10 |
| day 5 | −0.3681 | −0.5655 | 10 of 10 |
| day 7 | −0.4488 | −0.2352 | 10 of 10 |
| day 11 | 1.6964 | −0.2343 | 10 of 10 |
| mean of days | 0.7757 (range 0.6947 to 0.9019) | −0.1236 (range −0.1814 to −0.00035) | all 5 days: 0 of 10 |

- The inner folds chose the day mean (LV 0) in only 8% of day-folds. They cannot tell when the spectra add nothing, which is why days 1 and 3 still lose.

**Permutation test on the actual models** (labels shuffled within day, full nested refit, 200 shuffles, fold seed 0; r20261129-152854-f0bd; Holm over the 10 per-day tests in r20261129-153754-9a95):

| | day 1 | day 3 | day 5 | day 7 | day 11 |
|---|---|---|---|---|---|
| C8: p (Holm) | 0.9950 (1) | 0.9950 (1) | 0.0050 (0.0498) | 0.0050 (0.0498) | 0.9900 (1) |
| C8: within-day R² | −4.7073 | −2.1768 | 0.2465 | 0.3524 | −3.9331 |
| per-day model: p (Holm) | 0.8657 (1) | 0.1741 (0.8706) | 0.0050 (0.0498) | 0.0050 (0.0498) | 0.0299 (0.1791) |
| per-day model: within-day R² | −0.3580 | −0.0208 | 0.5178 | 0.3192 | 0.1131 |

- The per-day model's mean log ratio is −0.1814 (seed 0), permutation p 0.0050.
- **Verdict:** real within-day signal exists on days 5 and 7 and survives correction (Holm p 0.0498; the floor is set by 200 shuffles). Day 11 is suggestive only (not significant after Holm). Days 1 and 3 show none.
- **H2 as pre-registered (all 5 days) fails under every variant and seed.** The per-day model would at best be "partially supported" (3 of 5 days). It is post hoc, so it is a lead for a new pre-registered test, not a result.
- The best within-day R² anywhere (0.5178, day 5) is well below the 3/4 the replacement bar needs.

## 5. Seeds

- Within-day fold seeds 0–9 (r20261129-152856-382d): C8's mean log ratio ranges 0.6947 to 0.9019 and is never below 0. The per-day model ranges −0.1814 to −0.00035. The sign of each day's result is the same in every seed.
- CARS (C4c) leave-one-day-out seeds 1 and 2 refitted identically (r20261129-153006-dcf2).

## 6. Effect sizes and multiple comparisons

- **Primary family (H1, H2).** Holm was applied as pre-registered and is reproduced.
- **Secondary family (34 tests).** Holm corrects the count, but the bootstrap unit is the mushroom within fixed days. At day level no leave-one-day-out condition is significant (sign test, Holm 1 for every condition; r20261129-152837-d970). Examples of pooled change against B1: C7 PLSR-F3 −25.885%, C7 PLSR-F1s −17.534%, C2a −2.187%; B3 plain PLSR +17.909%.
- **Within-day, day-level view** (mean of seeds, r20261129-152837-d970). C8 mean log ratio 0.8195, 95% interval over days −0.6254 to 2.2645, 2 of 5 days won. Every global model (C7, C3b and the others) is far worse, with intervals above 0: for example C7 PLSR-F3 3.7625 (1.2786 to 6.2464).
- **Smallest difference that matters (5%).** The pooled leave-one-day-out gains of the cube features exceed it. The within-day gains on days 5 and 7 do too. Neither turns into a supported hypothesis.

## 7. Plan compliance

- The selection rule, families, bootstrap and bars in `src/analysis.py` match PLAN §8–§10. I reproduced the selections fold by fold (r20261129-153004-31fc).
- **Deviations, all dated in PLAN `## Changes`:**
  1. Amendment 1, C6 reduced: justified by measured timing.
  2. Amendment 2, C6 not run: justified, and recorded as a failure, not a null. It means the plan's rank-4 candidate is untested.
  3. Amendment 3, liblinear for the linear SVR: justified by run time. It changes the intercept regularisation slightly. The disclosed partial libsvm scores are unused.
  4. Implementation notes (a)–(f): (b) and (f) matter. Seeds 1–2 running inside one run explains the gate's coverage count.
- **Not a deviation but a design weakness:** PLAN §7 makes the inner objective the pooled RMSE in Protocol B, while H2 is judged per day. That mismatch handicaps every within-day candidate on the low-SD days (§4).
- **Not a deviation but a design weakness:** under leave-one-day-out with 4 inner days, the 1-SE rule is too permissive to select anything but the simplest methods (§3).
- **Ledger coverage (claim 11).** The gate counts one ledger run per condition × seed. The in-driver seeds are a formal gap, not a traceability one: every such result is in a fit file, it is identical in the clean copy, and the 8 I refitted as a separate recorded run match exactly (r20261129-153006-dcf2). I did not rerun all of them as separate runs. That would add about 60 runs of identical numbers and could not change any verdict.

## 8. Literature figures (Lumi's point 4)

The text files in `literature/library/text/` are verbatim HTML extracts made by the literature agent, so checking against them alone would be circular. I checked the live pages with exact-phrase search on 29 Nov 2026. Everything in this section is **our reading** of those pages. The library tool could not verify these quotes, because it has no full text for either paper (my evidence rows e14–e16 are recorded as unverified), so none of it is cited as verified evidence:
| page searched | phrase | on the page? |
|---|---|---|
| sciencedirect.com S2772375524003514 | the halogen-lamp R²/RMSEP/RPD triple of the summary | found |
| same | the LED R²/RMSEP/RPD triple of the summary | found |
| same | "on day 1, 3, 5, 7, and 11" | found |
| same | "167 mushroom samples were randomly selected" | found |
| same | "103 ± 2 °C for 24 h" | found |
| same | "No. LV = 9", "C = 10; ε = 0.01" | found |
| same | "standard deviation of the predicted values" | found |
| same | the halogen SNV-PLSR cells of the results grid | **not found: unverified** |
| same | the LED 1D-CNN sentence of the key points | **not found: unverified** |
| pmc.ncbi.nlm.nih.gov PMC10823050 | mushroom maximum "87%" | found |
| same | "then the dry matter was calculated by subtracting moisture percentage" | found |

The 87% maximum fits the day-11 mushrooms near 0.85 g/g being real, nearly dried caps.
- None of these figures is a valid target under a grouped split. They come from random splits that mix storage days.

## 9. What I could not check, and why

- **C6 CNN.** It never produced a prediction, so there is nothing to test. Whether a CNN on pixel spectra would beat the day mean within a day is open.
- **A truly new storage run.** All five days come from one batch and one shelf. Leave-one-day-out tests a new day of *this* run, not a new harvest, camera session or season.
- **The day-11 labels** cannot be validated from the files. I only reproduced the label summary (r20261129-152453-8ae5).
- **Oven-drying repeatability** is not in the data, so SEP ≤ 2·SEL cannot be judged.
- **Row-by-row CSV ↔ cube correspondence** is supported (131 of 250 best matches) but not proven.
- **H4–H6 were not retuned or given extra budget.** Only their saved fits were re-analysed, plus the CARS seed refits.
- **Permutation p-values are floored** by the number of shuffles (1/101 and 1/201).

## Report gate (claim_check, gate on, against PLAN.md)

**Outcome: NOT PASSED, on pre-registered coverage only** (`check-REVIEW-CRITIC.md`). All numbers match recorded runs. Coverage: 33 of 93 condition × seed runs exist as separate ledger runs. This is the same gap the Engineer reported.
- **Limitation and deviation from PLAN §14:** within-day seeds 1–2, CARS seeds 1–2 and the batched linear-SVR conditions ran inside shared or driver runs. C6 never ran (amendments 1–2).
- **My judgement (§7):** this is a formal gap, not a traceability gap. The 8 in-driver fits I refitted match exactly.
- **C6's 6 condition × seed cells are a real gap:** there is no result.

## Reproducibility checklist

- **Code available?** Answer: Yes. Justification: `critic/rerun_analysis.py` and `critic/critic.py`. They reuse this project's own `src/` (models, splits, nested-CV logic) and no other team's code.
- **Data and checksums?** Answer: Yes. Justification: read in place from the verified inputs (`checksums/inputs.csv`). The cubes were not copied. My runs read only the CSV, `features/` and `audit/` files.
- **Environment?** Answer: Yes. Justification: the study's `.venv` (Python and packages pinned in `requirements.lock`). Every run's environment hash is in its `runs/<id>/run.json`.
- **Seeds?** Answer: Yes. Justification: `critic/critic.py`; permutations use `default_rng(1000+i)` (leave-one-day-out) and `default_rng(2000+i)` (within-day). Fold seeds are 0–9, with seeds 0–2 regenerating the committed split files exactly.
- **Splits saved?** Answer: Yes. Justification: `splits/`; seeds 0–2 are the committed files. Seeds 3–9 and the looser-group splits are regenerated deterministically by `within_splits()`.
- **Compute?** Answer: Yes. Justification: runs r20261129-152854-f0bd and r20261129-152851-8875; one Apple-silicon Mac. My longest runs took 528.4 s (within-day permutations) and 482.7 s (leave-one-day-out permutations).
- **Variance reported?** Answer: Yes. Justification: §4, §5 (run r20261129-152856-382d); fold seeds 0–9, permutation null distributions, and day-level intervals.
- **Limitations stated?** Answer: Yes. Justification: section §9.

## Reproduce

```
.venv/bin/python -I critic/rerun_analysis.py
.venv/bin/python -I critic/critic.py {leak|best|select|effects|noday11|seeds|perm_lodo --n 100|perm_within --n 200|holm|trace}
```
