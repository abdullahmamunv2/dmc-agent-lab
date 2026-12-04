# Data audit — SpectroFood mushroom rows and the five raw cubes

All numbers below come from run **r20261129-072052-416f** (group `audit`, seed 0, `audit/audit.py`) unless another run is named. The full set of numbers is in `audit/results.json`. Two earlier probe runs (r20261129-071452-f6b3, r20261129-071522-a57f) only read the file layout.

**Reproduce:** from the study root, `.venv/bin/python -I audit/audit.py` (one command, no arguments; set `AUDIT_SKIP_HASH=1` to skip the 10 GB hashing). The Python and package versions are pinned in `audit/environment.txt` (full lock in `env.lock`); every random step uses seed 0.

## What matters most

1. **The five blocks are almost the whole target.** 98% of the dry-matter variance (between-block share 0.9819) lies between blocks. If you predict each mushroom's dry matter as the mean of the other mushrooms in its block, you get R² = 0.9811. Block 5 is at about 85% dry matter (mean 0.8529), so the blocks look like drying stages rather than storage days. The data does not say what the blocks are. Pooled R² on random folds will mostly measure whether a model recognises the block.
2. **13 rows are copies of a neighbouring row's spectrum** (8 identical pairs, e.g. M18 = M19, M248 = M249 = M250). Their cubes are clearly different mushrooms and their dry-matter values differ, so these copies are errors in the CSV, not true repeats.
3. **Per-mushroom pixels can be recovered.** Every cube file holds 50 mushrooms that are already cropped, one variable each, named M001…M250. They map one to one onto CSV rows M1…M250, the spectral check supports that mapping, and each mushroom separates from the dark background with a simple threshold.

## 1. Mushroom rows of SpectroFood_dataset.csv

- The file contains four food tables, one under the other, each with its own header line and separated by blank lines: Leek (288 rows, 421 bands), the mushroom table headed `Mush No, Dry matter` (250 rows, 204 bands), Broccoli (250 rows, 150 bands) and Apple (240 rows, 141 bands).
- **Mushroom table:** 250 rows with 250 unique IDs, M1…M250 in order. Columns are the ID, dry matter, and 204 spectral bands. There are 0 missing cells and 0 rows of the wrong length.
- **Band grid:** 400.0 to 998.04 nm, steps of 2.94–2.95 nm (mean 2.946 nm). This is exactly the cube grid (largest difference 0 nm).
- **Spectra:** values range from 0.0831 to 0.8723, with no value above 1.
- **Dry matter is stored as a fraction, not a percent.** Range 0.0565 to 0.8686; mean 0.2887, SD 0.2959, median 0.1251; quartiles 0.0889 and 0.3350; 5th and 95th percentiles 0.0657 and 0.8597. The distribution is strongly bimodal: four blocks sit between about 0.06 and 0.63, and block 5 sits near 0.85. There are 249 distinct values; one value appears twice (2 rows).

## 2. The five blocks of 50

- **How the blocks are identified.** Block = cube file: Mushroom_k.mat holds M(50k−49)…M(50k). The CSV IDs are in the same order, so block = row order // 50 + 1. All 250 rows agree with that rule. There is no block or date column in the CSV.

| block | n | DM mean | DM SD | min | max |
|---|---|---|---|---|---|
| 1 | 50 | 0.0713 | 0.0084 | 0.0565 | 0.0946 |
| 2 | 50 | 0.0939 | 0.0116 | 0.0706 | 0.1194 |
| 3 | 50 | 0.1315 | 0.0295 | 0.0895 | 0.2173 |
| 4 | 50 | 0.2943 | 0.0832 | 0.1587 | 0.6306 |
| 5 | 50 | 0.8529 | 0.0080 | 0.8358 | 0.8686 |

- **Variance between blocks.** SS_between / SS_total = 0.9819; ICC(1) = 0.9852.
- **Simple reference scores**, all out of fold:
  - predict the global mean (leave-one-out): R² −0.0080, RMSE 0.2965;
  - predict the block mean (leave-one-out within the block): R² 0.9811, RMSE 0.0406.
- **Can the spectra alone tell the blocks apart?** Yes, well above chance. The classifier (scale, 10 principal components, LDA; stratified 5-fold CV repeated 5 times) reached 0.8200 accuracy (SD 0.0088) on raw spectra and 0.7944 (SD 0.0074) on SNV spectra; chance is 0.2.
  - Block 1 is never confused with another block (50/50).
  - The confusions are 2↔3 and 4↔5 (confusion table in `results.json`).
  - A model that only predicts the block from the SNV spectrum and outputs that block's training-fold mean scores R² 0.6506 (RMSE 0.1746). That is how much a pure "block recogniser" already earns.
- **Order inside a block.** Order is not tied to dry matter inside a block (Spearman between position and DM from −0.1643 to 0.1725 across blocks). Across the whole file, ID order is tied to DM (Spearman 0.9460), only because the blocks come in order.

## 3. Near-identical and duplicate spectra

- **Distance used:** relative RMS difference between two spectra, divided by their mean level.
- **Nearest-neighbour distances between rows:** median 0.0178, quartiles 0.0134 and 0.0230, maximum 0.1333; 13 rows are at 0.
- **Threshold = 0.0055.** It is the geometric midpoint of the widest log gap in the sorted nearest-neighbour distances below the median (the gap runs from 0.0050 to 0.0059). That gap is narrow (log ratio 0.1566), so the threshold separates the exact copies plus one more pair, not a clear population. Rows closer than the threshold are linked, and a group is everything linked together (single linkage).
- **Groups at 0.0055:** 242 groups — 235 single rows, 6 pairs and 1 triple (15 rows in total). No group crosses blocks. The median within-group DM SD is 0.0063.
- **Exact duplicates** (8 pairs, 13 rows, all with adjacent IDs and always in the same block): M18=M19, M77=M78, M88=M89, M175=M176, M230=M231, and M248=M249=M250 (three pairs). The 2 further rows grouped at 0.0055 are one close but not identical pair.
  - Their cubes are different mushrooms: the masked cube means of these pairs differ by relative RMS 0.0843 or more, while the median cube-to-nearest-cube distance is 0.0169.
  - Their dry-matter values also differ, by up to 0.0225.
  - These are copy errors in the CSV.
- **Sensitivity (single linkage):** at 0.005 or below, only the 13 exact rows are grouped. At 0.01, 233 groups form, the largest of size 4, with 30 rows grouped and 1 group crossing blocks. Full table in `results.json`.
- **This does not confirm the earlier review's "many near-identical spectra".** Apart from the copied rows, the closest mushrooms are about as close to each other as typical neighbours are. The data is better described as tightly packed spectra within each block.
- **Saved file:** `audit/mushroom_groups.csv` with columns `row_id, csv_id, block, near_dup_group, dry_matter`.

## 4. The cubes in data/cubes

- **Inputs are verified.** `data/cubes` is a symlink to `/Users/abdullahalmamun/localoy/DCM/zenodo_10302438`. All 6 input files (the CSV and 5 cubes) match the MD5 Zenodo publishes (6 of 6). SHA-256 and MD5 for each file are in `audit/checksums.csv`, taken from the Zenodo API records saved in `audit/zenodo/`.
- **File format.** MATLAB v5 (not HDF5) .mat files, uncompressed float64, 1.025e10 bytes for the five files (sizes per file in `checksums.csv`). Each file contains:
  - 50 float64 arrays M###, each height × width × 204 and already cropped around one mushroom (crop sizes per mushroom are in `mushroom_cube_map.csv`);
  - `Labels` (the 50 names);
  - `Wavelengths` (1×204, 400.0–998.04 nm, the same in all five files and equal to the CSV grid).
- **Calibration.** There are no white or dark references and no raw counts in the files. The arrays are already calibrated reflectance:
  - the background is dark (corner pixels of the arrays checked in probe run r20261129-071522-a57f were far below the mushroom centre);
  - 42% of mushroom pixels (mean share 0.4207) go above 1 in at least one band, from specular glare or a white reference darker than the sample.
- **One mushroom per array, and the mushroom can be cut out.** The mask is an Otsu threshold on the per-pixel mean reflectance, keeping the largest connected region with holes filled.
  - Mushroom size: 4156 to 21631 px (median 11189.5).
  - Small specks were dropped in 201 of 250 arrays.
  - Masks are saved in `audit/masks.npz`, keyed `Mushroom_k__M###`.
- **Matching each mushroom to its CSV row.** The mapping comes from the names: cube M### ↔ CSV M#. All 250 names were found, in identity order. The spectral checks:
  - **Not a plain mean.** The CSV spectrum is not the plain mean of the mushroom pixels. Its own-row relative RMS has a median of 0.6613, because the CSV is about half as bright: CSV / mask mean has a median of 0.5084, nearly flat across bands (median band CV 0.0109).
  - **A mix reproduces it.** CSV ≈ a · (mushroom mean) + b · (background mean) of the same crop fits with a median relative RMS of 0.0057 (worst 0.0956); median a = 0.4769, b = 0.2213. So the CSV was most likely averaged over a larger region, or on a different reflectance scale. The exact recipe cannot be recovered from these files.
  - **The mix picks the right row.** Fitting each cube's mix to all 250 CSV rows, its own row is the best fit for 156/250 mushrooms and in the top 5 for 224/250 (median rank 0). The shape correlation with its own row has a median of 0.9991 and a minimum of 0.9908.
  - **Why some miss.** The misses are expected: neighbouring mushrooms differ by only about 0.018 in relative RMS (section 3), and 13 CSV rows are copies.
  - **Verdict:** the name mapping holds, and nothing contradicts it.
  - Saved in `audit/mushroom_cube_map.csv`: cube file, variable, block, crop size, mask pixels, mix coefficients and residual, and the own-row rank for each check.
- **Cost to read.** A whole file loads with `scipy.io.loadmat` in about 2.0 s (file 1, probe run r20261129-071522-a57f), and all five loaded in 7.0 s in the audit run. These reads probably came from the disk cache; a cold first read was not timed separately. Memory is about one file's size per file loaded, so read one file at a time on this 16 GB machine. Hashing all inputs took 25.7 s. The full audit takes under a minute.

## 5. Other risks of leakage or label problems

- **Block confound.** See section 2: random K-fold folds leak the block. Report leave-one-block-out and within-block scores alongside pooled ones, and always next to the block-mean reference (R² 0.9811).
- **Block 4 is the only block with a wide spread** (0.1587–0.6306; one row with within-block |z| > 3, max |z| 4.0434). That is where within-block skill can really be tested. Block 5 is nearly constant (SD 0.0080).
- **Copied CSV spectra (13 rows).** If they are split across folds, the test set contains a training spectrum with a different label. Keep each group in one fold (`near_dup_group`), or better, use the cube-derived spectrum for those rows.
- **Mushroom size tracks dry matter** (Spearman −0.5466 between mask pixels and DM), which fits with shrinkage on drying. Region or texture features from the cubes will carry size, and size carries the block. Check any cube feature against size alone.
- **Spectral outliers.** In 10-PC SNV space, 5 rows exceed the 99% χ²(10) Hotelling limit (max T² 56.1297). Flag them; don't drop them without cause.
- **Preprocessing.** SNV, PCA or scaling must be fitted inside each training fold. This audit's classifier does so through a scikit-learn pipeline.
- **IDs encode the block.** ID number // 50 is the block, so never use the ID or row index as a feature.

## The split the data demands

**Group folds by block (leave-one-block-out) plus within-block CV, with `near_dup_group` kept together in every fold.** The blocks carry 98% of the target variance and can be recognised from the spectra, so only block-aware scores show skill beyond recognising the block.

## Files

`audit/audit.py` (the audit), `audit/probe.py` and `audit/probe2.py` (layout probes), `audit/AUDIT.md`, `audit/results.json`, `audit/checksums.csv`, `audit/mushroom_groups.csv`, `audit/mushroom_cube_map.csv`, `audit/masks.npz`, `audit/environment.txt`, `audit/zenodo/record_*.json`.
