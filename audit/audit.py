"""Data audit of the SpectroFood mushroom rows and the five raw mushroom cubes.

Written from scratch for this study. Run from the study root:
    .venv/bin/python -I audit/audit.py
Writes (all in audit/):
    checksums.csv          sha256 + md5 of every input file, compared with Zenodo's published md5
    mushroom_groups.csv    row id, CSV sample id, block, near-duplicate group (for folds)
    mushroom_cube_map.csv  CSV row <-> cube file / variable, pixel count, match distances
    masks.npz              per-mushroom foreground mask (bool) from the segmentation used
    results.json           every number the audit reports (also copied to $RUN_DIR/metrics.json)
    environment.txt        Python and package versions used
Seed: 0 everywhere randomness is used.
"""
import os, sys, csv, json, time, glob, hashlib, platform
from importlib import metadata
import numpy as np
import scipy.io as sio
from scipy import ndimage
from scipy.sparse.csgraph import connected_components
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

SEED = 0
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "audit")
RUN_DIR = os.environ.get("RUN_DIR", OUT)
SKIP_HASH = os.environ.get("AUDIT_SKIP_HASH") == "1"
R = {}          # every reported number
STAGES = ["checksums", "csv rows", "cubes + match", "blocks", "near-duplicates", "other risks", "write"]


def progress(i):
    print(f"RUN_PROGRESS {i}/{len(STAGES)} stage", flush=True)


def metric(name, value, step=0):
    R[name] = float(value) if isinstance(value, (int, float, np.integer, np.floating)) else value
    if isinstance(value, (int, float, np.integer, np.floating)):
        print(f"RUN_METRIC {name}={float(value):.6g} step={step}", flush=True)


def isnum(x):
    try:
        float(x)
        return True
    except ValueError:
        return False


def rel_rms(a, b):
    """Relative RMS difference between spectra (rows of a vs rows of b), as a fraction of their mean level."""
    a = np.atleast_2d(a); b = np.atleast_2d(b)
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).mean(-1)
    lvl = (a.mean(1)[:, None] + b.mean(1)[None, :]) / 2
    return np.sqrt(d2) / lvl


# ---------------------------------------------------------------- 0 checksums
progress(0)
zen = {}
for fp in glob.glob(os.path.join(OUT, "zenodo", "record_*.json")):
    rec = json.load(open(fp))
    for f in rec.get("files", []):
        zen[f["key"]] = (f.get("checksum", ""), f.get("size"), rec["id"])
inputs = [os.path.join(DATA, "SpectroFood_dataset.csv")] + sorted(glob.glob(os.path.join(DATA, "cubes", "*.mat")))
rows_ck = []
t0 = time.time()
for fp in inputs:
    name = os.path.basename(fp)
    md5, sha = hashlib.md5(), hashlib.sha256()
    if not SKIP_HASH:
        with open(fp, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 23), b""):
                md5.update(chunk); sha.update(chunk)
    zmd5, zsize, zrec = zen.get(name, ("", None, ""))
    zmd5 = zmd5.split(":", 1)[-1]
    rows_ck.append({"file": os.path.relpath(fp, ROOT), "bytes": os.path.getsize(fp),
                    "sha256": sha.hexdigest(), "md5": md5.hexdigest(),
                    "zenodo_record": zrec, "zenodo_md5": zmd5, "zenodo_bytes": zsize,
                    "md5_matches_zenodo": (md5.hexdigest() == zmd5) if zmd5 else "no published md5 found"})
    print("hashed", name, rows_ck[-1]["md5"], "zenodo", zmd5, flush=True)
metric("hash_seconds", time.time() - t0)
metric("n_input_files_matching_zenodo_md5", sum(1 for r in rows_ck if r["md5_matches_zenodo"] is True))
metric("n_input_files", len(rows_ck))
if not SKIP_HASH:
    with open(os.path.join(OUT, "checksums.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_ck[0])); w.writeheader(); w.writerows(rows_ck)

# ---------------------------------------------------------------- 1 csv rows
progress(1)
lines = list(csv.reader(open(inputs[0], encoding="utf-8-sig", newline="")))
sections, cur = [], None
for i, r in enumerate(lines):
    cells = [c.strip() for c in r]
    while cells and cells[-1] == "":
        cells.pop()
    if not cells:
        cur = None
        continue
    if len(cells) > 3 and not isnum(cells[0]) and not isnum(cells[1]) and all(isnum(c) for c in cells[2:]) \
            and float(cells[2]) > 300:
        cur = {"name": cells[0], "target": cells[1], "wl": np.array([float(c) for c in cells[2:]]), "line": i, "rows": []}
        sections.append(cur)
        continue
    if cur is not None:
        cur["rows"].append((i, cells))
for s in sections:
    print(f"section {s['name']!r} target {s['target']!r} header line {s['line']} bands {len(s['wl'])} "
          f"{s['wl'][0]}-{s['wl'][-1]} rows {len(s['rows'])} first ids {[c[0] for _, c in s['rows'][:3]]}", flush=True)
mus = [s for s in sections if "mush" in s["name"].lower()]
if not mus:
    mus = [s for s in sections if len(s["wl"]) == 204]
assert len(mus) == 1, f"cannot identify one mushroom section: {[s['name'] for s in sections]}"
mus = mus[0]
R["csv_sections"] = {s["name"]: {"rows": len(s["rows"]), "bands": len(s["wl"])} for s in sections}
R["mushroom_section_header"] = [mus["name"], mus["target"]]
wl_csv = mus["wl"]
nb = len(wl_csv)
ids, dm, X, n_missing, bad_len = [], [], [], 0, 0
for line_no, cells in mus["rows"]:
    vals = cells[1:]
    if len(vals) != nb + 1:
        bad_len += 1
    vals = (vals + [""] * (nb + 1))[: nb + 1]
    nums = [float(v) if isnum(v) else np.nan for v in vals]
    n_missing += sum(1 for v in vals if not isnum(v))
    ids.append(cells[0]); dm.append(nums[0]); X.append(nums[1:])
ids = np.array(ids); dm = np.array(dm); X = np.array(X)
N = len(ids)
metric("csv_mushroom_rows", N)
metric("csv_mushroom_bands", nb)
metric("csv_mushroom_missing_cells", n_missing)
metric("csv_mushroom_rows_wrong_length", bad_len)
metric("csv_unique_ids", len(set(ids)))
metric("csv_wl_first_nm", wl_csv[0]); metric("csv_wl_last_nm", wl_csv[-1])
st = np.diff(wl_csv)
metric("csv_wl_step_min_nm", st.min()); metric("csv_wl_step_max_nm", st.max()); metric("csv_wl_step_mean_nm", st.mean())
R["csv_first_ids"] = list(ids[:5]); R["csv_last_ids"] = list(ids[-5:])
for k, v in zip(["min", "p05", "p25", "median", "p75", "p95", "max"], np.quantile(dm, [0, .05, .25, .5, .75, .95, 1])):
    metric(f"dm_{k}", v)
metric("dm_mean", dm.mean()); metric("dm_sd", dm.std(ddof=1))
metric("dm_n_unique_values", len(np.unique(dm)))
metric("spectra_min", np.nanmin(X)); metric("spectra_max", np.nanmax(X))
metric("spectra_n_values_above_1", int((X > 1).sum()))
_, inv, cnt = np.unique(X, axis=0, return_inverse=True, return_counts=True)
metric("exact_duplicate_spectra_rows", int((cnt[inv.ravel()] > 1).sum()))
metric("rows_sharing_dm_value_with_another", int(sum(c for c in np.unique(dm, return_counts=True)[1] if c > 1)))

# ---------------------------------------------------------------- 2 cubes + match
progress(2)
cube_files = sorted(glob.glob(os.path.join(DATA, "cubes", "Mushroom_*.mat")))
cube_mean_mask, cube_mean_all, cube_mean_core, halves, cube_mean_bg = [], [], [], [], []
cmap = []
masks = {}
load_s, cube_bytes = [], []
wl_cube_ref = None
for fi, fp in enumerate(cube_files):
    t0 = time.time()
    m = sio.loadmat(fp)
    load_s.append(time.time() - t0)
    cube_bytes.append(os.path.getsize(fp))
    labels = [str(x).strip() for x in np.atleast_1d(m["Labels"]).ravel()]
    wl_c = np.asarray(m["Wavelengths"], float).ravel()
    if wl_cube_ref is None:
        wl_cube_ref = wl_c
    R.setdefault("cube_wavelengths_identical_across_files", True)
    if not np.allclose(wl_c, wl_cube_ref):
        R["cube_wavelengths_identical_across_files"] = False
    for li, lab in enumerate(labels):
        c = np.asarray(m[lab], dtype=np.float64)
        h, w_, b = c.shape
        if not np.allclose(wl_c, wl_csv):
            Wi = np.stack([np.interp(wl_csv, wl_c, e) for e in np.eye(len(wl_c))], 1)  # nb_csv x nb_cube linear interp
            c = c @ Wi.T
        img = c.mean(2)
        # Otsu threshold on per-pixel mean reflectance
        hist, edges = np.histogram(img, bins=256)
        p = hist / hist.sum(); ctr = (edges[:-1] + edges[1:]) / 2
        w0 = np.cumsum(p); mu = np.cumsum(p * ctr); mt = mu[-1]
        sb = (mt * w0 - mu) ** 2 / (w0 * (1 - w0) + 1e-12)
        thr = ctr[np.argmax(sb)]
        fg = img > thr
        lab_img, nlab = ndimage.label(fg)
        if nlab > 1:
            sizes = ndimage.sum(fg, lab_img, range(1, nlab + 1))
            fg = lab_img == (1 + int(np.argmax(sizes)))
        fg = ndimage.binary_fill_holes(fg)
        core = ndimage.binary_erosion(fg, iterations=3)
        flat = c.reshape(-1, nb)
        cube_mean_mask.append(flat[fg.ravel()].mean(0))
        cube_mean_all.append(flat.mean(0))
        cube_mean_bg.append(flat[~fg.ravel()].mean(0))
        cube_mean_core.append(flat[core.ravel()].mean(0) if core.any() else flat[fg.ravel()].mean(0))
        rr, cc = np.nonzero(fg)
        top = fg & (np.arange(h)[:, None] < np.median(rr)); bot = fg & ~top
        left = fg & (np.arange(w_)[None, :] < np.median(cc)); right = fg & ~left
        halves.append((flat[top.ravel()].mean(0), flat[bot.ravel()].mean(0), flat[left.ravel()].mean(0), flat[right.ravel()].mean(0)))
        masks[f"{os.path.basename(fp)[:-4]}__{lab}"] = fg
        cmap.append({"cube_file": os.path.relpath(fp, ROOT), "cube_var": lab, "cube_index": len(cmap),
                     "block_from_cube": fi + 1, "height": h, "width": w_, "n_pixels_mushroom": int(fg.sum()),
                     "otsu_threshold": float(thr), "n_components_before_cleanup": int(nlab),
                     "share_pixels_above_1": float((flat[fg.ravel()] > 1).any(1).mean())})
    print(f"cube {os.path.basename(fp)}: {len(labels)} mushrooms, load {load_s[-1]:.1f}s", flush=True)
    print(f"RUN_METRIC cube_load_seconds={load_s[-1]:.3f} step={fi+1}", flush=True)
    del m
R["cube_wavelengths_first_last_nm"] = [float(wl_cube_ref[0]), float(wl_cube_ref[-1])]
metric("cube_n_bands", len(wl_cube_ref))
metric("cube_wl_max_abs_diff_to_csv_nm", float(np.abs(wl_cube_ref - wl_csv).max()) if len(wl_cube_ref) == nb else -1)
metric("cube_n_mushrooms_total", len(cmap))
metric("cube_load_seconds_total", sum(load_s))
metric("cube_bytes_total", sum(cube_bytes))
npx = np.array([r["n_pixels_mushroom"] for r in cmap])
metric("mushroom_pixels_min", npx.min()); metric("mushroom_pixels_median", np.median(npx)); metric("mushroom_pixels_max", npx.max())
metric("masks_with_more_than_one_component", sum(1 for r in cmap if r["n_components_before_cleanup"] > 1))
metric("share_mushroom_pixels_with_any_band_above_1_mean", np.mean([r["share_pixels_above_1"] for r in cmap]))

# mapping by identifier: cube variable M### <-> CSV sample id M#; the spectra then test it
id_to_row = {s: i for i, s in enumerate(ids)}
ci = np.array([id_to_row.get("M" + str(int(r["cube_var"][1:])), -1) for r in cmap])
metric("map_by_id_found", int((ci >= 0).sum()))
metric("map_by_id_is_identity_order", int((ci == np.arange(len(cmap))).sum()))
snvf = lambda A: (A - A.mean(1, keepdims=True)) / A.std(1, keepdims=True)
variants = {"mask": np.array(cube_mean_mask), "all_pixels": np.array(cube_mean_all), "eroded_mask": np.array(cube_mean_core)}
best_var, best_med = None, np.inf
for vn, Mv in variants.items():
    for rep, (A, B) in {"raw": (Mv, X), "snv": (snvf(Mv), snvf(X) + 0)}.items():
        if rep == "snv":
            D_ = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).mean(-1))
        else:
            D_ = rel_rms(A, B)
        own = D_[np.arange(len(Mv)), ci]
        rank = (D_ < own[:, None]).sum(1)          # rows closer than its own row
        metric(f"match_{vn}_{rep}_own_row_median_dist", np.median(own))
        metric(f"match_{vn}_{rep}_own_row_is_nearest", int((rank == 0).sum()))
        metric(f"match_{vn}_{rep}_own_row_in_top5", int((rank < 5).sum()))
        metric(f"match_{vn}_{rep}_own_row_rank_median", np.median(rank))
        ri_, ci_ = linear_sum_assignment(D_)
        metric(f"match_{vn}_{rep}_hungarian_agrees_with_id", int((ci_ == ci).sum()))
        if rep == "snv" and (rank == 0).sum() > -best_med:
            best_med, best_var = -(rank == 0).sum(), vn
R["match_best_variant_snv"] = best_var
# can the CSV spectrum be written as a mix of the mushroom mean and the background mean of its crop?
Mm, Mb = np.array(cube_mean_mask), np.array(cube_mean_bg)
mix_res, mix_a, mix_b = [], [], []
for i in range(len(cmap)):
    A = np.stack([Mm[i], Mb[i]], 1); y = X[ci[i]]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    mix_a.append(coef[0]); mix_b.append(coef[1])
    mix_res.append(np.sqrt(((A @ coef - y) ** 2).mean()) / y.mean())
    cmap[i]["mix_coef_mushroom"] = float(coef[0]); cmap[i]["mix_coef_background"] = float(coef[1]); cmap[i]["mix_relrms"] = float(mix_res[-1])
metric("mix_fit_relrms_median", np.median(mix_res)); metric("mix_fit_relrms_max", np.max(mix_res))
metric("mix_coef_mushroom_median", np.median(mix_a)); metric("mix_coef_background_median", np.median(mix_b))
# identification test: fit the same 2-component mix of cube i to every CSV row; is its own row the best fit?
mix_rank = np.zeros(len(cmap), int)
for i in range(len(cmap)):
    A = np.stack([Mm[i], Mb[i]], 1)
    P = A @ np.linalg.lstsq(A, X.T, rcond=None)[0]           # projections of all rows
    res = np.sqrt(((P - X.T) ** 2).mean(0)) / X.mean(1)
    mix_rank[i] = int((res < res[ci[i]]).sum())
    cmap[i]["mix_own_row_rank"] = int(mix_rank[i])
metric("mix_own_row_is_best_fit", int((mix_rank == 0).sum()))
metric("mix_own_row_in_top5", int((mix_rank < 5).sum()))
metric("mix_own_row_rank_median", np.median(mix_rank))
ratio_scale = X[ci] / Mm
metric("csv_over_mask_mean_ratio_median", np.median(ratio_scale))
metric("csv_over_mask_mean_ratio_bandcv_median", np.median(ratio_scale.std(1) / ratio_scale.mean(1)))
M = variants[best_var]
D = np.sqrt(((snvf(M)[:, None, :] - snvf(X)[None, :, :]) ** 2).mean(-1))
srt = np.sort(D, 1)
ratio = srt[:, 0] / srt[:, 1]
metric("match_best_to_second_ratio_median", np.median(ratio)); metric("match_best_to_second_ratio_max", ratio.max())
corr_diag = np.array([np.corrcoef(M[i], X[ci[i]])[0, 1] for i in range(len(M))])
metric("match_identity_corr_min", corr_diag.min()); metric("match_identity_corr_median", np.median(corr_diag))
for i, r in enumerate(cmap):
    r["csv_row"] = int(ci[i]); r["csv_id"] = ids[ci[i]]
    r["snv_dist_to_own_row"] = float(D[i, ci[i]]); r["own_row_rank"] = int((D[i] < D[i, ci[i]]).sum())
    r["corr_to_own_row"] = float(np.corrcoef(M[i], X[ci[i]])[0, 1])
R["example_match_M001"] = {"csv_band_values_first5": X[ci[0], :5].round(5).tolist(), "cube_mask_mean_first5": Mm[0, :5].round(5).tolist(),
                          "cube_all_pixel_mean_first5": np.array(cube_mean_all)[0, :5].round(5).tolist()}

# ---------------------------------------------------------------- 3 blocks
progress(3)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_predict
row_to_block = np.zeros(N, int)
for r in cmap:
    row_to_block[r["csv_row"]] = r["block_from_cube"]
block_by_order = np.arange(N) // 50 + 1
metric("block_cube_equals_row_order", int((row_to_block == block_by_order).sum()))
blk = row_to_block
gm = dm.mean(); sst = ((dm - gm) ** 2).sum(); ssb = 0
for b in range(1, 6):
    d = dm[blk == b]
    metric(f"block{b}_n", len(d)); metric(f"block{b}_dm_mean", d.mean()); metric(f"block{b}_dm_sd", d.std(ddof=1))
    metric(f"block{b}_dm_min", d.min()); metric(f"block{b}_dm_max", d.max())
    ssb += len(d) * (d.mean() - gm) ** 2
metric("dm_share_variance_between_blocks", ssb / sst)
k = 5; n0 = N / k
msb = ssb / (k - 1); msw = (sst - ssb) / (N - k)
metric("dm_icc1_blocks", (msb - msw) / (msb + (n0 - 1) * msw))
# trivial references (out of fold): global mean (LOO) and block mean (LOO within block)
loo_g = (dm.sum() - dm) / (N - 1)
loo_b = np.array([(dm[blk == blk[i]].sum() - dm[i]) / ((blk == blk[i]).sum() - 1) for i in range(N)])
r2 = lambda y, p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
metric("ref_r2_loo_global_mean", r2(dm, loo_g)); metric("ref_rmse_loo_global_mean", np.sqrt(((dm - loo_g) ** 2).mean()))
metric("ref_r2_loo_block_mean", r2(dm, loo_b)); metric("ref_rmse_loo_block_mean", np.sqrt(((dm - loo_b) ** 2).mean()))
# block separability from the spectra alone
snv = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
accs = {}
for nm, F in [("raw", X), ("snv", snv)]:
    a_rep = []
    for rep in range(5):
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED + rep)
        pred = cross_val_predict(make_pipeline(StandardScaler(), PCA(10, random_state=SEED), LinearDiscriminantAnalysis()), F, blk, cv=cv)
        a_rep.append((pred == blk).mean())
        if rep == 0:
            accs[nm] = pred
    metric(f"block_clf_acc_{nm}_mean5x5cv", np.mean(a_rep)); metric(f"block_clf_acc_{nm}_sd5x5cv", np.std(a_rep))
metric("block_clf_chance", 0.2)
pred = accs["snv"]
conf = np.zeros((5, 5), int)
for t, p_ in zip(blk, pred):
    conf[t - 1, p_ - 1] += 1
R["block_confusion_snv_rep0_rows_true"] = conf.tolist()
# what a "day recogniser" scores on dry matter: predicted block -> that block's training mean (out of fold)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
pdm = np.zeros(N)
for tr, te in cv.split(snv, blk):
    clf = make_pipeline(StandardScaler(), PCA(10, random_state=SEED), LinearDiscriminantAnalysis()).fit(snv[tr], blk[tr])
    bm = {b: dm[tr][blk[tr] == b].mean() for b in range(1, 6)}
    pdm[te] = [bm[b] for b in clf.predict(snv[te])]
metric("ref_r2_predicted_block_mean_snv", r2(dm, pdm)); metric("ref_rmse_predicted_block_mean_snv", np.sqrt(((dm - pdm) ** 2).mean()))

# ---------------------------------------------------------------- 4 near-duplicates
progress(4)
Dxx = rel_rms(X, X); np.fill_diagonal(Dxx, np.inf)
nnd = Dxx.min(1)
for q, v in zip(["min", "p05", "p25", "median", "p75", "max"], np.quantile(nnd, [0, .05, .25, .5, .75, 1])):
    metric(f"nn_relrms_{q}", v)
# threshold: two different mushrooms are "near-identical" when they differ less than two halves of one mushroom do
half_d = np.array([0.5 * (rel_rms(t, b_)[0, 0] + rel_rms(l, r_)[0, 0]) for t, b_, l, r_ in halves])
metric("within_mushroom_half_relrms_median", np.median(half_d))
metric("within_mushroom_half_relrms_p25", np.quantile(half_d, .25))
# The half-vs-half scale is ~10x the nearest-neighbour scale (the CSV spectra are not the mask means), so it is
# not usable. Threshold instead = the widest gap in the sorted nearest-neighbour distances (log scale) below the
# median NN distance: rows below it are separated from the bulk of mushroom-to-mushroom distances.
sn = np.sort(nnd[nnd > 0])
lo = sn[sn <= np.median(nnd)]
gaps = np.log(lo[1:]) - np.log(lo[:-1])
gi = int(np.argmax(gaps))
thr = float(np.sqrt(lo[gi] * lo[gi + 1]))
metric("nn_gap_log_ratio", gaps[gi]); metric("nn_gap_lower", lo[gi]); metric("nn_gap_upper", lo[gi + 1])
metric("rows_exact_duplicate_of_another", int((nnd == 0).sum()))
exact_pairs = [(int(i), int(j)) for i in range(N) for j in range(i + 1, N) if Dxx[i, j] == 0]
Dcube = rel_rms(Mm, Mm)
R["exact_duplicate_pairs"] = [{"rows": [i, j], "ids": [ids[i], ids[j]], "blocks": [int(blk[i]), int(blk[j])],
                               "dm": [float(dm[i]), float(dm[j])], "cube_mask_mean_relrms": float(Dcube[i, j]),
                               "pixels": [int(npx[i]), int(npx[j])]} for i, j in exact_pairs]
np.fill_diagonal(Dcube, np.inf)
metric("cube_mask_mean_nn_relrms_median", np.median(Dcube.min(1)))
if exact_pairs:
    metric("exact_dup_pairs", len(exact_pairs))
    metric("exact_dup_pairs_cube_relrms_min", min(Dcube[i, j] for i, j in exact_pairs))
    metric("exact_dup_pairs_dm_absdiff_max", max(abs(dm[i] - dm[j]) for i, j in exact_pairs))
metric("near_dup_threshold_relrms", thr)
metric("rows_with_nn_below_threshold", int((nnd < thr).sum()))
sens = {}
for t_ in sorted({1e-9, 0.001, 0.0025, 0.005, 0.01, thr}):
    ncomp, lab_ = connected_components(Dxx < t_, directed=False)
    sizes = np.bincount(lab_)
    sens[f"{t_:.5f}"] = {"n_groups": int(ncomp), "largest": int(sizes.max()), "n_rows_in_groups_gt1": int(sizes[sizes > 1].sum()),
                         "groups_crossing_blocks": int(sum(1 for g in range(ncomp) if len(set(blk[lab_ == g])) > 1))}
R["near_dup_sensitivity_single_linkage"] = sens
ncomp, grp = connected_components(Dxx < thr, directed=False)
sizes = np.bincount(grp)
metric("near_dup_n_groups", ncomp); metric("near_dup_largest_group", sizes.max())
metric("near_dup_groups_size_gt1", int((sizes > 1).sum())); metric("near_dup_rows_in_groups_gt1", int(sizes[sizes > 1].sum()))
cross = [g for g in range(ncomp) if len(set(blk[grp == g])) > 1]
metric("near_dup_groups_crossing_blocks", len(cross))
R["near_dup_group_size_histogram"] = {int(s): int((sizes == s).sum()) for s in np.unique(sizes)}
# renumber groups: 0 .. by first row
order = {}
for g in grp:
    order.setdefault(g, len(order))
grp = np.array([order[g] for g in grp])
# DM spread inside near-duplicate groups
inside = [dm[grp == g].std(ddof=1) for g in np.unique(grp) if (grp == g).sum() > 1]
if inside:
    metric("near_dup_within_group_dm_sd_median", np.median(inside))

# ---------------------------------------------------------------- 5 other risks
progress(5)
pos = np.arange(N) % 50
rho = [spearmanr(pos[blk == b], dm[blk == b])[0] for b in range(1, 6)]
metric("dm_vs_within_block_position_spearman_min", np.nanmin(rho)); metric("dm_vs_within_block_position_spearman_max", np.nanmax(rho))
metric("dm_vs_row_index_spearman", spearmanr(np.arange(N), dm)[0])
metric("dm_vs_pixel_count_spearman", spearmanr([cmap[i]["n_pixels_mushroom"] for i in np.argsort(ci)], dm)[0])
z = (dm - np.array([dm[blk == b].mean() for b in blk])) / np.array([dm[blk == b].std(ddof=1) for b in blk])
metric("dm_within_block_abs_z_max", np.abs(z).max()); metric("dm_within_block_abs_z_gt3", int((np.abs(z) > 3).sum()))
pc = PCA(10, random_state=SEED).fit(snv); sc = pc.transform(snv)
t2 = ((sc ** 2) / pc.explained_variance_).sum(1)
metric("spectra_hotelling_t2_max", t2.max()); metric("spectra_hotelling_t2_rows_gt_p99_chi2_10", int((t2 > 23.21).sum()))

# ---------------------------------------------------------------- 6 write
progress(6)
with open(os.path.join(OUT, "mushroom_groups.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["row_id", "csv_id", "block", "near_dup_group", "dry_matter"])
    for i in range(N):
        w.writerow([i, ids[i], int(blk[i]), int(grp[i]), dm[i]])
with open(os.path.join(OUT, "mushroom_cube_map.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(cmap[0])); w.writeheader(); w.writerows(sorted(cmap, key=lambda r: r["csv_row"]))
np.savez_compressed(os.path.join(OUT, "masks.npz"), **masks)
pk = ["numpy", "scipy", "scikit-learn", "h5py", "pandas", "matplotlib"]
with open(os.path.join(OUT, "environment.txt"), "w") as fh:
    fh.write(f"python {platform.python_version()} ({sys.executable})\nplatform {platform.platform()}\nseed {SEED}\n")
    for p_ in pk:
        try:
            fh.write(f"{p_}=={metadata.version(p_)}\n")
        except metadata.PackageNotFoundError:
            pass
json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=str)
json.dump({k: v for k, v in R.items() if isinstance(v, float)}, open(os.path.join(RUN_DIR, "metrics.json"), "w"), indent=1)
progress(7)
print("done", flush=True)
