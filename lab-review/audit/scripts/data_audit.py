"""Data audit of SpectroFood_dataset.csv and plsr_split_ks70_15_15.csv (read-only on team files).
Writes $RUN_DIR/metrics.json and lab-review/audit/out/audit_details.json (+ csv tables)."""
import os, json, sys
import numpy as np, pandas as pd
from scipy.signal import savgol_filter
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import KFold, GroupKFold
from sklearn.decomposition import PCA

ROOT = os.path.expanduser("~/dmc-agent-labrun")
OUT = os.path.join(ROOT, "lab-review/audit/out"); os.makedirs(OUT, exist_ok=True)
RUN_DIR = os.environ.get("RUN_DIR", OUT)
M, D = {}, {}

def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))

print("RUN_PROGRESS 0/7 step")
df = pd.read_csv(os.path.join(ROOT, "SpectroFood_dataset.csv"))
sp = pd.read_csv(os.path.join(ROOT, "plsr_split_ks70_15_15.csv"))
D["columns_first5"] = list(df.columns[:5]); D["columns_last2"] = list(df.columns[-2:])
wave_cols = [c for c in df.columns if c not in ["Mush No", "Dry matter"]]
wl = np.array([float(c) for c in wave_cols])
X = df[wave_cols].values.astype(float); y = df["Dry matter"].values.astype(float)
ids = df["Mush No"].astype(str).values
M["n_rows"] = len(df); M["n_bands"] = len(wave_cols)
M["wl_min_nm"] = float(wl.min()); M["wl_max_nm"] = float(wl.max())
M["wl_step_mean_nm"] = float(np.diff(wl).mean())
M["n_missing_cells"] = int(df.isna().sum().sum())
M["n_unique_ids"] = int(pd.Series(ids).nunique())
num = pd.Series(ids).str.replace("M", "", regex=False)
D["id_all_M_prefix_int"] = bool(pd.Series(ids).str.fullmatch(r"M\d+").all())
idn = num.astype(int).values
M["id_num_min"] = int(idn.min()); M["id_num_max"] = int(idn.max())
D["id_in_order_1_to_250"] = bool((idn == np.arange(1, len(idn) + 1)).all())
M["refl_min"] = float(X.min()); M["refl_max"] = float(X.max())
M["n_cells_refl_gt1"] = int((X > 1).sum()); M["n_cells_refl_lt0"] = int((X < 0).sum())
M["n_const_bands"] = int((X.std(0) < 1e-9).sum())

# --- target
print("RUN_PROGRESS 1/7 step")
M["y_min"] = float(y.min()); M["y_max"] = float(y.max()); M["y_mean"] = float(y.mean())
M["y_sd"] = float(y.std(ddof=1)); M["y_median"] = float(np.median(y))
for q in [5, 25, 75, 95]:
    M[f"y_q{q}"] = float(np.percentile(y, q))
M["n_unique_y"] = int(len(np.unique(np.round(y, 9))))
vc = pd.Series(np.round(y, 9)).value_counts()
M["n_y_values_repeated"] = int((vc > 1).sum()); M["max_rows_sharing_y"] = int(vc.max())
hist, edges = np.histogram(y, bins=20)
D["y_hist_counts"] = hist.tolist(); D["y_hist_edges"] = np.round(edges, 4).tolist()
ys = np.sort(y); gaps = np.diff(ys); top = np.argsort(gaps)[::-1][:8]
D["y_largest_gaps"] = [{"between": [round(float(ys[i]), 4), round(float(ys[i + 1]), 4)], "gap": round(float(gaps[i]), 4)} for i in sorted(top)]
# 5 clusters from the 4 largest gaps (target-defined "stages", for structure only)
cut = np.sort(top[:4]); bounds = [ys[i] for i in cut]
stage = np.searchsorted(np.array(bounds), y, side="right")
D["target_cluster_sizes"] = np.bincount(stage).tolist()
D["target_cluster_ranges"] = [[round(float(y[stage == k].min()), 4), round(float(y[stage == k].max()), 4)] for k in range(stage.max() + 1)]
ssb = sum((stage == k).sum() * (y[stage == k].mean() - y.mean()) ** 2 for k in np.unique(stage))
M["frac_y_var_between_gap_clusters"] = float(ssb / np.sum((y - y.mean()) ** 2))
# ID-order structure: are blocks of IDs drying stages?
blk = (idn - 1) // 50
D["y_mean_by_id_block_of_50"] = [round(float(y[blk == b].mean()), 4) for b in range(5)]
D["y_range_by_id_block_of_50"] = [[round(float(y[blk == b].min()), 4), round(float(y[blk == b].max()), 4)] for b in range(5)]
ssb_b = sum((blk == k).sum() * (y[blk == k].mean() - y.mean()) ** 2 for k in range(5))
M["frac_y_var_between_id_blocks50"] = float(ssb_b / np.sum((y - y.mean()) ** 2))
M["spearman_id_vs_y"] = float(pd.Series(idn).corr(pd.Series(y), method="spearman"))
# adjacent ids: y difference between consecutive rows vs random pairs
M["mean_abs_dy_consecutive_ids"] = float(np.mean(np.abs(np.diff(y))))
rng = np.random.RandomState(0); pi = rng.permutation(len(y))
M["mean_abs_dy_random_pairs"] = float(np.mean(np.abs(y - y[pi])))

# --- duplicates / near-duplicates
print("RUN_PROGRESS 2/7 step")
M["n_exact_dup_spectra_rows"] = int(pd.DataFrame(X).duplicated().sum())
M["n_exact_dup_full_rows"] = int(df.drop(columns=["Mush No"]).duplicated().sum())
C = np.corrcoef(X); np.fill_diagonal(C, -1)
Dist = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)); np.fill_diagonal(Dist, np.inf)
iu = np.triu_indices(len(y), 1)
for thr in [0.999, 0.9995, 0.9999]:
    M[f"n_pairs_r_gt_{thr}"] = int((C[iu] > thr).sum())
    A = (C > thr).astype(int)
    ncomp, lab = connected_components(A, directed=False)
    sizes = np.bincount(lab)
    M[f"n_groups_size_ge2_r_gt_{thr}"] = int((sizes >= 2).sum())
    M[f"n_samples_in_groups_r_gt_{thr}"] = int(sizes[sizes >= 2].sum())
nn = Dist.argmin(1)
M["nn_raw_median_dist"] = float(np.median(Dist.min(1)))
M["frac_nn_is_adjacent_id"] = float(np.mean(np.abs(idn[nn] - idn) == 1))
M["nn_abs_dy_mean"] = float(np.mean(np.abs(y[nn] - y)))
M["frac_nn_same_y_1e-6"] = float(np.mean(np.abs(y[nn] - y) < 1e-6))
# replicate-like groups: same y AND high spectral similarity
same_y = np.abs(y[:, None] - y[None, :]) < 1e-9; np.fill_diagonal(same_y, False)
M["n_pairs_same_y"] = int(same_y[iu].sum())
if same_y[iu].sum() > 0:
    M["median_r_pairs_same_y"] = float(np.median(C[iu][same_y[iu]]))
M["median_r_all_pairs"] = float(np.median(C[iu]))
# groups used later: connected components at r>0.9995 (team's own "twin" threshold, notebook line 2609)
ncomp, twin = connected_components((C > 0.9995).astype(int), directed=False)
# alternative group: pairs of consecutive IDs (M1-M2, M3-M4, ...)
pair_id = (idn - 1) // 2
M["frac_consecutive_pair_ids_mutual_nn"] = float(np.mean(nn[pair_id * 2] == pair_id * 2 + 1)) if len(y) % 2 == 0 else -1
pd.DataFrame({"Mush No": ids, "y": y, "nn_id": ids[nn], "nn_r": C[np.arange(len(y)), nn], "nn_y": y[nn], "twin_group_r9995": twin, "target_cluster": stage}).to_csv(os.path.join(OUT, "audit_per_sample.csv"), index=False)

# --- outliers (PCA on snv_sg1, audit only)
print("RUN_PROGRESS 3/7 step")
Xs = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
Xp = savgol_filter(Xs, 11, 2, deriv=1, axis=1)
pca = PCA(n_components=5).fit(Xp); T = pca.transform(Xp)
t2 = np.sum(T ** 2 / pca.explained_variance_, 1)
Q = np.sum((Xp - pca.inverse_transform(T)) ** 2, 1)
M["pca5_expl_var"] = float(pca.explained_variance_ratio_.sum())
from scipy.stats import f as fdist
n, k = len(y), 5
t2_lim = k * (n - 1) * (n + 1) / (n * (n - k)) * fdist.ppf(0.99, k, n - k)
q_lim = np.percentile(Q, 99) if False else float(np.mean(Q) + 3 * np.std(Q))
M["n_T2_gt_99pct"] = int((t2 > t2_lim).sum()); M["n_Q_gt_mean3sd"] = int((Q > q_lim).sum())
D["T2_outlier_ids"] = ids[t2 > t2_lim].tolist(); D["Q_outlier_ids"] = ids[Q > q_lim].tolist()
z = (y - np.median(y)) / (1.4826 * np.median(np.abs(y - np.median(y))))
M["n_y_robust_z_gt_3_5"] = int((np.abs(z) > 3.5).sum())

# --- split file
print("RUN_PROGRESS 4/7 step")
D["split_file_id_dtype"] = str(sp["Mush No"].dtype)
D["split_file_ids_sample"] = sp["Mush No"].head(3).astype(str).tolist()
M["split_n_rows"] = len(sp)
key_ok = set(df["Mush No"]).issubset(set(sp["Mush No"]))
D["team_loc_lookup_would_work_as_is"] = bool(key_ok)
spm = sp.set_index("Mush No").loc[idn].reset_index()  # patched lookup: "M12" -> 12
split = spm["split"].values
for s in ["cal", "val", "test"]:
    m = split == s
    M[f"n_{s}"] = int(m.sum()); M[f"y_mean_{s}"] = float(y[m].mean()); M[f"y_sd_{s}"] = float(y[m].std(ddof=1))
    M[f"y_min_{s}"] = float(y[m].min()); M[f"y_max_{s}"] = float(y[m].max())
dev = split != "test"; M["n_dev_cal_plus_val"] = int(dev.sum())
# twin pairs crossing splits
def crossing(groups, part):
    tot = cr = 0
    for g in np.unique(groups):
        mem = np.where(groups == g)[0]
        if len(mem) < 2: continue
        tot += 1; cr += int(len(set(part[mem])) > 1)
    return tot, cr
tot, cr = crossing(twin, split); M["twin_groups_total"] = tot; M["twin_groups_crossing_cal_val_test"] = cr
tw_test = [g for g in np.unique(twin) if (twin == g).sum() > 1 and "test" in set(split[twin == g]) and len(set(split[twin == g])) > 1]
M["twin_groups_linking_test_to_dev"] = len(tw_test)
M["n_test_with_r9995_twin_in_dev"] = int(sum(1 for i in np.where(split == "test")[0] if np.any((C[i] > 0.9995) & dev)))
M["n_test_nn_in_dev_r_gt_9995"] = M["n_test_with_r9995_twin_in_dev"]
# team's KFold on dev (cell 23: dev_mask order)
di = np.where(dev)[0]; Xd, yd = X[di], y[di]
fold = np.zeros(len(di), int)
for f, (tr, va) in enumerate(KFold(5, shuffle=True, random_state=42).split(Xd)):
    fold[va] = f
tot, cr = crossing(twin[di], fold); M["dev_twin_groups"] = tot; M["dev_twin_groups_split_across_kfold_folds"] = cr
# fraction of dev samples whose r>0.9995 twin sits in another fold (i.e., in training when it is tested)
Cd = C[np.ix_(di, di)]
M["frac_dev_samples_with_twin_in_training_kfold"] = float(np.mean([np.any((Cd[i] > 0.9995) & (fold != fold[i])) for i in range(len(di))]))

# --- trivial references on dev (out of fold)
print("RUN_PROGRESS 5/7 step")
def oof(pred_fn, splitter, groups=None):
    p = np.zeros(len(yd))
    for tr, va in splitter.split(Xd, yd, groups):
        p[va] = pred_fn(tr, va)
    return p
mean_fn = lambda tr, va: np.full(len(va), yd[tr].mean())
def nn1(tr, va):
    Dd = np.sqrt(((Xd[va][:, None, :] - Xd[tr][None, :, :]) ** 2).sum(-1))
    return yd[tr][Dd.argmin(1)]
kf = KFold(5, shuffle=True, random_state=42)
p = oof(mean_fn, kf); M["ref_mean_kfold_oof_r2"] = r2(yd, p); M["ref_mean_kfold_oof_rmse"] = rmse(yd, p)
p = oof(nn1, kf); M["ref_1nn_raw_kfold_oof_r2"] = r2(yd, p); M["ref_1nn_raw_kfold_oof_rmse"] = rmse(yd, p)
gkf = GroupKFold(5)
p = oof(nn1, gkf, twin[di]); M["ref_1nn_raw_groupkfold_twin_oof_r2"] = r2(yd, p); M["ref_1nn_raw_groupkfold_twin_oof_rmse"] = rmse(yd, p)
# 1-NN with test on the 37 holdout trained on dev
Dt = np.sqrt(((X[split == "test"][:, None, :] - Xd[None, :, :]) ** 2).sum(-1))
pt = yd[Dt.argmin(1)]; M["ref_1nn_raw_holdout37_r2"] = r2(y[split == "test"], pt); M["ref_1nn_raw_holdout37_rmse"] = rmse(y[split == "test"], pt)

# --- Kennard-Stone reconstruction of the split
print("RUN_PROGRESS 6/7 step")
def ks(Z, n_sel):
    Dz = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    i, j = np.unravel_index(np.argmax(Dz), Dz.shape); sel = [i, j]
    mind = np.minimum(Dz[i], Dz[j])
    while len(sel) < n_sel:
        mind[sel] = -1; k_ = int(np.argmax(mind)); sel.append(k_); mind = np.minimum(mind, Dz[k_])
    return np.array(sel)
for name, Z in [("raw", X), ("snv_sg1", Xp), ("y", y[:, None]), ("raw_y", np.c_[X / X.std(), y / y.std()])]:
    sel = ks(Z, 175)
    cal_true = set(np.where(split == "cal")[0])
    M[f"ks_{name}_cal175_overlap"] = int(len(cal_true & set(sel.tolist())))
    rest = np.setdiff1d(np.arange(len(y)), sel)
    val_sel = rest[ks(Z[rest], 38)]
    M[f"ks_{name}_val38_overlap"] = int(len(set(np.where(split == "val")[0]) & set(val_sel.tolist())))
print("RUN_PROGRESS 7/7 step")
json.dump(M, open(os.path.join(RUN_DIR, "metrics.json"), "w"), indent=1)
json.dump({"metrics": M, "details": D}, open(os.path.join(OUT, "audit_details.json"), "w"), indent=1)
for k_, v in M.items():
    print(k_, v)
print(json.dumps(D, indent=1))
