"""Faithful re-run of final_trial.ipynb Cell 1 (data/split) + Post-Review Cell 1 (Table 4B, cell id 1445bc3c)
+ Post-Review Cell 2 statistics (cell id b98b500f), using the team's own agentic_dmc package (imported read-only).

Patches (all recorded in AUDIT.md):
  P1  split lookup: split CSV keys are integers (1..250), dataset keys are 'M1'..'M250'; map 'M12' -> 12.
  P2  write metrics.json / OOF predictions / RUN_METRIC lines; set torch threads from $RUN_THREADS.
  P3  (environment, no code change) modeling.py picks CUDA if available, else CPU -> CPU here; the team ran on CUDA RTX 4090.
Options (NOT faithful; used only for spread / diagnostic runs, labelled as such):
  --cnn-seed S          seed passed to train_cnn1d (faithful = 42)
  --cv kfold|groupkfold_twin   (faithful = kfold)
"""
import os, sys, json, argparse, time
import numpy as np, pandas as pd

ROOT = os.path.expanduser("~/dmc-agent-labrun")
sys.path.insert(0, ROOT)
import torch
torch.set_num_threads(int(os.environ.get("RUN_THREADS", "4")))
from agentic_dmc.scientific_tools.preprocessing import PreprocessingTool
from agentic_dmc.scientific_tools.modeling import ModelingTool, set_seed
from sklearn.model_selection import KFold, GroupKFold
from scipy import stats
from scipy.sparse.csgraph import connected_components

ap = argparse.ArgumentParser()
ap.add_argument("--cnn-seed", type=int, default=42)
ap.add_argument("--cv", default="kfold")
ap.add_argument("--tag", default="faithful")
a = ap.parse_args()
RUN_DIR = os.environ.get("RUN_DIR", os.path.join(ROOT, "lab-review/audit/out"))
OUT = os.path.join(ROOT, "lab-review/audit/out"); os.makedirs(OUT, exist_ok=True)

# ---- Cell 1 (verbatim logic) ----
set_seed(42)
df = pd.read_csv(os.path.join(ROOT, "SpectroFood_dataset.csv"))
sp_raw = pd.read_csv(os.path.join(ROOT, "plsr_split_ks70_15_15.csv"))
# P1: team line `sp_df = pd.read_csv(split_path).set_index("Mush No").loc[df["Mush No"]].reset_index()` raises KeyError here
key = df["Mush No"].astype(str).str.replace("M", "", regex=False).astype(int)
sp_df = sp_raw.set_index("Mush No").loc[key].reset_index()
wave_cols = [c for c in df.columns if c not in ["Mush No", "Dry matter"]]
X_all = df[wave_cols].values.astype(np.float64)
y_all = df["Dry matter"].values.astype(np.float64)
cal_idx = np.where(sp_df["split"] == "cal")[0]
val_idx = np.where(sp_df["split"] == "val")[0]

# ---- Post-Review Cell 1 (verbatim logic) ----
def calc_metrics(y_true, y_pred):
    y_true = np.array(y_true, dtype=np.float64).ravel(); y_pred = np.array(y_pred, dtype=np.float64).ravel()
    ss_res = np.sum((y_true - y_pred) ** 2); ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2))); mae = float(np.mean(np.abs(y_true - y_pred)))
    sd_y = float(np.std(y_true, ddof=1)); rpd = float(sd_y / rmse) if rmse > 0 else 0.0
    return {"r2": r2, "rmse": rmse, "mae": mae, "rpd": rpd}

dev_mask = (sp_df["split"] != "test").values
y_dev = y_all[dev_mask]
pre_post = PreprocessingTool(method="snv_sg1")
pre_post.fit_transform(X_all[cal_idx])
X_dev_p = pre_post.transform(X_all[dev_mask])

if a.cv == "kfold":
    folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(X_dev_p))
else:  # diagnostic: keep r>0.9995 spectral "twin" groups (team's own threshold) on one side
    Xd = X_all[dev_mask]; C = np.corrcoef(Xd); np.fill_diagonal(C, 0)
    _, g = connected_components((C > 0.9995).astype(int), directed=False)
    folds = list(GroupKFold(n_splits=5).split(X_dev_p, y_dev, g))

post_models = ["PLSR", "SVR", "RandomForest", "CNN1D"]
post_cv_metrics = {m: {"r2": [], "rmse": [], "mae": [], "rpd": []} for m in post_models}
post_oof_preds = {m: np.zeros(len(y_dev)) for m in post_models}
cnn_epochs = []
t0 = time.time()
for fold, (tr_i, val_i) in enumerate(folds):
    y_true_f = y_dev[val_i]; X_val_f = X_dev_p[val_i]
    rs_f = np.random.RandomState(42 + fold); perm_f = rs_f.permutation(len(tr_i))
    n_sub = int(len(tr_i) * 0.2)
    fit_idx = tr_i[perm_f[:-n_sub]]; sub_val_idx = tr_i[perm_f[-n_sub:]]
    pls_f = ModelingTool.train_plsr(X_dev_p[fit_idx], y_dev[fit_idx], X_dev_p[sub_val_idx], y_dev[sub_val_idx])
    p = pls_f["model"].predict(X_val_f).ravel(); post_oof_preds["PLSR"][val_i] = p
    for k, v in calc_metrics(y_true_f, p).items(): post_cv_metrics["PLSR"][k].append(v)
    svr_f = ModelingTool.train_svr(X_dev_p[fit_idx], y_dev[fit_idx], X_dev_p[sub_val_idx], y_dev[sub_val_idx], seed=42)
    p = svr_f["model"].predict(X_val_f).ravel(); post_oof_preds["SVR"][val_i] = p
    for k, v in calc_metrics(y_true_f, p).items(): post_cv_metrics["SVR"][k].append(v)
    rf_f = ModelingTool.train_rf(X_dev_p[fit_idx], y_dev[fit_idx], X_dev_p[sub_val_idx], y_dev[sub_val_idx], n_estimators=50, seed=42)
    p = rf_f["model"].predict(X_val_f).ravel(); post_oof_preds["RandomForest"][val_i] = p
    for k, v in calc_metrics(y_true_f, p).items(): post_cv_metrics["RandomForest"][k].append(v)
    cnn_f = ModelingTool.train_cnn1d(X_dev_p[fit_idx], y_dev[fit_idx], X_dev_p[sub_val_idx], y_dev[sub_val_idx], epochs=40, patience=10, seed=a.cnn_seed)
    p = cnn_f["model"].predict(X_val_f).ravel(); post_oof_preds["CNN1D"][val_i] = p
    cnn_epochs.append(cnn_f["best_params"]["epochs_trained"])
    for k, v in calc_metrics(y_true_f, p).items(): post_cv_metrics["CNN1D"][k].append(v)
    print(f"RUN_PROGRESS {fold+1}/5 fold")
    print(f"RUN_METRIC fold_rmse_cnn={post_cv_metrics['CNN1D']['rmse'][-1]:.4f} fold_rmse_pls={post_cv_metrics['PLSR']['rmse'][-1]:.4f} fold_rmse_svr={post_cv_metrics['SVR']['rmse'][-1]:.4f} step={fold+1}")
    print(f"  fold {fold+1}: PLS LV={pls_f['best_params']} SVR={svr_f['best_params']} RF={rf_f['best_params']} CNN epochs={cnn_epochs[-1]}")

M = {}
for m in post_models:
    oof = calc_metrics(y_dev, post_oof_preds[m]); tag = m.lower()
    M[f"{tag}_mean_r2"] = float(np.mean(post_cv_metrics[m]["r2"])); M[f"{tag}_sd_r2"] = float(np.std(post_cv_metrics[m]["r2"]))
    M[f"{tag}_mean_rmse"] = float(np.mean(post_cv_metrics[m]["rmse"])); M[f"{tag}_sd_rmse"] = float(np.std(post_cv_metrics[m]["rmse"]))
    M[f"{tag}_mean_rpd"] = float(np.mean(post_cv_metrics[m]["rpd"]))
    M[f"{tag}_oof_r2"] = oof["r2"]; M[f"{tag}_oof_rmse"] = oof["rmse"]; M[f"{tag}_oof_rpd"] = oof["rpd"]
    for f, v in enumerate(post_cv_metrics[m]["rmse"]): M[f"{tag}_fold{f+1}_rmse"] = float(v)
    print(f"{m:13s} mean R2 {M[tag+'_mean_r2']:.4f} +/- {M[tag+'_sd_r2']:.4f} | mean RMSE {M[tag+'_mean_rmse']:.4f} | OOF R2 {oof['r2']:.4f} RMSE {oof['rmse']:.4f}")

# ---- Post-Review Cell 2 statistics (verbatim logic) ----
sq = {m: (y_dev - post_oof_preds[m]) ** 2 for m in post_models}
for m in ["PLSR", "SVR", "RandomForest"]:
    diff = sq[m] - sq["CNN1D"]
    t, pt = stats.ttest_rel(sq[m], sq["CNN1D"]); w, pw = stats.wilcoxon(sq[m], sq["CNN1D"])
    tag = m.lower()
    M[f"cnn_vs_{tag}_t"] = float(t); M[f"cnn_vs_{tag}_p_t"] = float(pt)
    M[f"cnn_vs_{tag}_W"] = float(w); M[f"cnn_vs_{tag}_p_w"] = float(pw)
    M[f"cnn_vs_{tag}_cohen_d"] = float(np.mean(diff) / np.std(diff, ddof=1))
    # extra (audit): paired t on the 5 fold RMSEs, the unit that is actually replicated
    tf, pf = stats.ttest_rel(post_cv_metrics[m]["rmse"], post_cv_metrics["CNN1D"]["rmse"])
    M[f"cnn_vs_{tag}_foldlevel_t"] = float(tf); M[f"cnn_vs_{tag}_foldlevel_p"] = float(pf)
    print(f"CNN vs {m}: t={t:.3f} p={pt:.4e} W={w:.1f} p={pw:.4e} d={M[f'cnn_vs_{tag}_cohen_d']:.3f} | fold-level t={tf:.3f} p={pf:.3f}")
M["cnn_mean_epochs_trained"] = float(np.mean(cnn_epochs)); M["wall_s"] = time.time() - t0
json.dump(M, open(os.path.join(RUN_DIR, "metrics.json"), "w"), indent=1)
pd.DataFrame({"Mush No": df["Mush No"].values[dev_mask], "y": y_dev, **{f"oof_{m}": post_oof_preds[m] for m in post_models}}).to_csv(
    os.path.join(OUT, f"table4b_oof_{a.tag}_{a.cv}_seed{a.cnn_seed}.csv"), index=False)
