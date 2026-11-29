"""Faithful re-run of final_trial.ipynb Part I numeric cells, using the team's agentic_dmc package read-only:
  Cell 1 (data/split), Cell 2 [id cell_code_4] preprocessing table, Cell 4 [cell_code_6] PLSR/SVR/RF,
  Cell 5 [cell_code_7] live CNN (100 ep, patience 15, early stop on val), Cell 7 [cell_code_9] holdout-37 table,
  Cell 8B [cell_code_11] 5x3 nested CV, Post-Review Cell 3 [992919e9] Y-randomization.
Skipped: Cell 1B (needs data_mat/M160.mat, not in repo), LLM agent calls (Ollama; the selections they returned are
fixed here to the notebook's recorded outputs: 'snv_sg1' and 'CNN1D'), SHAP/spatial cells (not reported numbers here).
Patches: P1 split-ID lookup; P2 metrics.json/RUN_METRIC; P3 CPU instead of CUDA (no code change)."""
import os, sys, json, time, hashlib
import numpy as np, pandas as pd
ROOT = os.path.expanduser("~/dmc-agent-labrun")
sys.path.insert(0, ROOT)
import torch, torch.nn as nn
torch.set_num_threads(int(os.environ.get("RUN_THREADS", "4")))
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from agentic_dmc.scientific_tools.preprocessing import PreprocessingTool
from agentic_dmc.scientific_tools.modeling import ModelingTool, CNN1D, CNNWrapper, set_seed
from agentic_dmc.evaluation.metrics import compute_regression_metrics

RUN_DIR = os.environ.get("RUN_DIR", os.path.join(ROOT, "lab-review/audit/out"))
OUT = os.path.join(ROOT, "lab-review/audit/out"); os.makedirs(OUT, exist_ok=True)
M = {}
sha = {f: hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest() for f in ["SpectroFood_dataset.csv", "plsr_split_ks70_15_15.csv"]}
print("SHA256", sha)
json.dump(sha, open(os.path.join(OUT, "input_sha256.json"), "w"), indent=1)
NB_SHA = {"SpectroFood_dataset.csv": "a8627654cec4d2c97b5e4c93625af977489cd52accfcdb2904a6a6540b95c3cd",
          "plsr_split_ks70_15_15.csv": "9f019c5712be3bc92153cefcb6542792bac7f4b38996b77850c22c7fc99eb167"}
M["dataset_sha_matches_notebook"] = int(sha["SpectroFood_dataset.csv"] == NB_SHA["SpectroFood_dataset.csv"])
M["split_sha_matches_notebook"] = int(sha["plsr_split_ks70_15_15.csv"] == NB_SHA["plsr_split_ks70_15_15.csv"])

# ---- Cell 1
set_seed(42)
df = pd.read_csv(os.path.join(ROOT, "SpectroFood_dataset.csv"))
key = df["Mush No"].astype(str).str.replace("M", "", regex=False).astype(int)  # P1
sp_df = pd.read_csv(os.path.join(ROOT, "plsr_split_ks70_15_15.csv")).set_index("Mush No").loc[key].reset_index()
wave_cols = [c for c in df.columns if c not in ["Mush No", "Dry matter"]]
X_all = df[wave_cols].values.astype(np.float64); y_all = df["Dry matter"].values.astype(np.float64)
cal_idx = np.where(sp_df["split"] == "cal")[0]; val_idx = np.where(sp_df["split"] == "val")[0]; tst_idx = np.where(sp_df["split"] == "test")[0]
Xc_raw, yc = X_all[cal_idx], y_all[cal_idx]; Xv_raw, yv = X_all[val_idx], y_all[val_idx]; Xt_raw, yt = X_all[tst_idx], y_all[tst_idx]
M["cal_y_mean"] = float(yc.mean()); M["cal_y_sd0"] = float(yc.std()); M["val_y_mean"] = float(yv.mean()); M["val_y_sd0"] = float(yv.std())
M["test_y_mean"] = float(yt.mean()); M["test_y_sd0"] = float(yt.std())
print("RUN_PROGRESS 1/7 cell")

# ---- Cell 2: preprocessing table
for method in ["raw", "snv", "msc", "sg_smooth", "sg_deriv1", "snv_sg1", "msc_sg1"]:
    prep = PreprocessingTool(method=method); Xc_p = prep.fit_transform(Xc_raw); Xv_p = prep.transform(Xv_raw)
    r = ModelingTool.train_plsr(Xc_p, yc, Xv_p, yv, max_lv=10)
    M[f"prep_{method}_rmsecv"] = float(r["rmsecv"]); M[f"prep_{method}_rmsev"] = float(r["rmsev"]); M[f"prep_{method}_best_lv"] = int(r["best_params"]["n_components"])
    print(f"prep {method:10s} RMSECV {r['rmsecv']:.4f} RMSEV {r['rmsev']:.4f} LV {r['best_params']['n_components']}")
print("RUN_PROGRESS 2/7 cell")

# ---- Cell 3 outcome (LLM) fixed to recorded 'snv_sg1'
pre = PreprocessingTool(method="snv_sg1"); Xc = pre.fit_transform(Xc_raw); Xv = pre.transform(Xv_raw); Xt = pre.transform(Xt_raw)

# ---- Cell 4
model_results = {}
for name, fn in [("PLSR", lambda: ModelingTool.train_plsr(Xc, yc, Xv, yv, max_lv=10)),
                 ("SVR", lambda: ModelingTool.train_svr(Xc, yc, Xv, yv)),
                 ("RandomForest", lambda: ModelingTool.train_rf(Xc, yc, Xv, yv, n_estimators=100))]:
    r = fn(); model_results[name] = r
    M[f"{name.lower()}_rmsecv_cal"] = float(r["rmsecv"]); M[f"{name.lower()}_rmsev"] = float(r["rmsev"])
    print(name, r["best_params"], f"RMSECV {r['rmsecv']:.4f} RMSEV {r['rmsev']:.4f}")
print("RUN_PROGRESS 3/7 cell")

# ---- Cell 5: live CNN (verbatim loop)
set_seed(42); device = torch.device("cpu")  # P3
y_mean, y_std = float(np.mean(yc)), float(np.std(yc, ddof=1))
yc_s = (yc - y_mean) / y_std; yv_s = (yv - y_mean) / y_std
loader_tr = DataLoader(TensorDataset(torch.from_numpy(Xc).float().unsqueeze(1), torch.from_numpy(yc_s).float().unsqueeze(1)), batch_size=32, shuffle=True)
loader_va = DataLoader(TensorDataset(torch.from_numpy(Xv).float().unsqueeze(1), torch.from_numpy(yv_s).float().unsqueeze(1)), batch_size=32, shuffle=False)
cnn_model = CNN1D(in_bands=Xc.shape[1]).to(device)
optimizer = torch.optim.AdamW(cnn_model.parameters(), lr=1e-3, weight_decay=1e-4); criterion = nn.MSELoss()
epochs, patience, best_val_rmse, best_state, pc = 100, 15, float("inf"), None, 0
curve = []
for ep in range(epochs):
    cnn_model.train()
    for xb, yb in loader_tr:
        optimizer.zero_grad(); loss = criterion(cnn_model(xb), yb); loss.backward(); optimizer.step()
    cnn_model.eval()
    with torch.no_grad():
        pv_s = torch.cat([cnn_model(xb) for xb, _ in loader_va]).numpy().ravel()
    val_rmse = float(np.sqrt(np.mean((yv - (pv_s * y_std + y_mean)) ** 2)))
    curve.append([ep + 1, val_rmse]); print(f"RUN_METRIC cnn_val_rmse={val_rmse:.4f} step={ep+1}")
    if val_rmse < best_val_rmse:
        best_val_rmse = val_rmse; best_state = {k: v.clone() for k, v in cnn_model.state_dict().items()}; pc = 0
    else:
        pc += 1
    if pc >= patience: break
cnn_model.load_state_dict(best_state)
model_results["CNN1D"] = {"model": CNNWrapper(cnn_model, y_mean, y_std, device), "rmsecv": best_val_rmse, "rmsev": best_val_rmse}
M["cnn_epochs_run"] = len(curve); M["cnn_best_val_rmse_used_as_rmsecv"] = best_val_rmse
json.dump({"cnn_val_rmse": curve}, open(os.path.join(RUN_DIR, "curves.json"), "w"))
print("RUN_PROGRESS 4/7 cell")

# ---- Cell 7: holdout-37 table
for name, r in model_results.items():
    m = r["model"]
    for part, Xp_, yp_ in [("cal", Xc, yc), ("val", Xv, yv), ("test", Xt, yt)]:
        mm = compute_regression_metrics(yp_, m.predict(Xp_).ravel())
        for k in ["R2", "RMSE", "RPD", "MAE", "RPIQ"]:
            M[f"{name.lower()}_{part}_{k.lower()}"] = float(mm[k])
    print(f"{name:13s} test R2 {M[name.lower()+'_test_r2']:.4f} RMSE {M[name.lower()+'_test_rmse']:.4f}")
print("RUN_PROGRESS 5/7 cell")

# ---- Cell 8B: nested CV (verbatim logic)
dev_indices = np.concatenate([cal_idx, val_idx]); X_dev_raw = X_all[dev_indices]; y_dev = y_all[dev_indices]
sel, preds = [], np.zeros(len(y_dev))
for oi, (tr, va) in enumerate(KFold(n_splits=5, shuffle=True, random_state=42).split(X_dev_raw), start=1):
    Xtr_r, ytr = X_dev_raw[tr], y_dev[tr]; Xva_r, yva = X_dev_raw[va], y_dev[va]
    inner = KFold(n_splits=3, shuffle=True, random_state=100 + oi); scores = []
    for prep_name, mt in [("snv_sg1", "PLSR"), ("snv_sg1", "SVR"), ("snv_sg1", "CNN1D"), ("snv", "PLSR")]:
        rm = []
        for a_, b_ in inner.split(Xtr_r):
            pt_ = PreprocessingTool(method=prep_name); A = pt_.fit_transform(Xtr_r[a_]); B = pt_.transform(Xtr_r[b_])
            if mt == "PLSR": f = ModelingTool.train_plsr(A, ytr[a_], B, ytr[b_], max_lv=10, seed=42)
            elif mt == "SVR": f = ModelingTool.train_svr(A, ytr[a_], B, ytr[b_], seed=42)
            else: f = ModelingTool.train_cnn1d(A, ytr[a_], B, ytr[b_], epochs=40, patience=8, seed=42)
            rm.append(float(np.sqrt(np.mean((ytr[b_] - f["model"].predict(B).ravel()) ** 2))))
        scores.append((np.mean(rm), prep_name, mt))
    best = min(scores); op = PreprocessingTool(method=best[1]); A = op.fit_transform(Xtr_r); B = op.transform(Xva_r)
    if best[2] == "PLSR": f = ModelingTool.train_plsr(A, ytr, B, yva, max_lv=10, seed=42)
    elif best[2] == "SVR": f = ModelingTool.train_svr(A, ytr, B, yva, seed=42)
    else: f = ModelingTool.train_cnn1d(A, ytr, B, yva, epochs=70, patience=12, seed=42)  # early stopping on the OUTER test fold
    preds[va] = f["model"].predict(B).ravel(); sel.append(f"{best[1]}+{best[2]}")
    M[f"nested_fold{oi}_rmse"] = float(np.sqrt(np.mean((yva - preds[va]) ** 2)))
    print(f"nested fold {oi}: selected {sel[-1]} rmse {M[f'nested_fold{oi}_rmse']:.4f}")
M["nested_pooled_rmse"] = float(np.sqrt(np.mean((y_dev - preds) ** 2)))
M["nested_pooled_r2"] = float(1 - np.sum((y_dev - preds) ** 2) / np.sum((y_dev - y_dev.mean()) ** 2))
M["nested_n_folds_selected_svr"] = sum(s.endswith("SVR") for s in sel); M["nested_n_folds_selected_cnn"] = sum(s.endswith("CNN1D") for s in sel)
print("RUN_PROGRESS 6/7 cell")

# ---- Post-Review Cell 3: Y-randomization (verbatim logic)
rng = np.random.RandomState(42); perm = []
for i in range(100):
    ysh = rng.permutation(yc)
    p = ModelingTool.train_plsr(Xc_raw, ysh, Xv_raw, yv, max_lv=5)["model"].predict(Xt_raw).ravel()
    perm.append(r2_score(yt, p))
perm = np.array(perm)
M["yrand_mean_perm_r2"] = float(perm.mean()); M["yrand_sd_perm_r2"] = float(perm.std()); M["yrand_max_perm_r2"] = float(perm.max())
M["yrand_emp_p_vs_literal_0835"] = float((np.sum(perm >= 0.835) + 1) / 101)
# audit additions: the unpermuted score of the SAME pipeline, and the p-value against it
p0 = ModelingTool.train_plsr(Xc_raw, yc, Xv_raw, yv, max_lv=5)["model"].predict(Xt_raw).ravel()
M["yrand_unpermuted_same_pipeline_test_r2"] = float(r2_score(yt, p0))
M["yrand_emp_p_vs_unpermuted"] = float((np.sum(perm >= M["yrand_unpermuted_same_pipeline_test_r2"]) + 1) / 101)
M["yrand_min_possible_p_100perms"] = 1 / 101
print("RUN_PROGRESS 7/7 cell")
json.dump(M, open(os.path.join(RUN_DIR, "metrics.json"), "w"), indent=1)
for k, v in M.items(): print(k, v)
