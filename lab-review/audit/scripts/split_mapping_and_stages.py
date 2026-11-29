"""(1) Which mapping of the split file's integer 'Mush No' onto dataset rows reproduces the split statistics printed
in final_trial.ipynb Cell 1 (cal 0.2666 +/- 0.2897, val 0.2711 +/- 0.2666, test 0.4116 +/- 0.3190; np.std ddof=0)?
(2) Drying-stage structure (ID blocks of 50) and stage-mean trivial references."""
import os, json
import numpy as np, pandas as pd
from sklearn.model_selection import KFold

ROOT = os.path.expanduser("~/dmc-agent-labrun")
RUN_DIR = os.environ.get("RUN_DIR", ".")
df = pd.read_csv(os.path.join(ROOT, "SpectroFood_dataset.csv"))
sp = pd.read_csv(os.path.join(ROOT, "plsr_split_ks70_15_15.csv"))
y = df["Dry matter"].values.astype(float)
ids = df["Mush No"].astype(str).values
idn = np.array([int(s[1:]) for s in ids])
M = {}
M["split_file_rows_in_id_order"] = int((sp["Mush No"].values == np.arange(1, 251)).all())
target = {"cal": (0.2666, 0.2897), "val": (0.2711, 0.2666), "test": (0.4116, 0.3190)}
maps = {
    "int_k_to_Mk": {k: k for k in range(1, 251)},
    "int_k_to_lexsorted_kth": {k: int(sorted(ids)[k - 1][1:]) for k in range(1, 251)},
    "int_k_to_y_sorted_kth": {k: int(ids[np.argsort(y)][k - 1][1:]) for k in range(1, 251)},
    "int_k_to_reverse": {k: 251 - k for k in range(1, 251)},
}
best = None
for name, mp in maps.items():
    lab = dict(zip(sp["Mush No"].map(mp), sp["split"]))
    split = np.array([lab[i] for i in idn])
    err = 0
    for s, (mu, sd) in target.items():
        m = split == s
        M[f"{name}_{s}_mean"] = float(y[m].mean()); M[f"{name}_{s}_sd0"] = float(y[m].std())
        err += abs(y[m].mean() - mu) + abs(y[m].std() - sd)
    M[f"{name}_abs_err_vs_notebook"] = float(err)
# (2) stages = ID blocks of 50
stage = (idn - 1) // 50 + 1
for s in range(1, 6):
    m = stage == s
    M[f"stage{s}_n"] = int(m.sum()); M[f"stage{s}_y_mean"] = float(y[m].mean()); M[f"stage{s}_y_sd"] = float(y[m].std(ddof=1))
    M[f"stage{s}_y_min"] = float(y[m].min()); M[f"stage{s}_y_max"] = float(y[m].max())
sst = np.sum((y - y.mean()) ** 2)
M["frac_var_between_stages_all250"] = float(sum((stage == s).sum() * (y[stage == s].mean() - y.mean()) ** 2 for s in range(1, 6)) / sst)
lab = dict(zip(sp["Mush No"], sp["split"])); split = np.array([lab[i] for i in idn])
for s in ["cal", "val", "test"]:
    for st in range(1, 6):
        M[f"n_{s}_stage{st}"] = int(((split == s) & (stage == st)).sum())
dev = split != "test"; yd, sd_ = y[dev], stage[dev]
p = np.zeros(len(yd))
for tr, va in KFold(5, shuffle=True, random_state=42).split(yd):
    for s in range(1, 6):
        mm = sd_[va] == s
        p[va[mm]] = yd[tr][sd_[tr] == s].mean()
M["ref_stage_mean_kfold_oof_r2"] = float(1 - np.sum((yd - p) ** 2) / np.sum((yd - yd.mean()) ** 2))
M["ref_stage_mean_kfold_oof_rmse"] = float(np.sqrt(np.mean((yd - p) ** 2)))
yt = y[split == "test"]; st_t = stage[split == "test"]
pt = np.array([yd[sd_ == s].mean() for s in st_t])
M["ref_stage_mean_holdout37_r2"] = float(1 - np.sum((yt - pt) ** 2) / np.sum((yt - yt.mean()) ** 2))
M["ref_stage_mean_holdout37_rmse"] = float(np.sqrt(np.mean((yt - pt) ** 2)))
json.dump(M, open(os.path.join(RUN_DIR, "metrics.json"), "w"), indent=1)
for k, v in M.items(): print(k, v)
