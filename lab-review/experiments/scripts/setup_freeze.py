"""Setup run (PROTOCOL.md §3, §4, §11.1): hash data, twin groups (spectra only), 50-row holdout by whole twin groups."""
import os, sys, json
import numpy as np, pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, os.path.dirname(__file__))
from common import *

RUN_DIR = os.environ.get("RUN_DIR", ".")
os.makedirs(FROZEN, exist_ok=True)
for f in ["twin_groups.csv", "holdout_ids.csv", "setup.json"]:
    if os.path.exists(os.path.join(FROZEN, f)):
        raise SystemExit(f"frozen/{f} exists: setup runs once")
print("RUN_PROGRESS 0/3 step", flush=True)
ids, X, y, block = load_raw()
thr = SET["data"]["twin_r_threshold"]; per = SET["data"]["holdout_per_block"]; hseed = SET["data"]["holdout_seed"]
C = np.corrcoef(X); np.fill_diagonal(C, 0)
_, groups = connected_components((C > thr).astype(int), directed=False)
sizes = np.bincount(groups)
M = {}
M["n_rows"] = len(y)
M["n_twin_groups_total"] = int(len(sizes))
M["n_twin_groups_size_ge2"] = int((sizes >= 2).sum())
M["n_rows_in_twin_groups"] = int(sizes[sizes >= 2].sum())
M["largest_twin_group_size"] = int(sizes.max())
span = [g for g in np.unique(groups) if len(np.unique(block[groups == g])) > 1]
M["n_twin_groups_spanning_blocks"] = len(span)
M["n_rows_in_spanning_groups"] = int(np.isin(groups, span).sum())
for b in BLOCKS:
    M[f"largest_twin_group_rows_in_block{b}"] = int(max(np.sum((groups == g) & (block == b)) for g in np.unique(groups)))
print("RUN_PROGRESS 1/3 step", flush=True)

sk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=hseed)
_, te = next(sk.split(np.zeros(len(y)), block, groups))
ho = set(np.unique(groups[te]).tolist())
def counts(s):
    m = np.isin(groups, list(s)); return np.array([int(np.sum(m & (block == b))) for b in BLOCKS])
def cost(s):
    return int(np.abs(counts(s) - per).sum())
M["holdout_initial_fold_cost"] = cost(ho)
moves = 0
while True:
    cur = cost(ho); best = None
    for g in sorted(np.unique(groups).tolist()):
        cand = ho ^ {g}; c = cost(cand)
        key = (c, int(sizes[g]), g)
        if c < cur and (best is None or key < best[0]):
            best = (key, cand)
    if best is None:
        break
    ho = best[1]; moves += 1
M["holdout_adjust_moves"] = moves
cnt = counts(ho)
for b, c in zip(BLOCKS, cnt):
    M[f"holdout_n_block{b}"] = int(c)
is_ho = np.isin(groups, list(ho))
M["holdout_n_total"] = int(is_ho.sum()); M["dev_n_total"] = int((~is_ho).sum())
M["holdout_groups_crossing"] = int(len(np.intersect1d(groups[is_ho], groups[~is_ho])))
assert M["holdout_groups_crossing"] == 0
print("RUN_PROGRESS 2/3 step", flush=True)

pd.DataFrame({"Mush No": ids, "block": block, "twin_group": groups}).to_csv(os.path.join(FROZEN, "twin_groups.csv"), index=False)
hdf = pd.DataFrame({"Mush No": ids[is_ho], "block": block[is_ho], "twin_group": groups[is_ho]})
hp = os.path.join(FROZEN, "holdout_ids.csv"); hdf.to_csv(hp, index=False)
setup = {"data_file": DATA, "data_sha256": sha256(DATA), "twin_r_threshold": thr, "holdout_seed": hseed,
         "holdout_ids_sha256": sha256(hp), "twin_groups_sha256": sha256(os.path.join(FROZEN, "twin_groups.csv")),
         "holdout_rule": "fold 0 of StratifiedGroupKFold(5, shuffle, rs=holdout_seed), stratify=block, groups=twin; then greedy whole-group toggles minimising sum |count_b - 10| (ties: smaller group, lower id)",
         "spanning_twin_groups": [int(g) for g in span]}
write_json(os.path.join(FROZEN, "setup.json"), setup)
M["data_sha256_prefix_matches_audit"] = int(setup["data_sha256"].startswith("9b4606da"))
write_json(os.path.join(RUN_DIR, "metrics.json"), M)
print(json.dumps(M, indent=1)); print("sha256", setup["data_sha256"])
print("RUN_PROGRESS 3/3 step", flush=True)
