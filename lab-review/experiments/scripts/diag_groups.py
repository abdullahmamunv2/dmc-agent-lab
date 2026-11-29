"""Diagnostic (not a study result): fold sizes the frozen twin groups give under Protocols A and B."""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from scipy.sparse.csgraph import connected_components
RUN_DIR = os.environ.get("RUN_DIR", ".")
d = dev_set(); M = {}
g, b = d["groups"], d["block"]
sizes = pd.Series(g).value_counts()
big = sizes.index[0]
M["dev_largest_group_size"] = int(sizes.iloc[0])
for k in BLOCKS:
    M[f"dev_largest_group_rows_block{k}"] = int(np.sum((g == big) & (b == k)))
    M[f"dev_n_block{k}"] = int(np.sum(b == k))
for s in range(5):
    sp = outer_splits("A", s, b, g)
    te = [len(x[2]) for x in sp]
    M[f"A_seed{s}_test_min"] = min(te); M[f"A_seed{s}_test_max"] = max(te)
for fold, tr, te in outer_splits("B", 0, b, g):
    M[f"B_block{fold}_n_train"] = len(tr); M[f"B_block{fold}_n_test"] = len(te)
# alternatives (for the decision only)
ids, X, y, blk = load_raw()
C = np.corrcoef(X); np.fill_diagonal(C, 0)
for thr in [0.9995, 0.9999]:
    _, lab = connected_components((C > thr).astype(int), directed=False)
    M[f"thr{thr}_largest"] = int(np.bincount(lab).max())
    M[f"thr{thr}_n_spanning"] = int(sum(len(np.unique(blk[lab == q])) > 1 for q in np.unique(lab)))
write_json(os.path.join(RUN_DIR, "metrics.json"), M); print(json.dumps(M, indent=1))
