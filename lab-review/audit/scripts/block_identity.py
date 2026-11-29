"""Are the 250 rows 50 mushrooms x 5 drying stages (blocks of 50 IDs)? Data-only tests:
(a) within-block position matching: after removing each block's mean spectrum (stage/session effect) and SNV,
    is row i of block b nearest to row i of block b+1 more often than chance (1/50)?
(b) within-block rank of DMC: does position i keep its DMC rank across blocks (Spearman of y by position)?
(c) the same with an optimal assignment (Hungarian) of block b to block b+1 rows: fraction matched to same position.
Writes $RUN_DIR/metrics.json."""
import os, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from scipy.optimize import linear_sum_assignment
ROOT = os.path.expanduser("~/dmc-agent-labrun")
RUN_DIR = os.environ.get("RUN_DIR", ".")
df = pd.read_csv(os.path.join(ROOT, "SpectroFood_dataset.csv"))
X = df.drop(columns=["Mush No", "Dry matter"]).values.astype(float); y = df["Dry matter"].values.astype(float)
idn = df["Mush No"].str[1:].astype(int).values
order = np.argsort(idn); X, y, idn = X[order], y[order], idn[order]
X = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)  # SNV
B = [X[k * 50:(k + 1) * 50] - X[k * 50:(k + 1) * 50].mean(0) for k in range(5)]
Yb = [y[k * 50:(k + 1) * 50] for k in range(5)]
M = {"chance_same_position": 1 / 50}
rng = np.random.RandomState(0)
for k in range(4):
    D = ((B[k][:, None, :] - B[k + 1][None, :, :]) ** 2).sum(-1)
    M[f"nn_same_pos_b{k+1}_b{k+2}"] = float(np.mean(D.argmin(1) == np.arange(50)))
    r, c = linear_sum_assignment(D); M[f"hungarian_same_pos_b{k+1}_b{k+2}"] = float(np.mean(c == r))
    M[f"spearman_y_by_pos_b{k+1}_b{k+2}"] = float(spearmanr(Yb[k], Yb[k + 1]).correlation)
    C = np.corrcoef(B[k], B[k + 1])[:50, 50:]
    diag = float(np.mean(np.diag(C))); off = float((C.sum() - np.trace(C)) / (50 * 49))
    M[f"mean_r_same_pos_b{k+1}_b{k+2}"] = diag; M[f"mean_r_other_pos_b{k+1}_b{k+2}"] = off
    # permutation p for the diagonal-correlation statistic
    null = [np.mean(C[np.arange(50), rng.permutation(50)]) for _ in range(2000)]
    M[f"perm_p_same_pos_r_b{k+1}_b{k+2}"] = float((np.sum(np.array(null) >= diag) + 1) / 2001)
M["mean_nn_same_pos_all"] = float(np.mean([M[f"nn_same_pos_b{k+1}_b{k+2}"] for k in range(4)]))
json.dump(M, open(os.path.join(RUN_DIR, "metrics.json"), "w"), indent=1)
for k, v in M.items(): print(k, round(v, 4))
