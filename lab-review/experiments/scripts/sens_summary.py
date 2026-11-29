"""Declared sensitivity (Lumi, 28 Nov): Protocol A with twin groups at the stricter four-nines r, all 9 candidates.
Reported separately; never feeds the selection. Corrected repeated-CV interval with J = 5 x n_seeds folds."""
import os, sys, glob, json
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from scipy.stats import t as tdist
RUN_DIR = os.environ.get("RUN_DIR", "."); OUT = os.path.join(EXP, "out")
BASE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(EXP, "runs")
runs = {}
for mp in sorted(glob.glob(os.path.join(BASE, "*", "meta.json"))):
    m = json.load(open(mp)); dr = os.path.dirname(mp)
    if m.get("kind") == "sensitivity" and os.path.exists(os.path.join(dr, "metrics.json")):
        runs[(m["method"], m["seed"])] = (m["run_id"], json.load(open(os.path.join(dr, "metrics.json"))))
seeds = sorted({s for _, s in runs})
P = [m for m in POOL if all((m, s) in runs for s in seeds)]
M = {"n_seeds": len(seeds), "n_candidates": len(P)}
r = {m: np.array([runs[(m, s)][1][f"rmse_fold_{k}"] for s in seeds for k in range(5)]) for m in P}
J = len(seeds) * 5; ratio = SET["tests"]["corrected_cv_ratio_test_over_train"]; tc = tdist.ppf(0.975, J - 1)
L = [f"| Model | mean fold RMSE | 95% interval | pooled RMSE per seed (min-max) | RMSE days 1-3 | rho day 4 |", "|---|---|---|---|---|---|"]
for m in P:
    v = r[m]; h = tc * np.sqrt((1 / J + ratio) * np.var(v, ddof=1))
    M[f"S_{m}_rmse_mean"] = v.mean(); M[f"S_{m}_ci_lo"] = v.mean() - h; M[f"S_{m}_ci_hi"] = v.mean() + h
    pooled = [runs[(m, s)][1]["rmse"] for s in seeds]
    M[f"S_{m}_pooled_min"] = min(pooled); M[f"S_{m}_pooled_max"] = max(pooled)
    M[f"S_{m}_rmse_blocks123"] = float(np.mean([runs[(m, s)][1]["rmse_blocks123"] for s in seeds]))
    M[f"S_{m}_spearman_block4"] = float(np.mean([runs[(m, s)][1].get("spearman_block4", np.nan) for s in seeds]))
    L.append(f"| {m} | {v.mean():.4f} | {M[f'S_{m}_ci_lo']:.4f} to {M[f'S_{m}_ci_hi']:.4f} | {min(pooled):.4f}-{max(pooled):.4f} | {M[f'S_{m}_rmse_blocks123']:.4f} | {M[f'S_{m}_spearman_block4']:.4f} |")
M["S_oracle_rmse"] = float(np.mean([runs[("mean", s)][1]["oracle_rmse"] for s in seeds]))
mbar = {m: r[m].mean() for m in P}; b = min(P, key=lambda m: mbar[m])
se = lambda m: 0.0 if m == b else float(np.sqrt((1 / J + ratio) * np.var(r[m] - r[b], ddof=1)))
el = [m for m in P if mbar[m] - mbar[b] <= se(m)]
M["S_rule_pick_index"] = POOL.index(el[0]); M["S_best_index"] = POOL.index(b)
if "cnn1d" in P:
    for o in ["ridge", "plsr", "krr", "svr", "rf", "gbm"]:
        dd = r["cnn1d"] - r[o]; tt = dd.mean() / np.sqrt((1 / J + ratio) * np.var(dd, ddof=1))
        M[f"S_cnn1d_vs_{o}_diff"] = dd.mean(); M[f"S_cnn1d_vs_{o}_p_onesided"] = float(tdist.cdf(tt, J - 1))
L.append(f"\nRule (descriptive only): best mean = {b}; simplest within one corrected SE = {el[0]}; eligible = {el}; seeds = {seeds}")
open(os.path.join(OUT, "sensitivity_four_nines.md"), "w").write("\n".join(L) + "\n")
write_json(os.path.join(OUT, "sensitivity_four_nines.json"), {"run_ids": {f"{m}-s{s}": runs[(m, s)][0] for (m, s) in runs}, "metrics": M, "eligible": el})
write_json(os.path.join(RUN_DIR, "metrics.json"), clean(M)); print("\n".join(L))
