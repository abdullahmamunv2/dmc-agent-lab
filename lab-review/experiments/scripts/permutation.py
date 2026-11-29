"""Permutation test on the selected model (PROTOCOL.md §10, C5): full nested Protocol A pipeline, seed-0 partition,
statistic = pooled OOF RMSE; DMC shuffled within block (--scheme within_block) or globally (--scheme global)."""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(__file__))
from common import *

ap = argparse.ArgumentParser(); ap.add_argument("--scheme", required=True, choices=["within_block", "global"])
ap.add_argument("--jobs", type=int, default=None); a = ap.parse_args()
RUN_DIR = os.environ.get("RUN_DIR", ".")
method = json.load(open(os.path.join(FROZEN, "selected.json")))["select_A"]
P = SET["tests"]["permutations_if_cnn1d"] if method == "cnn1d" else SET["tests"]["permutations"]
nj = a.jobs or max(1, int(os.environ.get("RUN_THREADS", "1")))
d = dev_set(); t0 = time.time()

def one(k):
    dd = dict(d)
    if k >= 0:
        rng = np.random.default_rng(10_000 * (1 if a.scheme == "within_block" else 2) + k)
        y = d["y"].copy()
        if a.scheme == "within_block":
            for b in BLOCKS:
                ix = np.where(d["block"] == b)[0]; y[ix] = y[rng.permutation(ix)]
        else:
            y = y[rng.permutation(len(y))]
        dd["y"] = y
    oof, _ = run_cv(method, "A", 0, dd, n_jobs=1, progress=False)
    return rmse(oof.y, oof.pred)

obs = one(-1)
print(f"observed pooled RMSE {obs:.5f} ({method})", flush=True)
from joblib import Parallel, delayed
perm = []
chunk = max(nj, 10)
for s in range(0, P, chunk):
    ks = list(range(s, min(P, s + chunk)))
    perm += Parallel(n_jobs=nj)(delayed(one)(k) for k in ks) if nj > 1 else [one(k) for k in ks]
    print(f"RUN_PROGRESS {len(perm)}/{P} permutation", flush=True)
    print(f"RUN_METRIC perm_rmse_mean={np.mean(perm):.5f} step={len(perm)}", flush=True)
perm = np.array(perm)
M = {"rmse_observed": obs, "perm_rmse_mean": perm.mean(), "perm_rmse_min": perm.min(), "perm_rmse_max": perm.max(),
     "perm_rmse_sd": perm.std(ddof=1), "n_perm_le_observed": int(np.sum(perm <= obs)),
     "p_value": (1 + np.sum(perm <= obs)) / (1 + P), "p_floor": 1 / (1 + P), "wall_s": time.time() - t0}
write_json(os.path.join(RUN_DIR, "metrics.json"), clean(M))
write_json(os.path.join(RUN_DIR, "meta.json"), dict(kind="permutation", scheme=a.scheme, method=method, n_perm=P, run_id=os.environ.get("RUN_ID")))
pd.DataFrame({"perm": np.arange(P), "rmse": perm}).to_csv(os.path.join(RUN_DIR, "perm.csv"), index=False)
print(json.dumps(M, indent=1))
