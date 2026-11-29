"""One cross-validation run: --protocol A|B --method <POOL> --seed s  (PROTOCOL.md §4, §6, §7).
Also the smoke check (--smoke: 1 outer fold, 2 configs) and the ablation (--drop-outliers, seed 0 Protocol A).
Writes $RUN_DIR/metrics.json, oof.csv, chosen.json, meta.json (and curves.json for the CNN)."""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(__file__))
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--protocol", required=True, choices=["A", "B"])
ap.add_argument("--method", default=None)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--drop-outliers", action="store_true")
ap.add_argument("--from-selected", action="store_true", help="method = frozen/selected.json select_A")
ap.add_argument("--device", default=None)
ap.add_argument("--twin-r", type=float, default=None, help="sensitivity only: rebuild twin groups at this r (never feeds the selection)")
ap.add_argument("--jobs", type=int, default=None, help="worker processes (default $RUN_THREADS)")
a = ap.parse_args()
RUN_DIR = os.environ.get("RUN_DIR", ".")
method = json.load(open(os.path.join(FROZEN, "selected.json")))["select_A"] if a.from_selected else a.method
assert method in POOL
nthr = a.jobs or max(1, int(os.environ.get("RUN_THREADS", "1")))
device = a.device or "cpu"  # MPS aborts with NSException in this sandbox (smoke runs r20261128-054808-4ce0, r20261128-055017-7f51)
d = dev_set()
if a.twin_r is not None:
    from scipy.sparse.csgraph import connected_components
    _, X_all, _, _ = load_raw(); C = np.corrcoef(X_all); np.fill_diagonal(C, 0)
    _, g_all = connected_components((C > a.twin_r).astype(int), directed=False)
    is_ho = load_frozen()["is_ho"]
    assert len(np.intersect1d(g_all[is_ho], g_all[~is_ho])) == 0, "strict group crosses the holdout"
    d["groups"] = g_all[~is_ho]
    print(f"sensitivity twin groups r>{a.twin_r}: largest {np.bincount(d['groups']).max()} rows", flush=True)
t0 = time.time()
curves = {} if method == "cnn1d" else None
oof, chosen = run_cv(method, a.protocol, a.seed, d, n_jobs=nthr if method in ("rf", "gbm", "cnn1d", "krr", "svr") else 1,
                     device=device, smoke=a.smoke, train_exclude=OUTLIERS if a.drop_outliers else None,
                     n_configs=2 if a.smoke else None, curves=curves)
M = cv_metrics(oof, a.protocol) if not a.smoke else {"rmse": rmse(oof.y, oof.pred), "oracle_rmse": rmse(oof.y, oof.oracle) if a.protocol == "A" else float("nan")}
M["wall_s"] = time.time() - t0
M = clean(M)
write_json(os.path.join(RUN_DIR, "metrics.json"), M)
oof.to_csv(os.path.join(RUN_DIR, "oof.csv"), index=False)
write_json(os.path.join(RUN_DIR, "chosen.json"), chosen)
meta = dict(kind="sensitivity" if a.twin_r is not None else ("ablation" if a.drop_outliers else ("smoke" if a.smoke else "cv")), twin_r=a.twin_r, protocol=a.protocol, method=method,
            seed=a.seed, run_id=os.environ.get("RUN_ID"), device=device, threads=nthr, data_sha256=d["data_sha256"],
            n_dev=int(len(d["y"])), ids_fixed=True, dropped_from_training=OUTLIERS if a.drop_outliers else [])
write_json(os.path.join(RUN_DIR, "meta.json"), meta)
if curves:
    curves["fold_rmse"] = [[int(f), rmse(g.y, g.pred)] for f, g in oof.groupby("fold")]
    write_json(os.path.join(RUN_DIR, "curves.json"), curves)
print(f"RUN_METRIC rmse={M['rmse']:.5f}")
print(json.dumps(M, indent=1))
