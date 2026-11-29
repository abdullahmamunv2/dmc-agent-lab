"""Holdout run, opened once (PROTOCOL.md §10): every candidate re-tuned by the Protocol A inner procedure
(3-fold grouped, 40 configs, seed 0) on the full development set, refit, scored once on the 50 holdout rows."""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(__file__))
from common import *

ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=None); a = ap.parse_args()
RUN_DIR = os.environ.get("RUN_DIR", ".")
marker = os.path.join(FROZEN, "holdout_opened.json")
if os.path.exists(marker):
    raise SystemExit("holdout already opened: " + open(marker).read())
sel = json.load(open(os.path.join(FROZEN, "selected.json")))
write_json(marker, {"run_id": os.environ.get("RUN_ID"), "opened": time.strftime("%Y-%m-%d %H:%M:%S"), "selected": sel})
nj = a.jobs or max(1, int(os.environ.get("RUN_THREADS", "1")))
d = load_frozen()
X, y, block, groups, ids = d["X"], d["y"], d["block"], d["groups"], d["ids"]
dev = np.where(~d["is_ho"])[0]; ho = np.where(d["is_ho"])[0]
check_split(dev, ho, groups)
B = SET["tests"]["bootstrap_resamples"]
W = cluster_weights(block[ho], groups[ho], B, 7)
M, chosen, preds = {}, {}, {}
for k, m in enumerate(POOL):
    p, cfg, inner, n = tune_predict(m, "A", 0, 0, X, y, block, groups, dev, ho, n_jobs=nj if m in ("rf", "gbm", "cnn1d", "svr", "krr") else 1)
    preds[m] = p; chosen[m] = dict(config=cfg, inner_rmse=inner, n_configs=n)
    for key, v in summarize(y[ho], p, block[ho]).items():
        M[f"{m}_{key}"] = v
    fr = block[ho] <= 3
    M[f"{m}_rmse_blocks123"] = rmse(y[ho][fr], p[fr]); M[f"{m}_rmse_blocks123_dm"] = 100 * M[f"{m}_rmse_blocks123"]
    bs = boot_rmse(y[ho], p, W)
    M[f"{m}_rmse_ci_lo"] = np.percentile(bs, 2.5); M[f"{m}_rmse_ci_hi"] = np.percentile(bs, 97.5); M[f"{m}_rmse_dm"] = 100 * M[f"{m}_rmse"]
    print(f"RUN_PROGRESS {k + 1}/{len(POOL)} model", flush=True)
    print(f"RUN_METRIC holdout_rmse_{m}={M[f'{m}_rmse']:.5f} step={k + 1}", flush=True)
orc = oracle_pred(y, block, dev, ho)
for key, v in summarize(y[ho], orc, block[ho]).items():
    M[f"oracle_{key}"] = v
for s in sorted({sel["select_A"], sel["select_B"]}):
    for o in POOL:
        if o == s:
            continue
        bs = boot_rmse(y[ho], preds[s], W) - boot_rmse(y[ho], preds[o], W)
        k = f"diff_{s}_vs_{o}"
        M[k] = M[f"{s}_rmse"] - M[f"{o}_rmse"]; M[f"{k}_ci_lo"] = np.percentile(bs, 2.5); M[f"{k}_ci_hi"] = np.percentile(bs, 97.5)
        M[f"{k}_p_onesided"] = (1 + np.sum(bs >= 0)) / (B + 1)
write_json(os.path.join(RUN_DIR, "metrics.json"), clean(M))
write_json(os.path.join(RUN_DIR, "chosen.json"), chosen)
write_json(os.path.join(RUN_DIR, "meta.json"), dict(kind="holdout", run_id=os.environ.get("RUN_ID"), selected=sel))
pd.DataFrame({"id": ids[ho], "block": block[ho], "group": groups[ho], "y": y[ho], "oracle": orc, **{m: preds[m] for m in POOL}}).to_csv(os.path.join(RUN_DIR, "holdout_predictions.csv"), index=False)
print(json.dumps(M, indent=1))
