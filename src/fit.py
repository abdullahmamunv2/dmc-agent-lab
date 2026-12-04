"""Nested cross-validation of one condition (PLAN §4, §7). Outer folds are scored once, here.

    .venv/bin/python -I src/fit.py --name C1-plsr-prep --method C1 --protocol lodo --features F0 --seed 0

Inner folds choose (configuration, path value) by the RMSE of the pooled inner predictions; the chosen
configuration is refitted on the whole outer training set and predicts the outer fold. Writes
outputs/fits/<name>__<protocol>__s<seed>.json (per fold: chosen config, inner score s and its SE, inner
per-fold RMSEs, test rows, predictions) and $RUN_DIR/metrics.json.
Flags for the Stage 1 implementation check: --quick (outer fold 0, 2 configurations), --permute
(dry matter shuffled within each day, seed 0), --inject-id (adds the row ID as a feature; must fail).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import argparse, json, time
import numpy as np
from models import make_model, n_path

CONFIG_OF = {"C1": "C1", "C7-PLSR": "C7-PLSR", "C7-SVR": "C7-SVR"}


def get_X(features):
    if features in ("none", "day"):
        return np.zeros((250, 1)), [("other", 0, 1)], None, None
    if features == "F0+day":
        features = "F0"
    pix = None
    if features == "F1+pixels":
        features = "F1"
        pix = np.load(os.path.join(C.FEATURES, "pixel_samples.npz"))["pixels"].astype(np.float64)
    f = C.load_features(features)
    return f["X"], f["blocks"], f["wl"], pix


def run(name, method, protocol, features, seed, quick=False, permute=False, inject_id=False, out_dir=None):
    t_start = time.time()
    g = C.load_groups()
    ids, y, _, _ = C.load_csv()
    assert np.allclose(y, g["dry_matter"])
    day, grp, rid = g["block"], g["near_dup_group"], g["row_id"]
    if permute:
        rng = np.random.default_rng(0)
        y = y.copy()
        for d in range(1, 6):
            ix = np.where(day == d)[0]
            y[ix] = y[rng.permutation(ix)]
    X, blocks, wl, pix = get_X(features)
    if inject_id:
        X = np.c_[X, rid.astype(float)]
        blocks = blocks + [("other", X.shape[1] - 1, X.shape[1])]
    C.assert_no_id_features(X, rid, day)
    cfgs = json.load(open(os.path.join(C.CONFIGS, f"{method}.json")))
    if method == "C6":
        cfgs = cfgs[:4]          # PLAN Changes, amendment 1 (compute): C6 gets 4 of its 20 configurations
    if quick:
        cfgs = cfgs[:2]
    fseed = seed if protocol == "within" else 0
    outer = C.read_outer(protocol, fseed)
    inner = C.read_inner(protocol, fseed)
    npth = n_path(method)
    b1 = None
    if method == "C8" and protocol == "lodo":
        b1 = json.load(open(os.path.join(out_dir or C.FITS, f"B1-day-classifier__lodo__s0.json")))
    folds_out = []
    oof = np.full(250, np.nan)
    ks = [0] if quick else sorted(set(outer))
    n_jobs = len(ks) * len(cfgs)
    done, fit_times = 0, []

    def info(rows):
        return {"day": day[rows], "group": grp[rows], "rows": rows, "pixels": None if pix is None else pix[rows]}

    for k in ks:
        tr, te = rid[outer != k], rid[outer == k]
        C.assert_split(tr, te, grp)
        ctx = {"blocks": blocks, "wl": wl, "protocol": protocol, "seed": seed,
               "b1_cfg": b1["folds"][k]["cfg"] if b1 else None}
        irows, ifold = inner[k]
        assert set(irows) == set(tr)
        pos = {r: i for i, r in enumerate(irows)}
        IP = np.full((len(cfgs), len(irows), npth), np.nan)
        for ci, cfg in enumerate(cfgs):
            for j in np.unique(ifold):
                a, b = irows[ifold != j], irows[ifold == j]
                C.assert_split(a, b, grp)
                t0 = time.time()
                m = make_model(method, cfg, ctx).fit(X[a], y[a], info(a))
                IP[ci, [pos[r] for r in b]] = m.predict(X[b], info(b))
                fit_times.append(time.time() - t0)
            done += 1
            C.progress(done, n_jobs, "config")
        yi = y[irows]
        err2 = (IP - yi[None, :, None]) ** 2
        pooled = np.sqrt(err2.mean(1))                                    # cfg x path
        uf = np.unique(ifold)
        perfold = np.stack([np.sqrt(err2[:, ifold == j].mean(1)) for j in uf], 1)   # cfg x fold x path
        ci, pi = np.unravel_index(int(np.argmin(pooled)), pooled.shape)
        s = float(pooled[ci, pi])
        se = float(perfold[ci, :, pi].std(ddof=1) / np.sqrt(len(uf)))

        def refit(c_i, p_i):
            m = make_model(method, cfgs[c_i], ctx).fit(X[tr], y[tr], info(tr))
            return m.predict(X[te], info(te))[:, p_i]

        pred = refit(ci, pi)
        oof[te] = pred
        rec = {"k": int(k), "cfg_index": int(ci), "path_index": int(pi), "cfg": cfgs[ci], "s": s, "se": se,
               "inner_fold_rmse": perfold[ci, :, pi].tolist(), "test_rows": te.tolist(), "pred": pred.tolist(),
               "outer_rmse": C.rmse(y[te], pred)}
        if method in ("C1", "C2a") and "prep" in cfgs[0]:
            rec["restricted"] = {}
            for fam in ("snv", "msc"):
                ok = np.array([c["prep"]["scatter"] == fam for c in cfgs])
                if ok.any():
                    pm = np.where(ok[:, None], pooled, np.inf)
                    c2, p2 = np.unravel_index(int(np.argmin(pm)), pm.shape)
                    rec["restricted"][fam] = {"cfg_index": int(c2), "path_index": int(p2), "s": float(pooled[c2, p2]),
                                              "pred": refit(c2, p2).tolist()}
        folds_out.append(rec)
        C.rmetric(step=int(k), inner_rmse=s, outer_rmse=rec["outer_rmse"])
    res = {"name": name, "method": method, "features": features, "protocol": protocol, "seed": seed,
           "n_configs": len(cfgs), "n_path": npth, "folds": folds_out, "oof": [None if np.isnan(v) else float(v) for v in oof],
           "y": y.tolist(), "seconds": time.time() - t_start, "mean_inner_fit_seconds": float(np.mean(fit_times)),
           "permuted": permute}
    out_dir = out_dir or C.FITS
    os.makedirs(out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(out_dir, f"{name}__{protocol}__s{seed}.json"), "w"))
    return res, y, day, outer


def summary(res, y, day, outer):
    """Ledger metrics: pooled and per-day RMSE; within-day: log MSE ratio vs the training-fold day mean."""
    oof = np.array([np.nan if v is None else v for v in res["oof"]])
    ok = ~np.isnan(oof)
    m = {"rmse": C.rmse(y[ok], oof[ok]), "seconds": res["seconds"], "mean_inner_fit_seconds": res["mean_inner_fit_seconds"]}
    for d in range(1, 6):
        s = ok & (day == d)
        if s.any():
            m[f"rmse_block{d}"] = C.rmse(y[s], oof[s])
    if res["protocol"] == "within" and ok.all():
        b2 = np.zeros(250)
        for k in set(outer):
            tr, te = outer != k, outer == k
            for d in range(1, 6):
                b2[te & (day == d)] = y[tr & (day == d)].mean()
        lr, r2 = [], []
        for d in range(1, 6):
            s = day == d
            mm, mb = np.mean((oof[s] - y[s]) ** 2), np.mean((b2[s] - y[s]) ** 2)
            lr.append(np.log(mm / mb))
            r2.append(1 - mm / mb)
            m[f"within_r2_block{d}"] = r2[-1]
        m["within_log_mse_ratio"] = float(np.mean(lr))
        m["within_r2_mean"] = float(np.mean(r2))
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for a in ("--name", "--method", "--protocol", "--features"):
        ap.add_argument(a, required=True)
    ap.add_argument("--seed", default="0", help="one seed, or several as 0,1,2 (run one after the other)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--permute", action="store_true")
    ap.add_argument("--inject-id", action="store_true")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seed.split(",")]
    allm = {}
    for i, s in enumerate(seeds):
        res, y, day, outer = run(a.name, a.method, a.protocol, a.features, s, a.quick, a.permute, a.inject_id)
        m = summary(res, y, day, outer)
        print(f"seed {s}:", json.dumps(m, indent=1), flush=True)
        if len(seeds) == 1:
            allm = m
        else:
            allm.update({f"{k}_seed{s}": v for k, v in m.items()})
            for k in ("rmse", "within_log_mse_ratio", "within_r2_mean"):
                if k in m:
                    allm.setdefault(k + "_list", []).append(m[k])
        C.rmetric(step=i, **{k: m[k] for k in ("rmse", "within_log_mse_ratio") if k in m})
    for k in [k for k in allm if k.endswith("_list")]:
        v = allm.pop(k)
        allm[k[:-5]] = float(np.mean(v))
        allm[k[:-5] + "_sd_over_seeds"] = float(np.std(v, ddof=1))
    C.write_run_files(allm)
