"""Stage 0: split files (PLAN §4), configuration files (PLAN §7) and splits/SHA256SUMS.

    .venv/bin/python -I src/splits.py
Reads audit/mushroom_groups.csv only. Writes splits/*.csv, splits/heldout_lists.md, configs/<ID>.json.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import csv, json, glob
import numpy as np
from scipy.stats import loguniform
from sklearn.model_selection import StratifiedGroupKFold, ParameterSampler, ParameterGrid
from models import prep_space

BUDGET = 20


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def make_splits():
    os.makedirs(C.SPLITS, exist_ok=True)
    g = C.load_groups()
    day, grp, rid = g["block"], g["near_dup_group"], g["row_id"]
    # Protocol A
    outer = day - 1
    write_csv(os.path.join(C.SPLITS, "lodo_outer.csv"), ["row_id", "outer_fold"], [[r, outer[r]] for r in rid])
    inner_rows = []
    for k in range(5):
        tr = rid[outer != k]
        days = sorted(set(day[tr]))
        for r in tr:
            inner_rows.append([k, r, days.index(day[r])])
        C.assert_split(tr, rid[outer == k], grp)
    write_csv(os.path.join(C.SPLITS, "lodo_inner.csv"), ["outer_fold", "row_id", "inner_fold"], inner_rows)
    lines = ["# Held-out samples per outer fold", ""]
    lines += ["## Protocol A (leave-one-day-out)", ""]
    for k in range(5):
        lines.append(f"- outer fold {k} (block {k + 1}, {C.DAY_NAMES[k + 1]}): " + ", ".join(g["csv_id"][outer == k]))
    # Protocol B
    for s in (0, 1, 2):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s)
        of = np.full(250, -1)
        for k, (_, te) in enumerate(cv.split(np.zeros(250), day, grp)):
            of[te] = k
        assert (of >= 0).all()
        write_csv(os.path.join(C.SPLITS, f"within_outer_seed{s}.csv"), ["row_id", "outer_fold"], [[r, of[r]] for r in rid])
        rows = []
        lines += ["", f"## Protocol B (within-day), fold seed {s}", ""]
        for k in range(5):
            tr, te = rid[of != k], rid[of == k]
            C.assert_split(tr, te, grp)
            assert len(set(day[te])) == 5
            icv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=s)
            for j, (_, ite) in enumerate(icv.split(np.zeros(len(tr)), day[tr], grp[tr])):
                for r in tr[ite]:
                    rows.append([k, r, j])
            lines.append(f"- outer fold {k} ({len(te)} mushrooms): " + ", ".join(g["csv_id"][te]))
        rows.sort()
        write_csv(os.path.join(C.SPLITS, f"within_inner_seed{s}.csv"), ["outer_fold", "row_id", "inner_fold"], rows)
        for k in range(5):
            sub = [r for r in rows if r[0] == k]
            for j in range(4):
                C.assert_split(np.array([r[1] for r in sub if r[2] != j]), np.array([r[1] for r in sub if r[2] == j]), grp)
    open(os.path.join(C.SPLITS, "heldout_lists.md"), "w").write("\n".join(lines) + "\n")


def spaces():
    P = prep_space()
    lu = loguniform
    svr = {"prep": P, "C": lu(1e-2, 1e3), "epsilon": lu(1e-4, 1e-1), "kernel": ["linear"]}
    return {
        "B0": [{}], "B2": [{}], "B4": [{}],
        "B1": {"prep": P, "pca_k": [3, 5, 10, 20], "clf": ["lda", "logreg", "knn", "svc"],
               "logreg_C": lu(1e-2, 1e2), "knn_k": [3, 5, 9, 15], "svc_C": lu(1e-1, 1e3), "output": ["hard", "soft"]},
        "B3": [{"prep": {"scatter": "raw", "deriv": 0, "window": 0, "band_lo": 400}}],
        "C1": {"prep": P},
        "C2a": svr,
        "C2b": {"prep": P, "C": lu(1e-1, 1e3), "epsilon": lu(1e-4, 1e-1), "gamma": lu(1e-4, 1), "kernel": ["rbf"]},
        "C3a": {"prep": P, "pca_k": [5, 10, 20, 40], "kernel": ["rbf", "matern32", "matern52", "rq"]},
        "C3b": {"prep": P, "k": [20, 40, 80, 120], "dist": ["euclidean", "mahalanobis"]},
        "C4a": {"prep": P, "vip_threshold": [0.8, 1.0, 1.2]},
        "C4b": {"prep": P, "n_intervals": [10, 20, 25], "max_intervals": [1, 2, 3, 4]},
        "C4c": {"prep": P},
        "C5": {"prep": P, "pca": [False, True], "learning_rate": lu(0.01, 0.3), "max_leaf_nodes": [7, 15, 31],
               "min_samples_leaf": [5, 10, 20], "l2": [0.0, 1.0, 10.0], "max_iter": [100, 300, 600]},
        "C6": {"prep": P, "n_layers": [2, 3], "filters": [8, 16, 32], "kernel": [5, 9, 15], "dropout": [0.0, 0.2, 0.5],
               "weight_decay": lu(1e-5, 1e-2), "lr": lu(1e-4, 3e-3)},
        "C8": {"prep": P},
        "C7-PLSR": {"prep": P},
        "C7-SVR": svr,
    }


def plain(v):
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, (np.floating, float)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def make_configs():
    os.makedirs(C.CONFIGS, exist_ok=True)
    for mid, sp in spaces().items():
        if isinstance(sp, list):
            cfgs = sp
        elif all(isinstance(v, list) for v in sp.values()) and len(ParameterGrid(sp)) <= BUDGET:
            cfgs = list(ParameterGrid(sp))
        else:
            cfgs = list(ParameterSampler(sp, n_iter=BUDGET, random_state=0))
        cfgs = [plain(dict(sorted(c.items()))) for c in cfgs]
        json.dump(cfgs, open(os.path.join(C.CONFIGS, f"{mid}.json"), "w"), indent=1, sort_keys=True)
        print(mid, len(cfgs), "configurations")


def write_sums():
    files = sorted(glob.glob(os.path.join(C.SPLITS, "*.csv")) + glob.glob(os.path.join(C.SPLITS, "*.md"))
                   + glob.glob(os.path.join(C.CONFIGS, "*.json")))
    pix = os.path.join(C.FEATURES, "pixel_samples.npz")
    if os.path.exists(pix):
        files.append(pix)
    with open(os.path.join(C.SPLITS, "SHA256SUMS"), "w") as fh:
        for f in files:
            fh.write(f"{npz_content_sha256(f) if f.endswith('.npz') else C.sha256_file(f)}  {os.path.relpath(f, C.ROOT)}\n")


def npz_content_sha256(path):
    """SHA-256 of an .npz's arrays (names, dtypes, shapes, bytes); the zip container stores write times."""
    import hashlib
    h = hashlib.sha256()
    z = np.load(path)
    for k in sorted(z.files):
        a = np.ascontiguousarray(z[k])
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    make_splits()
    make_configs()
    write_sums()
    n = {os.path.basename(f): sum(1 for _ in open(f)) - 1 for f in sorted(glob.glob(os.path.join(C.SPLITS, "*.csv")))}
    print(json.dumps(n, indent=1))
    C.write_run_files({"n_split_files": len(n), "n_config_files": len(glob.glob(os.path.join(C.CONFIGS, "*.json")))})
