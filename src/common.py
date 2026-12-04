"""Shared code for the mushroom dry-matter study (written from scratch for this study).

Import this module FIRST in every entry script: it pins every numeric library to one thread
before numpy is imported, so results are bit-identical between runs on the same machine.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("PYTHONHASHSEED", "0")

import csv, json, hashlib, platform, sys, time
from importlib import metadata
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.abspath(os.environ.get("DATA_DIR", os.path.join(ROOT, "data")))
CSV_PATH = os.path.join(DATA_DIR, "SpectroFood_dataset.csv")
CUBE_DIR = os.path.join(DATA_DIR, "cubes")
SPLITS = os.path.join(ROOT, "splits")
CONFIGS = os.path.join(ROOT, "configs")
FEATURES = os.path.join(ROOT, "features")
OUTPUTS = os.path.join(ROOT, "outputs")
FITS = os.path.join(OUTPUTS, "fits")
RUN_DIR = os.environ.get("RUN_DIR")
N_DAYS = 5
DAY_NAMES = {1: "day 1", 2: "day 3", 3: "day 5", 4: "day 7", 5: "day 11"}   # block -> storage day (REVIEW.md)


# ------------------------------------------------------------------ provenance
def sha256_file(path, chunk=1 << 23):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def expected_checksums():
    """name -> (bytes, sha256, md5) from the committed checksums/inputs.csv."""
    out = {}
    with open(os.path.join(ROOT, "checksums", "inputs.csv")) as fh:
        for r in csv.DictReader(fh):
            out[os.path.basename(r["file"])] = (int(r["bytes"]), r["sha256"], r["md5"])
    return out


def data_path(name):
    return CSV_PATH if name.endswith(".csv") else os.path.join(CUBE_DIR, name)


_VERIFIED = set()


def verify_input(name, full=True):
    """Check size (always) and SHA-256 (full=True) of one input file against checksums/inputs.csv."""
    exp = expected_checksums()[name]
    p = data_path(name)
    if not os.path.exists(p):
        raise SystemExit(f"missing input {p}: run src/fetch_data.py first")
    size = os.path.getsize(p)
    if size != exp[0]:
        raise SystemExit(f"size mismatch for {name}: {size} != {exp[0]}")
    key = (name, size, os.path.getmtime(p))
    if full and key not in _VERIFIED:
        got = sha256_file(p)
        if got != exp[1]:
            raise SystemExit(f"SHA-256 mismatch for {name}: {got}")
        _VERIFIED.add(key)
    return p


def env_record():
    pk = {}
    for d in sorted(metadata.distributions(), key=lambda d: d.metadata["Name"].lower()):
        pk[d.metadata["Name"]] = d.version
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": pk,
            "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}}


def write_run_files(metrics, curves=None, extra_env=True):
    """Write metrics.json (+ curves.json, environment.json) into $RUN_DIR when run under the ledger."""
    if not RUN_DIR:
        return
    os.makedirs(RUN_DIR, exist_ok=True)
    clean = {k: float(v) for k, v in metrics.items() if v is not None and np.isfinite(v)}
    json.dump(clean, open(os.path.join(RUN_DIR, "metrics.json"), "w"), indent=1, sort_keys=True)
    if curves:
        json.dump(curves, open(os.path.join(RUN_DIR, "curves.json"), "w"))
    if extra_env:
        json.dump(env_record(), open(os.path.join(RUN_DIR, "environment.json"), "w"), indent=1)


def progress(i, n, unit="step"):
    print(f"RUN_PROGRESS {i}/{n} {unit}", flush=True)


def rmetric(step=0, **kv):
    print("RUN_METRIC " + " ".join(f"{k}={v:.6g}" for k, v in kv.items()) + f" step={step}", flush=True)


# ------------------------------------------------------------------ data
def _isnum(x):
    try:
        float(x)
        return True
    except ValueError:
        return False


def load_csv(verify=True):
    """Mushroom table of SpectroFood_dataset.csv -> ids (250,), dm (250,), X (250, 204), wl (204,)."""
    p = verify_input("SpectroFood_dataset.csv") if verify else CSV_PATH
    rows = list(csv.reader(open(p, encoding="utf-8-sig", newline="")))
    cur, sec = None, None
    for r in rows:
        cells = [c.strip() for c in r]
        while cells and cells[-1] == "":
            cells.pop()
        if not cells:
            if sec is not None:
                break
            cur = None
            continue
        if len(cells) > 3 and not _isnum(cells[0]) and not _isnum(cells[1]) and all(_isnum(c) for c in cells[2:]) \
                and float(cells[2]) > 300:
            cur = "mush" in cells[0].lower()
            if cur:
                sec = {"wl": np.array([float(c) for c in cells[2:]]), "rows": []}
            continue
        if cur and sec is not None:
            sec["rows"].append(cells)
    ids = np.array([c[0] for c in sec["rows"]])
    dm = np.array([float(c[1]) for c in sec["rows"]])
    X = np.array([[float(v) for v in c[2:]] for c in sec["rows"]])
    assert X.shape == (250, 204) and len(sec["wl"]) == 204, X.shape
    return ids, dm, X, sec["wl"]


def load_groups():
    """audit/mushroom_groups.csv -> dict of arrays (row_id, csv_id, block, near_dup_group, dry_matter)."""
    with open(os.path.join(ROOT, "audit", "mushroom_groups.csv")) as fh:
        rs = list(csv.DictReader(fh))
    g = {k: np.array([r[k] for r in rs]) for k in rs[0]}
    for k in ("row_id", "block", "near_dup_group"):
        g[k] = g[k].astype(int)
    g["dry_matter"] = g["dry_matter"].astype(float)
    assert (g["row_id"] == np.arange(250)).all()
    return g


def load_features(name):
    """F0 (CSV), F1, F1s, F3, size, pixels -> dict with 'X' and block layout ('spectral' column slices)."""
    ids, dm, X0, wl = load_csv()
    if name == "F0":
        return {"X": X0, "wl": wl, "blocks": [("spec", 0, 204)]}
    z = np.load(os.path.join(FEATURES, "cube_features.npz"))
    F1 = z["F1"]
    if name == "F1":
        return {"X": F1, "wl": wl, "blocks": [("spec", 0, 204)]}
    if name == "F1s":
        return {"X": np.c_[F1, z["log_area"]], "wl": wl, "blocks": [("spec", 0, 204), ("other", 204, 205)]}
    if name == "F3":
        parts = [F1, z["center"], z["ring"], z["pixdist"], z["texture"], z["shape"], z["glare"][:, None]]
        X = np.concatenate(parts, 1)
        b = [("spec", 0, 204), ("spec", 204, 408), ("spec", 408, 612), ("other", 612, X.shape[1])]
        return {"X": X, "wl": wl, "blocks": b}
    if name == "size":
        la = z["log_area"]
        return {"X": np.c_[la, la ** 2], "wl": None, "blocks": [("other", 0, 2)]}
    raise ValueError(name)


# ------------------------------------------------------------------ splits
def read_outer(protocol, seed):
    f = "lodo_outer.csv" if protocol == "lodo" else f"within_outer_seed{seed}.csv"
    with open(os.path.join(SPLITS, f)) as fh:
        rs = list(csv.DictReader(fh))
    fold = np.full(250, -1)
    for r in rs:
        fold[int(r["row_id"])] = int(r["outer_fold"])
    assert (fold >= 0).all()
    return fold


def read_inner(protocol, seed):
    """-> dict outer_fold -> (row_ids array, inner_fold array)."""
    f = "lodo_inner.csv" if protocol == "lodo" else f"within_inner_seed{seed}.csv"
    out = {}
    with open(os.path.join(SPLITS, f)) as fh:
        for r in csv.DictReader(fh):
            out.setdefault(int(r["outer_fold"]), []).append((int(r["row_id"]), int(r["inner_fold"])))
    return {k: (np.array([a for a, _ in v]), np.array([b for _, b in v])) for k, v in out.items()}


class LeakageError(AssertionError):
    pass


def assert_split(train, test, groups):
    """Fail the run if a near-duplicate group or a row is on both sides."""
    if len(np.intersect1d(train, test)):
        raise LeakageError("a test row is in the training indices")
    if len(np.intersect1d(groups[train], groups[test])):
        raise LeakageError("a near_dup_group is in both train and test")


def assert_no_id_features(X, row_ids, blocks_of_rows):
    """Reject any feature column that is (a monotone function of) the row ID or the block number."""
    from scipy.stats import spearmanr
    r = row_ids.astype(float)
    for j in range(X.shape[1]):
        c = X[:, j]
        if np.ptp(c) == 0:
            continue
        rho = spearmanr(c, r).statistic
        if abs(rho) > 0.999:
            raise LeakageError(f"feature column {j} encodes the row ID (Spearman {rho:.4f})")
        # constant inside every block and different between blocks = a block label
        if all(np.ptp(c[blocks_of_rows == b]) == 0 for b in np.unique(blocks_of_rows)):
            raise LeakageError(f"feature column {j} encodes the block")


# ------------------------------------------------------------------ metrics
def metrics(y, p):
    e = p - y
    n = len(y)
    bias = e.mean()
    sep = np.sqrt(((e - bias) ** 2).sum() / (n - 1)) if n > 1 else np.nan
    sst = ((y - y.mean()) ** 2).sum()
    return {"rmse": float(np.sqrt((e ** 2).mean())), "bias": float(bias), "sep": float(sep),
            "r2": float(1 - (e ** 2).sum() / sst) if sst > 0 else np.nan,
            "rpd": float(y.std(ddof=1) / sep) if n > 1 and sep > 0 else np.nan}


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))
