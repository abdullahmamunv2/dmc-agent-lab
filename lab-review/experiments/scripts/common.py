"""Shared code for the pre-registered mushroom-DMC comparison (lab-review/PROTOCOL.md).
Data loading, frozen groups/holdout, preprocessing, the shared random-search sampler, the nine
candidates, nested CV for Protocols A and B, metrics, cluster bootstrap. Team files are read only."""
import os, json, ast, hashlib
import numpy as np, pandas as pd
from scipy.signal import savgol_filter
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedGroupKFold

ROOT = os.path.expanduser("~/dmc-agent-labrun")
EXP = os.path.join(ROOT, "lab-review/experiments")
DATA = os.path.join(ROOT, "SpectroFood_dataset.csv")
FROZEN = os.path.join(EXP, "frozen")
SET = json.load(open(os.path.join(EXP, "protocol_settings.json")))
POOL = ["mean", "stage_clf", "ridge", "plsr", "krr", "svr", "rf", "gbm", "cnn1d"]
OUTLIERS = ["M3", "M47", "M132", "M169", "M170", "M240"]
SPECTRAL = SET["preprocessing"]["spectral"]
TARGET = SET["preprocessing"]["target"]
BLOCKS = [1, 2, 3, 4, 5]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_raw():
    df = pd.read_csv(DATA)
    wave = [c for c in df.columns if c not in ("Mush No", "Dry matter")]
    X = df[wave].values.astype(float)
    y = df["Dry matter"].values.astype(float)
    ids = np.asarray(df["Mush No"].astype(str).to_numpy(dtype=object))  # pandas 3 .values is not an ndarray
    idn = np.array([int(s[1:]) for s in ids])
    block = (idn - 1) // 50 + 1
    return ids, X, y, block


def load_frozen():
    """All 250 rows with frozen twin group and holdout flag; refuses to run on a different data file."""
    setup = json.load(open(os.path.join(FROZEN, "setup.json")))
    h = sha256(DATA)
    if h != setup["data_sha256"]:
        raise SystemExit(f"data hash {h} differs from frozen {setup['data_sha256']}: run invalid")
    ids, X, y, block = load_raw()
    tw = pd.read_csv(os.path.join(FROZEN, "twin_groups.csv"))
    assert (tw["Mush No"].values == ids).all()
    groups = tw["twin_group"].values.astype(int)
    ho = set(pd.read_csv(os.path.join(FROZEN, "holdout_ids.csv"))["Mush No"])
    is_ho = np.array([i in ho for i in ids])
    return dict(ids=ids, X=X, y=y, block=block, groups=groups, is_ho=is_ho, data_sha256=h)


def dev_set():
    d = load_frozen()
    m = ~d["is_ho"]
    return {k: (v[m] if isinstance(v, np.ndarray) else v) for k, v in d.items()}


# ---------------- preprocessing ----------------
def snv(X):
    s = X.std(1, keepdims=True); s[s == 0] = 1.0
    return (X - X.mean(1, keepdims=True)) / s


class Spec:
    def __init__(self, kind):
        assert kind in SPECTRAL, kind
        self.kind = kind

    def fit(self, X):
        if self.kind == "msc":
            self.ref = X.mean(0)
        return self

    def transform(self, X):
        k = self.kind
        if k == "raw":
            return X
        if k == "snv":
            return snv(X)
        if k == "msc":
            r = self.ref - self.ref.mean()
            xm = X.mean(1, keepdims=True)
            b = ((X - xm) @ r)[:, None] / (r @ r)
            a = xm - b * self.ref.mean()
            return (X - a) / b
        if k == "sg1_w11_p2_d1":
            return savgol_filter(X, 11, 2, deriv=1, axis=1)
        if k == "snv_sg1":
            return savgol_filter(snv(X), 11, 2, deriv=1, axis=1)
        if k == "sg2_w15_p2_d2":
            return savgol_filter(X, 15, 2, deriv=2, axis=1)
        raise ValueError(k)


# ---------------- shared sampler ----------------
def sample_configs(method, seed, outer_fold, n=None):
    """Same code for every candidate: default_rng(seed*1000 + outer_fold), joint space."""
    if method == "mean":
        return [{}]
    n = SET["search"]["n_configs"] if n is None else n
    rng = np.random.default_rng(seed * 1000 + outer_fold)
    sp = SET["spaces"][method]
    out = []
    for _ in range(n):
        c = {"spectral": SPECTRAL[int(rng.integers(len(SPECTRAL)))],
             "target": TARGET[int(rng.integers(len(TARGET)))]}
        for k, v in sp.items():
            if isinstance(v, dict):
                if "int" in v:
                    c[k] = int(rng.integers(v["int"][0], v["int"][1] + 1))
                elif "loguniform" in v:
                    lo, hi = v["loguniform"]; c[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
                elif "uniform" in v:
                    lo, hi = v["uniform"]; c[k] = float(rng.uniform(lo, hi))
            elif isinstance(v, list):
                c[k] = v[int(rng.integers(len(v)))]
            else:
                c[k] = v
        out.append(c)
    return out


# ---------------- CNN: the team's class, reused unchanged ----------------
_CNN = {}


def cnn_class():
    if "cls" not in _CNN:
        import torch, torch.nn as nn
        src = open(os.path.join(ROOT, "train_and_evaluate.py")).read()
        node = [n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "CNN1D"][0]
        ns = {"torch": torch, "nn": nn}
        exec(ast.get_source_segment(src, node), ns)
        _CNN["cls"] = ns["CNN1D"]
    return _CNN["cls"]


def fit_cnn(A, t, B, cfg, seed, device="cpu", curve=None):
    import torch, torch.nn as nn
    from sklearn.preprocessing import StandardScaler
    torch.set_num_threads(1)
    sc = StandardScaler().fit(A)
    A = sc.transform(A); B = sc.transform(B)
    mu = float(t.mean()); sd = float(t.std(ddof=1)) or 1.0
    torch.manual_seed(seed)
    model = cnn_class()(in_features=A.shape[1])
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = float(cfg["dropout"])
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    crit = nn.MSELoss()
    Xt = torch.tensor(A, dtype=torch.float32).unsqueeze(1).to(device)
    yt = torch.tensor((t - mu) / sd, dtype=torch.float32).unsqueeze(1).to(device)
    g = torch.Generator().manual_seed(seed)
    n, bs = len(A), int(cfg["batch"])
    for ep in range(int(cfg["epochs"])):
        model.train()
        perm = torch.randperm(n, generator=g).to(device)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:  # BatchNorm needs 2 rows in train mode
                continue
            opt.zero_grad()
            loss = crit(model(Xt[idx]), yt[idx])
            loss.backward(); opt.step()
            if curve is not None:
                tot += float(loss.detach()) * len(idx)
        if curve is not None:
            curve.append([ep + 1, tot / n])
    model.eval()
    with torch.no_grad():
        q = model(torch.tensor(B, dtype=torch.float32).unsqueeze(1).to(device)).cpu().numpy().ravel()
    return q * sd + mu


# ---------------- candidates ----------------
def fit_predict(method, cfg, Xtr, ytr, btr, Xte, seed, device="cpu", curve=None):
    if method == "mean":
        return np.clip(np.full(len(Xte), ytr.mean()), 0, 1)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    pre = Spec(cfg["spectral"]).fit(Xtr)
    A, B = pre.transform(Xtr), pre.transform(Xte)
    logt = cfg["target"] == "log"
    t = np.log(ytr) if logt else ytr
    if method == "stage_clf":
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression
        npc = int(min(cfg["n_pcs"], A.shape[0] - 1, A.shape[1]))
        clf = make_pipeline(StandardScaler(), PCA(npc), LogisticRegression(C=cfg["C"], max_iter=5000))
        clf.fit(A, btr)
        mu = np.array([t[btr == k].mean() for k in clf.classes_])
        q = clf.predict_proba(B) @ mu
    elif method == "ridge":
        from sklearn.linear_model import Ridge
        q = make_pipeline(StandardScaler(), Ridge(alpha=cfg["alpha"])).fit(A, t).predict(B)
    elif method == "plsr":
        from sklearn.cross_decomposition import PLSRegression
        nc = int(min(cfg["n_components"], A.shape[0] - 1, A.shape[1]))
        q = PLSRegression(n_components=nc, scale=False).fit(A, t).predict(B).ravel()
    elif method == "krr":
        from sklearn.kernel_ridge import KernelRidge
        q = make_pipeline(StandardScaler(), KernelRidge(kernel="rbf", alpha=cfg["alpha"], gamma=cfg["gamma"])).fit(A, t).predict(B)
    elif method == "svr":
        from sklearn.svm import SVR
        q = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=cfg["C"], epsilon=cfg["epsilon"], gamma=cfg["gamma"])).fit(A, t).predict(B)
    elif method == "rf":
        from sklearn.ensemble import RandomForestRegressor
        q = RandomForestRegressor(n_estimators=cfg["n_estimators"], max_features=cfg["max_features"],
                                  min_samples_leaf=cfg["min_samples_leaf"], max_depth=cfg["max_depth"],
                                  random_state=seed, n_jobs=1).fit(A, t).predict(B)
    elif method == "gbm":
        from sklearn.ensemble import HistGradientBoostingRegressor
        q = HistGradientBoostingRegressor(learning_rate=cfg["learning_rate"], max_iter=cfg["max_iter"],
                                          max_leaf_nodes=cfg["max_leaf_nodes"], min_samples_leaf=cfg["min_samples_leaf"],
                                          l2_regularization=cfg["l2_regularization"], early_stopping=False,
                                          random_state=seed).fit(A, t).predict(B)
    elif method == "cnn1d":
        q = fit_cnn(A, t, B, cfg, seed, device, curve)
    else:
        raise ValueError(method)
    p = np.exp(np.clip(q, -20, 5)) if logt else q
    return np.clip(np.nan_to_num(p, nan=float(ytr.mean())), 0, 1)


# ---------------- splits ----------------
def check_split(tr, te, groups):
    assert len(np.intersect1d(tr, te)) == 0, "test index in training index"
    assert len(np.intersect1d(groups[tr], groups[te])) == 0, "twin group crosses train/test"


def lobo(block, groups, idx):
    """Leave one block out on rows idx; training drops rows whose twin group has a member in the test block."""
    out = []
    for b in sorted(np.unique(block[idx])):
        te = idx[block[idx] == b]
        tr = idx[(block[idx] != b) & ~np.isin(groups[idx], groups[te])]
        out.append((int(b), tr, te))
    return out


def outer_splits(protocol, seed, block, groups):
    idx = np.arange(len(block))
    if protocol == "A":
        sk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        return [(k, idx[tr], idx[te]) for k, (tr, te) in enumerate(sk.split(np.zeros(len(idx)), block, groups))]
    return lobo(block, groups, idx)


def inner_splits(protocol, seed, block, groups, tr):
    if protocol == "A":
        sk = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        return [(tr[a], tr[b]) for a, b in sk.split(np.zeros(len(tr)), block[tr], groups[tr])]
    return [(a, b) for _, a, b in lobo(block, groups, tr)]


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def _inner_task(method, cfg, X, y, block, a, b, seed, device):
    return rmse(y[b], fit_predict(method, cfg, X[a], y[a], block[a], X[b], seed, device))


def tune_predict(method, protocol, seed, fold, X, y, block, groups, tr, te, n_jobs=1, device="cpu",
                 n_configs=None, curve=None):
    """Random search in the inner CV of the training part tr, refit best on tr, predict te."""
    cfgs = sample_configs(method, seed, fold, n_configs)
    inner = inner_splits(protocol, seed, block, groups, tr)
    for a, b in inner:
        check_split(a, b, groups)
    if len(cfgs) == 1:
        scores = [float("nan")]; best = 0
    else:
        tasks = [(ci, a, b) for ci in range(len(cfgs)) for a, b in inner]
        if n_jobs > 1:
            from joblib import Parallel, delayed
            res = Parallel(n_jobs=n_jobs)(delayed(_inner_task)(method, cfgs[ci], X, y, block, a, b, seed, device) for ci, a, b in tasks)
        else:
            res = [_inner_task(method, cfgs[ci], X, y, block, a, b, seed, device) for ci, a, b in tasks]
        res = np.array(res).reshape(len(cfgs), len(inner))
        scores = res.mean(1).tolist(); best = int(np.argmin(res.mean(1)))
    pred = fit_predict(method, cfgs[best], X[tr], y[tr], block[tr], X[te], seed, device, curve)
    return pred, cfgs[best], scores[best], len(cfgs)


def oracle_pred(y, block, tr, te):
    mu = {b: y[tr][block[tr] == b].mean() for b in np.unique(block[tr])}
    return np.array([mu.get(b, np.nan) for b in block[te]])


def run_cv(method, protocol, seed, d, n_jobs=1, device="cpu", smoke=False, train_exclude=None,
           n_configs=None, progress=True, curves=None):
    """Full nested CV on dev dict d. Returns oof DataFrame and chosen list."""
    X, y, block, groups, ids = d["X"], d["y"], d["block"], d["groups"], d["ids"]
    splits = outer_splits(protocol, seed, block, groups)
    if smoke:
        splits = splits[:1]
    rows, chosen = [], []
    for k, (fold, tr, te) in enumerate(splits):
        check_split(tr, te, groups)
        if train_exclude is not None:
            tr = tr[~np.isin(ids[tr], train_exclude)]
        cv = [] if curves is not None else None
        pred, cfg, inner, ncfg = tune_predict(method, protocol, seed, fold, X, y, block, groups, tr, te,
                                              n_jobs, device, n_configs, cv)
        if curves is not None and cv:
            curves[f"train_loss_fold{fold}"] = cv
        orc = oracle_pred(y, block, tr, te) if protocol == "A" else np.full(len(te), np.nan)
        for i, j in enumerate(te):
            rows.append(dict(id=ids[j], block=int(block[j]), group=int(groups[j]), fold=int(fold), seed=seed,
                             y=y[j], pred=pred[i], oracle=orc[i]))
        chosen.append(dict(fold=int(fold), n_train=int(len(tr)), n_test=int(len(te)), n_configs=ncfg,
                           inner_rmse=inner, config=cfg))
        fr = rmse(y[te], pred)
        if progress:
            print(f"RUN_PROGRESS {k + 1}/{len(splits)} fold", flush=True)
            print(f"RUN_METRIC fold_rmse={fr:.5f} step={k + 1}", flush=True)
            print(f"  fold {fold}: n_train={len(tr)} n_test={len(te)} inner={inner:.5f} cfg={cfg}", flush=True)
    return pd.DataFrame(rows), chosen


# ---------------- metrics ----------------
def pooled_within_sd(y, block):
    ss = sum(((y[block == b] - y[block == b].mean()) ** 2).sum() for b in np.unique(block))
    return float(np.sqrt(ss / (len(y) - len(np.unique(block)))))


def summarize(y, p, block, prefix=""):
    y, p, block = np.asarray(y, float), np.asarray(p, float), np.asarray(block)
    e = p - y
    M = {}
    r = rmse(y, p)
    M["rmse"] = r
    M["r2"] = float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))
    M["rpd"] = float(y.std(ddof=1) / r)
    M["bias"] = float(e.mean())
    M["slope"] = float(np.polyfit(y, p, 1)[0])
    ec = e.copy()
    for b in np.unique(block):
        ec[block == b] -= e[block == b].mean()
    M["rmse_within"] = float(np.sqrt(np.mean(ec ** 2)))
    M["rpd_within"] = pooled_within_sd(y, block) / M["rmse_within"] if len(np.unique(block)) < len(y) else float("nan")
    for b in np.unique(block):
        m = block == b
        M[f"rmse_block{b}"] = rmse(y[m], p[m])
        if m.sum() > 2 and np.std(p[m]) > 0:
            M[f"spearman_block{b}"] = float(spearmanr(y[m], p[m]).correlation)
    return {prefix + k: v for k, v in M.items()}


def cv_metrics(oof, protocol):
    M = summarize(oof.y, oof.pred, oof.block)
    for f, g in oof.groupby("fold"):
        M[f"rmse_fold_{f}"] = rmse(g.y, g.pred)
    if protocol == "A":
        M.update(summarize(oof.y, oof.oracle, oof.block, "oracle_"))
        fr = oof[oof.block <= 3]
        M["rmse_blocks123"] = rmse(fr.y, fr.pred)
    else:
        it = oof[oof.block.isin([2, 3, 4])]
        M.update(summarize(it.y, it.pred, it.block, "interior_"))
    return M


# ---------------- cluster bootstrap (twin groups within block) ----------------
def cluster_weights(block, groups, B, seed):
    """B x n row weights: resample (block, twin group) clusters with replacement within each block."""
    key = pd.Series([f"{b}_{g}" for b, g in zip(block, groups)])
    codes, uniq = pd.factorize(key)
    cblock = np.array([int(u.split("_")[0]) for u in uniq])
    rng = np.random.default_rng(seed)
    W = np.zeros((B, len(uniq)))
    for b in np.unique(cblock):
        cs = np.where(cblock == b)[0]
        draw = rng.integers(0, len(cs), size=(B, len(cs)))
        for j in range(len(cs)):
            np.add.at(W, (np.arange(B), cs[draw[:, j]]), 1)
    return W[:, codes]  # B x n


def boot_rmse(y, p, W):
    se = (np.asarray(p) - np.asarray(y)) ** 2
    return np.sqrt((W @ se) / W.sum(1))


def write_json(path, obj):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=conv)


def clean(M):
    return {k: float(v) for k, v in M.items() if v is not None and np.isfinite(v)}
