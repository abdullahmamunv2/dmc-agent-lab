"""Every baseline and candidate of PLAN.md §6, with one fit/predict contract (written from scratch).

model = make_model(method, cfg, ctx); model.fit(X, y, info); P = model.predict(X, info)
P has shape (n_test, n_path): one column per free "path" hyperparameter value (PLS latent variables,
CNN epoch checkpoints); methods without a path return one column.
info: dict with 'day' (block 1..5 of each row), 'group' (near_dup_group), 'rows' (row ids, only used for
leakage assertions), and 'pixels' for the CNN. Every learned transform is fitted inside fit() only.
"""
import warnings
import numpy as np
from scipy.signal import savgol_filter

MAX_LV = 20


# ------------------------------------------------------------------ preprocessing space P (PLAN §7)
def prep_space():
    out = []
    for band_lo in (400, 450):
        for sc in ("raw", "snv", "msc"):
            out.append({"scatter": sc, "deriv": 0, "window": 0, "band_lo": band_lo})
        for sc, d in (("raw", 1), ("raw", 2), ("snv", 1), ("msc", 1)):
            for w in (11, 15, 21):
                out.append({"scatter": sc, "deriv": d, "window": w, "band_lo": band_lo})
    return out          # 30 distinct preprocessing settings


def prep_name(p):
    s = {"raw": "", "snv": "SNV", "msc": "MSC"}[p["scatter"]]
    d = f"SG{p['deriv']}w{p['window']}" if p["deriv"] else ""
    return ("+".join([x for x in (s, d) if x]) or "raw") + f"@{p['band_lo']}"


class Featurizer:
    """Band crop -> SNV/MSC -> Savitzky-Golay on each spectral block; then centring or autoscaling.
    Non-spectral blocks are always autoscaled. MSC reference and scaling are learned in fit()."""

    def __init__(self, prep, blocks, wl, scale="center"):
        self.p, self.blocks, self.wl, self.scale = prep, blocks, wl, scale

    def _spec(self, S, fit):
        if self.wl is not None:
            S = S[:, self.wl >= self.p["band_lo"] - 1e-9]
        sc = self.p["scatter"]
        if sc == "snv":
            S = (S - S.mean(1, keepdims=True)) / np.maximum(S.std(1, keepdims=True), 1e-12)   # flat (clipped) pixels
        elif sc == "msc":
            if fit:
                self._ref.append(S.mean(0))
            ref = self._ref[self._bi]
            A = np.c_[np.ones(len(ref)), ref]
            coef = np.linalg.lstsq(A, S.T, rcond=None)[0]          # 2 x n
            S = (S - coef[0][:, None]) / coef[1][:, None]
        if self.p["deriv"]:
            S = savgol_filter(S, self.p["window"], 2, deriv=self.p["deriv"], axis=1)
        return S

    def _raw(self, X, fit):
        parts = []
        if fit:
            self._ref = []
        self._bi = 0
        for kind, a, b in self.blocks:
            if kind == "spec":
                parts.append(self._spec(X[:, a:b], fit))
                self._bi += 1
            else:
                parts.append(X[:, a:b])
        self._kinds = np.concatenate([np.full(p.shape[1], k == "spec") for p, (k, _, _) in zip(parts, self.blocks)])
        return np.concatenate(parts, 1)

    def fit_transform(self, X):
        Z = self._raw(X, True)
        self.mu = Z.mean(0)
        sd = Z.std(0)
        sd[sd < 1e-12] = 1.0
        if self.scale == "center":
            sd = np.where(self._kinds, 1.0, sd)        # spectral blocks centred, other blocks autoscaled
        self.sd = sd
        return (Z - self.mu) / self.sd

    def transform(self, X):
        return (self._raw(X, False) - self.mu) / self.sd


# ------------------------------------------------------------------ PLS1 (NIPALS), all LV counts at once
def pls_fit(X, y, A=MAX_LV):
    xm, ym = X.mean(0), y.mean()
    E, f = X - xm, y - ym
    n, p = X.shape
    A = max(1, min(A, n - 1, p))
    W, P, q, tt = [], [], [], []
    for _ in range(A):
        w = E.T @ f
        nw = np.linalg.norm(w)
        if nw < 1e-12:
            break
        w = w / nw
        t = E @ w
        t2 = t @ t
        pa = E.T @ t / t2
        qa = f @ t / t2
        E = E - np.outer(t, pa)
        f = f - qa * t
        W.append(w); P.append(pa); q.append(qa); tt.append(t2)
    W, P, q, tt = np.array(W).T, np.array(P).T, np.array(q), np.array(tt)
    R = W @ np.linalg.inv(P.T @ W)
    B = np.cumsum(R * q[None, :], axis=1)               # p x A: coefficients for 1..A latent variables
    return {"xm": xm, "ym": ym, "B": B, "W": W, "q": q, "tt": tt}


def pls_predict(m, X, n_path=MAX_LV):
    P = (X - m["xm"]) @ m["B"] + m["ym"]
    if P.shape[1] < n_path:                               # fewer LVs possible: repeat the last one
        P = np.c_[P, np.repeat(P[:, -1:], n_path - P.shape[1], 1)]
    return P[:, :n_path]


def vip(m):
    W, q, tt = m["W"], m["q"], m["tt"]
    ss = q ** 2 * tt
    Wn = W / np.linalg.norm(W, axis=0, keepdims=True)
    return np.sqrt(W.shape[0] * (Wn ** 2 @ ss) / ss.sum())


def internal_folds(info, seed, protocol):
    """Folds used inside a method (iPLS, CARS): by day under LODO, stratified-group under within-day."""
    day = info["day"]
    if protocol == "lodo":
        u = np.unique(day)
        return [np.where(day == d)[0] for d in u]
    from sklearn.model_selection import StratifiedGroupKFold
    cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    return [te for _, te in cv.split(np.zeros(len(day)), day, info["group"])]


def cv_rmse_pls(Z, y, folds, A=MAX_LV):
    pred = np.zeros((len(y), A))
    for te in folds:
        tr = np.setdiff1d(np.arange(len(y)), te)
        pred[te] = pls_predict(pls_fit(Z[tr], y[tr], A), Z[te], A)
    return np.sqrt(((pred - y[:, None]) ** 2).mean(0)).min()


# ------------------------------------------------------------------ models
class Base:
    n_path = 1

    def __init__(self, cfg, ctx):
        self.cfg, self.ctx = cfg, ctx

    def feat(self, scale):
        return Featurizer(self.cfg["prep"], self.ctx["blocks"], self.ctx["wl"], scale)


class B0(Base):
    def fit(self, X, y, info):
        self.m = y.mean()
        return self

    def predict(self, X, info):
        return np.full((len(X), 1), self.m)


class B2(Base):
    def fit(self, X, y, info):
        self.dm = {d: y[info["day"] == d].mean() for d in np.unique(info["day"])}
        return self

    def predict(self, X, info):
        return np.array([self.dm[d] for d in info["day"]])[:, None]


class B4(Base):
    def fit(self, X, y, info):
        from sklearn.linear_model import LinearRegression
        self.mu, self.sd = X.mean(0), X.std(0)
        self.m = LinearRegression().fit((X - self.mu) / self.sd, y)
        return self

    def predict(self, X, info):
        return self.m.predict((X - self.mu) / self.sd)[:, None]


def make_classifier(cfg):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    c = cfg["clf"]
    if c == "lda":
        return LinearDiscriminantAnalysis()
    if c == "logreg":
        return LogisticRegression(C=cfg["logreg_C"], max_iter=5000)
    if c == "knn":
        return KNeighborsClassifier(n_neighbors=cfg["knn_k"])
    return SVC(C=cfg["svc_C"], kernel="rbf", gamma="scale", probability=True, random_state=0)


class B1(Base):
    """Day classifier -> that day's training mean (hard) or the posterior-weighted mean (soft)."""

    def fit(self, X, y, info):
        from sklearn.decomposition import PCA
        self.f = self.feat("auto")
        Z = self.f.fit_transform(X)
        k = min(self.cfg["pca_k"], Z.shape[0] - 1, Z.shape[1])
        self.pca = PCA(n_components=k, svd_solver="full").fit(Z)
        T = self.pca.transform(Z)
        self.clf = make_classifier(self.cfg).fit(T, info["day"])
        self.days = self.clf.classes_
        self.dm = np.array([y[info["day"] == d].mean() for d in self.days])
        return self

    def posterior(self, X):
        T = self.pca.transform(self.f.transform(X))
        return self.clf.predict_proba(T)

    def predict(self, X, info):
        pr = self.posterior(X)
        if self.cfg["output"] == "hard":
            return self.dm[np.argmax(pr, 1)][:, None]
        return (pr @ self.dm)[:, None]


class PLSR(Base):
    n_path = MAX_LV

    def fit(self, X, y, info):
        self.f = self.feat("center")
        self.m = pls_fit(self.f.fit_transform(X), y)
        return self

    def predict(self, X, info):
        return pls_predict(self.m, self.f.transform(X))


class SVRm(Base):
    def fit(self, X, y, info):
        from sklearn.svm import SVR
        self.f = self.feat("auto")
        Z = self.f.fit_transform(X)
        if self.cfg.get("kernel", "linear") == "linear":
            # PLAN Changes, amendment 3: liblinear's dual coordinate descent for the same epsilon-insensitive
            # linear SVR (libsvm hit its 1e7-iteration cap and projected 6+ hours); seeded, deterministic.
            from sklearn.svm import LinearSVR
            self.m = LinearSVR(C=self.cfg["C"], epsilon=self.cfg["epsilon"], loss="epsilon_insensitive",
                               dual=True, tol=1e-4, max_iter=10000, random_state=0)
        else:
            self.m = SVR(kernel="rbf", C=self.cfg["C"], epsilon=self.cfg["epsilon"],
                         gamma=self.cfg["gamma"] / Z.shape[1], max_iter=10 ** 7)
        self.m.fit(Z, y)
        return self

    def predict(self, X, info):
        return self.m.predict(self.f.transform(X))[:, None]


class GPR(Base):
    def fit(self, X, y, info):
        from sklearn.decomposition import PCA
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic, WhiteKernel, ConstantKernel as C
        self.f = self.feat("auto")
        Z = self.f.fit_transform(X)
        k = min(self.cfg["pca_k"], Z.shape[0] - 1, Z.shape[1])
        self.pca = PCA(n_components=k, svd_solver="full").fit(Z)
        T = self.pca.transform(Z)
        self.ts = T.std(0).mean()
        T = T / self.ts
        base = {"rbf": RBF(1.0, (1e-2, 1e3)), "matern32": Matern(1.0, (1e-2, 1e3), nu=1.5),
                "matern52": Matern(1.0, (1e-2, 1e3), nu=2.5),
                "rq": RationalQuadratic(1.0, 1.0, (1e-2, 1e3), (1e-3, 1e3))}[self.cfg["kernel"]]
        kern = C(1.0, (1e-3, 1e3)) * base + WhiteKernel(0.1, (1e-6, 1e1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.m = GaussianProcessRegressor(kern, normalize_y=True, n_restarts_optimizer=3,
                                              random_state=0).fit(T, y)
        return self

    def predict(self, X, info):
        return self.m.predict(self.pca.transform(self.f.transform(X)) / self.ts)[:, None]


class LocalPLS(Base):
    n_path = 15

    def fit(self, X, y, info):
        from sklearn.decomposition import PCA
        self.f = self.feat("center")
        self.Z = self.f.fit_transform(X)
        self.y = y
        self.pca = PCA(n_components=min(10, len(y) - 1), svd_solver="full").fit(self.Z)
        self.T = self.pca.transform(self.Z)
        self.tsd = self.T.std(0) if self.cfg["dist"] == "mahalanobis" else np.ones(self.T.shape[1])
        return self

    def predict(self, X, info):
        Zt = self.f.transform(X)
        Tt = self.pca.transform(Zt) / self.tsd
        T = self.T / self.tsd
        k = min(self.cfg["k"], len(self.y))
        out = np.zeros((len(X), self.n_path))
        for i in range(len(X)):
            nn = np.argsort(((T - Tt[i]) ** 2).sum(1), kind="stable")[:k]
            m = pls_fit(self.Z[nn], self.y[nn], self.n_path)
            out[i] = pls_predict(m, Zt[i:i + 1], self.n_path)[0]
        return out


class VIPPLS(Base):
    n_path = MAX_LV

    def fit(self, X, y, info):
        self.f = self.feat("center")
        Z = self.f.fit_transform(X)
        v = vip(pls_fit(Z, y, 10))
        sel = np.where(v >= self.cfg["vip_threshold"])[0]
        if len(sel) < 2:
            sel = np.argsort(-v, kind="stable")[:2]
        self.sel = np.sort(sel)
        self.m = pls_fit(Z[:, self.sel], y)
        return self

    def predict(self, X, info):
        return pls_predict(self.m, self.f.transform(X)[:, self.sel])


class IPLS(Base):
    """Forward interval PLS; intervals chosen by the internal grouped CV of the training part."""
    n_path = MAX_LV

    def fit(self, X, y, info):
        self.f = self.feat("center")
        Z = self.f.fit_transform(X)
        ints = np.array_split(np.arange(Z.shape[1]), self.cfg["n_intervals"])
        folds = internal_folds(info, self.ctx["seed"], self.ctx["protocol"])
        chosen, best = [], np.inf
        for _ in range(self.cfg["max_intervals"]):
            scores = []
            for i in range(len(ints)):
                if i in chosen:
                    scores.append(np.inf)
                    continue
                cols = np.concatenate([ints[j] for j in chosen + [i]])
                scores.append(cv_rmse_pls(Z[:, cols], y, folds))
            i = int(np.argmin(scores))
            if scores[i] >= best:
                break
            best = scores[i]
            chosen.append(i)
        self.sel = np.sort(np.concatenate([ints[j] for j in chosen]))
        self.m = pls_fit(Z[:, self.sel], y)
        return self

    def predict(self, X, info):
        return pls_predict(self.m, self.f.transform(X)[:, self.sel])


class CARS(Base):
    """Competitive adaptive reweighted sampling (50 runs), variable set chosen by internal grouped CV."""
    n_path = MAX_LV

    def fit(self, X, y, info):
        rng = np.random.default_rng(self.ctx["seed"])
        self.f = self.feat("center")
        Z = self.f.fit_transform(X)
        n, p = Z.shape
        N = 50
        a = (p / 2) ** (1 / (N - 1))
        kk = np.log(p / 2) / (N - 1)
        folds = internal_folds(info, self.ctx["seed"], self.ctx["protocol"])
        cur = np.arange(p)
        best, best_set = np.inf, cur
        for i in range(1, N + 1):
            sub = rng.choice(n, int(round(0.8 * n)), replace=False)
            m = pls_fit(Z[sub][:, cur], y[sub], 10)
            w = np.abs(m["B"][:, -1])
            keep_n = max(2, int(round(p * a * np.exp(-kk * i))))
            keep_n = min(keep_n, len(cur))
            top = np.argsort(-w, kind="stable")[:keep_n]                 # exponentially decreasing function
            wt = w[top] / w[top].sum()
            drawn = np.unique(rng.choice(top, keep_n, replace=True, p=wt))  # adaptive reweighted sampling
            cur = np.sort(cur[drawn]) if len(drawn) >= 2 else np.sort(cur[top[:2]])
            s = cv_rmse_pls(Z[:, cur], y, folds)
            if s < best:
                best, best_set = s, cur.copy()
        self.sel = best_set
        self.m = pls_fit(Z[:, self.sel], y)
        return self

    def predict(self, X, info):
        return pls_predict(self.m, self.f.transform(X)[:, self.sel])


class HGB(Base):
    def fit(self, X, y, info):
        from sklearn.decomposition import PCA
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.f = self.feat("auto")
        Z = self.f.fit_transform(X)
        self.pca = PCA(n_components=min(20, len(y) - 1), svd_solver="full").fit(Z) if self.cfg["pca"] else None
        if self.pca is not None:
            Z = self.pca.transform(Z)
        self.m = HistGradientBoostingRegressor(
            learning_rate=self.cfg["learning_rate"], max_leaf_nodes=self.cfg["max_leaf_nodes"],
            min_samples_leaf=self.cfg["min_samples_leaf"], l2_regularization=self.cfg["l2"],
            max_iter=self.cfg["max_iter"], early_stopping=False, random_state=0).fit(Z, y)
        return self

    def predict(self, X, info):
        Z = self.f.transform(X)
        if self.pca is not None:
            Z = self.pca.transform(Z)
        return self.m.predict(Z)[:, None]


class C8(Base):
    """Day part (B1's soft day mean under LODO, the known day under within-day) + PLSR on day-centred data."""
    n_path = MAX_LV

    def fit(self, X, y, info):
        d = info["day"]
        self.days = np.unique(d)
        if self.ctx["protocol"] == "lodo":
            self.b1 = B1(self.ctx["b1_cfg"], self.ctx).fit(X, y, info)
            assert (self.b1.days == self.days).all()
        self.f = self.feat("center")
        Z = self.f.fit_transform(X)
        self.zd = np.array([Z[d == k].mean(0) for k in self.days])
        self.yd = np.array([y[d == k].mean() for k in self.days])
        idx = np.searchsorted(self.days, d)
        self.m = pls_fit(Z - self.zd[idx], y - self.yd[idx])
        return self

    def predict(self, X, info):
        Z = self.f.transform(X)
        if self.ctx["protocol"] == "lodo":
            pr = self.b1.posterior(X)                     # soft day mean
        else:
            pr = (info["day"][:, None] == self.days[None, :]).astype(float)   # known day
        return pls_predict(self.m, Z - pr @ self.zd) + (pr @ self.yd)[:, None]


class CNN(Base):
    """Small 1D-CNN trained on F1 + 25 pixel spectra per training mushroom; tested on F1."""
    # PLAN Changes 2026-11-29 (amendment 1, before any C6 score): epoch path 100 (not 300), 5 pixel spectra per
    # mushroom (the first 5 of the 25 saved), 4 configurations, Apple GPU (MPS) when present. CNN_EPOCHS: timing only.
    EPOCHS, EVERY = int(__import__("os").environ.get("CNN_EPOCHS", 100)), 25
    N_PIX = 5
    n_path = EPOCHS // EVERY

    def _net(self, L):
        import torch.nn as nn
        layers, cin = [], 1
        for _ in range(self.cfg["n_layers"]):
            layers += [nn.Conv1d(cin, self.cfg["filters"], self.cfg["kernel"], padding=self.cfg["kernel"] // 2),
                       nn.ReLU(), nn.MaxPool1d(2)]
            cin = self.cfg["filters"]
            L //= 2
        class Contig(nn.Module):                         # MPS linear fails on strided views (macOS 14)
            def forward(self, x):
                return x.contiguous()
        layers += [nn.Flatten(), Contig(), nn.Dropout(self.cfg["dropout"]), nn.Linear(cin * L, 1)]
        return nn.Sequential(*layers)

    def fit(self, X, y, info):
        self._X, self._y, self._pix = X, y, info["pixels"][:, :self.N_PIX]
        return self

    def predict(self, Xte, info):
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(self.ctx["seed"])
        dev = __import__("os").environ.get("CNN_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
        torch.use_deterministic_algorithms(True, warn_only=(dev != "cpu"))
        self.f = self.feat("auto")
        Ztr = self.f.fit_transform(self._X)
        P = self._pix                                     # n x 25 x bands
        Zp = self.f.transform(P.reshape(-1, P.shape[2]))
        Xall = np.r_[Ztr, Zp].astype(np.float32)
        yall = np.r_[self._y, np.repeat(self._y, P.shape[1])]
        ym, ys = self._y.mean(), self._y.std()
        yall = ((yall - ym) / ys).astype(np.float32)
        Zte = torch.tensor(self.f.transform(Xte).astype(np.float32))[:, None, :].to(dev)
        net = self._net(Xall.shape[1]).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=self.cfg["lr"], weight_decay=self.cfg["weight_decay"])
        Xt, Yt = torch.tensor(Xall)[:, None, :].to(dev), torch.tensor(yall).to(dev)
        g = torch.Generator().manual_seed(self.ctx["seed"])
        out = []
        for ep in range(1, self.EPOCHS + 1):
            net.train()
            perm = torch.randperm(len(Xt), generator=g)
            for b in range(0, len(Xt), 64):
                ib = perm[b:b + 64].to(dev)
                opt.zero_grad()
                loss = ((net(Xt[ib]).squeeze(1) - Yt[ib]) ** 2).mean()
                loss.backward()
                opt.step()
            if ep % self.EVERY == 0:
                net.eval()
                with torch.no_grad():
                    out.append(net(Zte).squeeze(1).cpu().numpy().astype(np.float64) * ys + ym)
        return np.array(out).T


METHODS = {"B0": B0, "B1": B1, "B2": B2, "B3": PLSR, "B4": B4, "C1": PLSR, "C2a": SVRm, "C2b": SVRm,
           "C3a": GPR, "C3b": LocalPLS, "C4a": VIPPLS, "C4b": IPLS, "C4c": CARS, "C5": HGB, "C6": CNN,
           "C7-PLSR": PLSR, "C7-SVR": SVRm, "C8": C8}


def make_model(method, cfg, ctx):
    return METHODS[method](cfg, ctx)


def n_path(method):
    return METHODS[method].n_path
