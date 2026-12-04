"""Scientific Critic's own runs (29 Nov 2026). Reuses the study's src/ (common, models, fit.get_X); never
writes into outputs/. Every result goes to $RUN_DIR/metrics.json and critic/out/<test>.json.

    .venv/bin/python -I critic/critic.py <test> [--n N]
tests: leak, best, perm_lodo, perm_within, seeds, noday11, effects
"""
import sys, os, json, argparse, time, math, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import common as C
import numpy as np
from models import make_model, n_path, pls_fit, pls_predict, Featurizer
from fit import get_X

OUTD = os.path.join(HERE, "out")
os.makedirs(OUTD, exist_ok=True)
G = C.load_groups()
IDS, Y, X0, WL = C.load_csv()
DAY, GRP, RID = G["block"], G["near_dup_group"], G["row_id"]
NTH = int(os.environ.get("RUN_THREADS", "4"))
M = {}


def metric(k, v):
    v = float(v)
    M[k] = v
    print(f"{k} = {v:.6g}", flush=True)


def cfgs_of(method):
    return json.load(open(os.path.join(C.CONFIGS, f"{method}.json")))


def info(rows, grp=GRP):
    return {"day": DAY[rows], "group": grp[rows], "rows": rows, "pixels": None}


# ------------------------------------------------------------------ splits
def within_splits(seed, grp=GRP):
    from sklearn.model_selection import StratifiedGroupKFold
    of = np.full(250, -1)
    for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(250), DAY, grp)):
        of[te] = k
    inner = {}
    for k in range(5):
        tr = RID[of != k]
        f = np.full(len(tr), -1)
        for j, (_, ite) in enumerate(StratifiedGroupKFold(4, shuffle=True, random_state=seed).split(np.zeros(len(tr)), DAY[tr], grp[tr])):
            f[ite] = j
        inner[k] = (tr, f)
    return of, inner


def lodo_splits(days=(1, 2, 3, 4, 5)):
    keep = np.isin(DAY, days)
    of = np.where(keep, DAY - 1, -1)
    inner = {}
    for k in sorted(set(of[keep])):
        tr = RID[keep & (of != k)]
        ds = sorted(set(DAY[tr]))
        inner[k] = (tr, np.array([ds.index(d) for d in DAY[tr]]))
    return of, inner


def loose_groups(q):
    """Connected components of mushrooms whose CSV spectra differ by less than the q-th percentile of the
    nearest-neighbour rel-RMS distance (the audit's distance)."""
    X = X0
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).mean(-1)
    lvl = (X.mean(1)[:, None] + X.mean(1)[None, :]) / 2
    D = np.sqrt(d2) / lvl
    np.fill_diagonal(D, np.inf)
    thr = np.percentile(D.min(1), q)
    par = list(range(250))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for i, j in zip(*np.where(D < thr)):
        a, b = f(i), f(j)
        if a != b:
            par[a] = b
    roots = np.array([f(i) for i in range(250)])
    _, g = np.unique(roots, return_inverse=True)
    return g, thr, D


# ------------------------------------------------------------------ nested CV (same logic as src/fit.py)
class C8PerDay:
    """Critic's fairer within-day model: per day, PLSR on that day's training mushrooms only (centred on the
    day), path 0 = the day's training mean (B2), path a = a latent variables. Chosen per day on inner folds."""
    n_path = 11

    def __init__(self, cfg, ctx):
        self.cfg, self.ctx = cfg, ctx

    def fit(self, X, y, inf):
        self.m = {}
        for d in np.unique(inf["day"]):
            r = inf["day"] == d
            f = Featurizer(self.cfg["prep"], self.ctx["blocks"], self.ctx["wl"], "center")
            Z = f.fit_transform(X[r])
            self.m[d] = (f, pls_fit(Z, y[r], 10), y[r].mean())
        return self

    def predict(self, X, inf):
        out = np.zeros((len(X), 11))
        for d in np.unique(inf["day"]):
            r = inf["day"] == d
            f, m, mu = self.m[d]
            out[r, 0] = mu
            out[r, 1:] = pls_predict(m, f.transform(X[r]), 10)
        return out


def mk(method, cfg, ctx):
    return C8PerDay(cfg, ctx) if method == "C8perday" else make_model(method, cfg, ctx)


def npath(method):
    return 11 if method == "C8perday" else n_path(method)


def nested(method, feats, y, outer, inner, protocol, seed=0, grp=GRP, b1cfg=None, per_day=False, cfgs=None):
    X, blocks, wl, _ = feats
    cfgs = cfgs if cfgs is not None else cfgs_of("C1" if method == "C8perday" else method)
    npth = npath(method)
    oof = np.full(250, np.nan)
    chosen = []
    for k in sorted(k for k in set(outer) if k >= 0):
        tr, te = RID[outer == k] if False else RID[(outer >= 0) & (outer != k)], RID[outer == k]
        C.assert_split(tr, te, grp)
        ctx = {"blocks": blocks, "wl": wl, "protocol": protocol, "seed": seed, "b1_cfg": b1cfg[k] if b1cfg else None}
        irows, ifold = inner[k]
        assert set(irows) == set(tr)
        IP = np.full((len(cfgs), len(irows), npth), np.nan)
        for ci, cfg in enumerate(cfgs):
            for j in np.unique(ifold):
                a, b = ifold != j, ifold == j
                C.assert_split(irows[a], irows[b], grp)
                IP[ci, b] = mk(method, cfg, ctx).fit(X[irows[a]], y[irows[a]], info(irows[a], grp)).predict(X[irows[b]], info(irows[b], grp))
        err2 = (IP - y[irows][None, :, None]) ** 2
        if not per_day:
            pooled = np.sqrt(err2.mean(1))
            ci, pi = np.unravel_index(int(np.argmin(pooled)), pooled.shape)
            m = mk(method, cfgs[ci], ctx).fit(X[tr], y[tr], info(tr, grp))
            oof[te] = m.predict(X[te], info(te, grp))[:, pi]
            chosen.append({"k": int(k), "cfg": int(ci), "path": int(pi), "s": float(pooled[ci, pi])})
        else:
            fitted = {}
            for d in np.unique(DAY[te]):
                rd = DAY[irows] == d
                pooled = np.sqrt(err2[:, rd].mean(1))
                ci, pi = np.unravel_index(int(np.argmin(pooled)), pooled.shape)
                if ci not in fitted:
                    fitted[ci] = mk(method, cfgs[ci], ctx).fit(X[tr], y[tr], info(tr, grp))
                ted = te[DAY[te] == d]
                oof[ted] = fitted[ci].predict(X[ted], info(ted, grp))[:, pi]
                chosen.append({"k": int(k), "day": int(d), "cfg": int(ci), "path": int(pi)})
    return oof, chosen


def b1_cfgs_for_c8(y, outer, inner, feats0):
    """B1's own inner-chosen configuration per LODO fold (C8 under LODO uses it)."""
    cf = cfgs_of("B1")
    _, ch = nested("B1", feats0, y, outer, inner, "lodo", cfgs=cf)
    return {c["k"]: cf[c["cfg"]] for c in ch}


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def b2_pred(y, outer):
    m = np.full(250, np.nan)
    for k in set(outer):
        for d in range(1, 6):
            m[(outer == k) & (DAY == d)] = y[(outer != k) & (DAY == d)].mean()
    return m


def within_scores(pred, y, outer):
    b2 = b2_pred(y, outer)
    lr = []
    for d in range(1, 6):
        r = DAY == d
        lr.append(math.log(np.mean((pred[r] - y[r]) ** 2) / np.mean((b2[r] - y[r]) ** 2)))
    return np.array(lr)


def saved(name, prot, seed=0):
    r = json.load(open(os.path.join(C.FITS, f"{name}__{prot}__s{seed}.json")))
    return np.array(r["oof"], float)


# ------------------------------------------------------------------ tests
def t_leak(a):
    # 1 split files
    lo, lin = C.read_outer("lodo", 0), C.read_inner("lodo", 0)
    metric("lodo_outer_equals_day", (lo == DAY - 1).all())
    bad = 0
    for s in (0, 1, 2):
        o, inn = C.read_outer("within", s), C.read_inner("within", s)
        for g in np.unique(GRP):
            bad += len(set(o[GRP == g])) > 1
        for k in range(5):
            bad += len(set(DAY[o == k])) != 5
            r, f = inn[k]
            bad += set(r) != set(RID[o != k])
            for j in range(4):
                bad += len(np.intersect1d(GRP[r[f == j]], GRP[r[f != j]])) > 0
        o2, _ = within_splits(s)
        metric(f"within_seed{s}_split_file_matches_regenerated", (o2 == o).all())
    metric("within_split_violations", bad)
    # 2 near-identical spectra across Protocol B folds
    _, thr_audit, D = loose_groups(50)
    nn = D.min(1)
    metric("nn_relrms_p05", np.percentile(nn, 5)); metric("nn_relrms_p25", np.percentile(nn, 25)); metric("nn_relrms_median", np.median(nn))
    for s in (0, 1, 2):
        o = C.read_outer("within", s)
        cross = np.array([D[i, o != o[i]].min() for i in range(250)])
        metric(f"within_seed{s}_test_with_train_neighbour_below_audit_thr", (cross < 0.0055).sum())
        metric(f"within_seed{s}_test_with_train_neighbour_below_nn_p25", (cross < np.percentile(nn, 25)).sum())
    # copied rows: label difference inside each near_dup_group with >1 member
    dif = [np.ptp(Y[GRP == g]) for g in np.unique(GRP) if (GRP == g).sum() > 1]
    metric("n_multi_member_groups", len(dif)); metric("copied_group_label_range_median", np.median(dif)); metric("copied_group_label_range_max", np.max(dif))
    # do spectrally close mushrooms have close labels within a day? (the risk loose grouping guards against)
    from scipy.stats import spearmanr
    rs = []
    for d in range(1, 6):
        r = np.where(DAY == d)[0]
        iu = np.triu_indices(len(r), 1)
        rs.append(spearmanr(D[np.ix_(r, r)][iu], np.abs(Y[r][:, None] - Y[r][None, :])[iu]).statistic)
        metric(f"day{d}_spearman_specdist_vs_labeldiff", rs[-1])
    # 1-NN within-day regressor (same day, training fold): within-day R2 (leakage-sensitive by design)
    o = C.read_outer("within", 0)
    p = np.zeros(250)
    for i in range(250):
        c = np.where((o != o[i]) & (DAY == DAY[i]))[0]
        p[i] = Y[c[np.argmin(D[i, c])]]
    lr = within_scores(p, Y, o)
    for d in range(1, 6):
        metric(f"nn1_within_logratio_day{d}", lr[d - 1])
    # 3 cube <-> row map: is each F1 row the nearest (correlation of SNV shapes) to its own F0 row within the day?
    F1 = get_X("F1")[0]
    sn = lambda A: (A - A.mean(1, keepdims=True)) / A.std(1, keepdims=True)
    Rm = sn(X0) @ sn(F1).T / 204
    own = 0
    for i in range(250):
        r = np.where(DAY == DAY[i])[0]
        own += r[np.argmax(Rm[i, r])] == i
    metric("cube_map_own_row_is_best_match_within_day", own)
    # 4 cube pixels: duplicated pixel spectra across mushrooms; is any C6 fit present
    pix = np.load(os.path.join(C.FEATURES, "pixel_samples.npz"))["pixels"]
    flat = pix.reshape(-1, pix.shape[2])
    owner = np.repeat(np.arange(250), pix.shape[1])
    _, inv = np.unique(flat.round(7), axis=0, return_inverse=True)
    inv = inv.ravel()
    shared = sum(len(set(owner[inv == u])) > 1 for u in np.unique(inv))
    metric("pixel_spectra_shared_across_mushrooms", shared)
    metric("c6_fit_files", len([f for f in os.listdir(C.FITS) if f.startswith("C6")]))
    # 5 features: ID/block encoding assertion on F1s and F3, and how strongly F3 columns encode the day
    for fname in ("F1s", "F3"):
        X = get_X(fname)[0]
        try:
            C.assert_no_id_features(X, RID, DAY); ok = 1
        except C.LeakageError:
            ok = 0
        metric(f"{fname}_passes_id_block_assertion", ok)
    X3 = get_X("F3")[0]
    eta = []
    for j in range(X3.shape[1]):
        c = X3[:, j]
        if np.ptp(c) == 0:
            eta.append(0); continue
        bt = sum(((c[DAY == d].mean() - c.mean()) ** 2) * 50 for d in range(1, 6))
        eta.append(bt / ((c - c.mean()) ** 2).sum())
    eta = np.array(eta)
    metric("F3_nonspectral_max_day_eta2", eta[612:].max()); metric("F3_nonspectral_median_day_eta2", np.median(eta[612:]))
    metric("F1s_logarea_day_eta2", eta[0] * 0 + (lambda c: sum(((c[DAY == d].mean() - c.mean()) ** 2) * 50 for d in range(1, 6)) / ((c - c.mean()) ** 2).sum())(get_X("F1s")[0][:, -1]))
    # 6 transform fitted on training rows only: batch vs one-at-a-time predictions must be identical
    o = C.read_outer("within", 0); tr, te = RID[o != 0], RID[o == 0]
    mx = 0.0
    for meth, cfg in (("C8", cfgs_of("C8")[0]), ("C1", [c for c in cfgs_of("C1") if c["prep"]["scatter"] == "msc"][0]), ("B1", cfgs_of("B1")[0])):
        feats = get_X("F0")
        ctx = {"blocks": feats[1], "wl": feats[2], "protocol": "within", "seed": 0, "b1_cfg": None}
        m = make_model(meth, cfg, ctx).fit(X0[tr], Y[tr], info(tr))
        P = m.predict(X0[te], info(te))
        P1 = np.concatenate([m.predict(X0[[i]], info(np.array([i]))) for i in te])
        mx = max(mx, float(np.abs(P - P1).max()))
    metric("batch_vs_single_prediction_maxdiff", mx)
    # loose-group component sizes
    for q in (5, 10, 25):
        g, thr, _ = loose_groups(q)
        sizes = np.bincount(g)
        cross_day = sum(len(set(DAY[g == u])) > 1 for u in np.unique(g))
        metric(f"loose_q{q}_threshold", thr); metric(f"loose_q{q}_n_groups", len(sizes)); metric(f"loose_q{q}_largest", sizes.max()); metric(f"loose_q{q}_groups_crossing_days", cross_day)


def t_best(a):
    F0 = get_X("F0"); F3 = get_X("F3")
    lo, lin = lodo_splits()
    # independent refit of key saved results
    b1o, b1ch = nested("B1", F0, Y, lo, lin, "lodo")
    metric("refit_B1_lodo_maxdiff_vs_saved", np.abs(b1o - saved("B1-day-classifier", "lodo")).max())
    c7o, _ = nested("C7-PLSR", F3, Y, lo, lin, "lodo")
    metric("refit_C7plsrF3_lodo_maxdiff_vs_saved", np.abs(c7o - saved("C7-plsr-F3", "lodo")).max())
    print("RUN_PROGRESS 2/6 step", flush=True)
    # every configuration scored on the outer folds (optimistic "oracle" tuning = each method at its very best)
    def oracle(method, feats, protocol, outer, cfgs=None):
        X, blocks, wl, _ = feats
        cfgs = cfgs or cfgs_of(method)
        P = np.full((len(cfgs), 250, n_path(method)), np.nan)
        for k in sorted(set(outer)):
            tr, te = RID[outer != k], RID[outer == k]
            ctx = {"blocks": blocks, "wl": wl, "protocol": protocol, "seed": 0, "b1_cfg": None}
            for ci, cfg in enumerate(cfgs):
                P[ci, te] = make_model(method, cfg, ctx).fit(X[tr], Y[tr], info(tr)).predict(X[te], info(te))
        return P
    P = oracle("B1", F0, "lodo", lo)
    r = np.sqrt(((P - Y[None, :, None]) ** 2).mean(1))[:, 0]
    metric("lodo_B1_inner_selected_rmse", rmse(b1o, Y)); metric("lodo_B1_oracle_best_config_rmse", r.min())
    best = P[int(np.argmin(r)), :, 0]
    for d in range(1, 6):
        metric(f"lodo_B1_oracle_rmse_day{d}", rmse(best[DAY == d], Y[DAY == d]))
    # per-fold oracle (best config chosen separately for every held-out day: the most generous B1)
    pf = np.zeros(250)
    for d in range(1, 6):
        rr = DAY == d
        pf[rr] = P[int(np.argmin(((P[:, rr, 0] - Y[rr]) ** 2).mean(1))), rr, 0]
    metric("lodo_B1_perday_oracle_rmse", rmse(pf, Y))
    # B3 / C1 PLSR at its best (any preprocessing and LV, chosen on the outer folds)
    P = oracle("C1", F0, "lodo", lo)
    r = np.sqrt(((P - Y[None, :, None]) ** 2).mean(1))
    metric("lodo_PLSR_F0_oracle_best_rmse", r.min()); metric("lodo_B3_raw_oracle_LV_rmse", r[0].min() if cfgs_of("C1")[0]["prep"]["scatter"] == "raw" else np.nan)
    Pb3 = oracle("B3", F0, "lodo", lo)
    metric("lodo_B3_oracle_LV_rmse", np.sqrt(((Pb3 - Y[None, :, None]) ** 2).mean(1)).min())
    metric("lodo_C7plsrF3_inner_selected_rmse", rmse(c7o, Y))
    for d in range(1, 6):
        metric(f"lodo_C7plsrF3_rmse_day{d}", rmse(c7o[DAY == d], Y[DAY == d]))
        metric(f"lodo_B1_inner_rmse_day{d}", rmse(b1o[DAY == d], Y[DAY == d]))
    print("RUN_PROGRESS 4/6 step", flush=True)
    # Protocol B (fold seed 0): B1 at its best and C8 at its best vs B2
    o, inn = within_splits(0)
    P = oracle("B1", F0, "within", o)
    lrs = np.array([within_scores(P[c, :, 0], Y, o) for c in range(len(P))])
    metric("within_s0_B1_oracle_best_mean_logratio", lrs.mean(1).min())
    P = oracle("C8", F0, "within", o)
    best = (np.inf, None)
    for c in range(P.shape[0]):
        for p_ in range(P.shape[2]):
            l = within_scores(P[c, :, p_], Y, o)
            if l.mean() < best[0]:
                best = (l.mean(), l)
    metric("within_s0_C8_oracle_best_mean_logratio", best[0])
    for d in range(1, 6):
        metric(f"within_s0_C8_oracle_logratio_day{d}", best[1][d - 1])
    c8o, _ = nested("C8", F0, Y, o, inn, "within")
    metric("refit_C8_within_s0_maxdiff_vs_saved", np.abs(c8o - saved("C8-day-plus-residual", "within", 0)).max())
    # selection-rule sensitivity from the saved fits (no refits)
    import analysis
    D = analysis.Data()
    for prot, seeds in (("lodo", (0,)), ("within", (0, 1, 2))):
        pool = [c for c in analysis.COMPLEXITY if D.has(c, prot)]
        for variant in ("argmin_no_1se", "candidates_only_argmin"):
            pl = [c for c in pool if (variant == "argmin_no_1se" or c.startswith("C"))]
            res = []
            for s in seeds:
                conds = {c: D.cond(c, prot, s) for c in pl}
                auto = np.full(250, np.nan)
                for k in range(5):
                    bst = min(pl, key=lambda c: (conds[c][k][0], pl.index(c)))
                    auto[conds[bst][k][2]] = conds[bst][k][3]
                res.append(rmse(auto, Y) if prot == "lodo" else within_scores(auto, Y, D.outer[("within", s)]).mean())
            metric(f"select_{variant}_{prot}_{'rmse' if prot == 'lodo' else 'mean_logratio'}", np.mean(res))
    print("RUN_PROGRESS 6/6 step", flush=True)


def _perm_lodo_one(args):
    kind, i = args
    F3 = get_X("F3"); lo, lin = lodo_splits()
    rng = np.random.default_rng(1000 + i)
    y = Y.copy()
    if kind == "within":
        for d in range(1, 6):
            ix = np.where(DAY == d)[0]
            y[ix] = Y[rng.permutation(ix)]
        b1 = None
    else:                                    # day-block permutation i of the 5 days' label sets
        perm = list(itertools.permutations(range(1, 6)))[i]
        for d, e in zip(range(1, 6), perm):
            y[DAY == d] = Y[DAY == e]
        b1, _ = nested("B1", get_X("F0"), y, lo, lin, "lodo")
    c7, _ = nested("C7-PLSR", F3, y, lo, lin, "lodo")
    return kind, i, rmse(c7, y), (rmse(b1, y) if b1 is not None else None)


def run_pool(fn, jobs):
    from concurrent.futures import ProcessPoolExecutor
    out = []
    with ProcessPoolExecutor(max_workers=max(1, NTH)) as ex:
        for n, r in enumerate(ex.map(fn, jobs), 1):
            out.append(r)
            print(f"RUN_PROGRESS {n}/{len(jobs)} permutation", flush=True)
    return out


def t_perm_lodo(a):
    lo, lin = lodo_splits()
    c7 = saved("C7-plsr-F3", "lodo"); b1 = saved("B1-day-classifier", "lodo")
    obs, obs_b1 = rmse(c7, Y), rmse(b1, Y)
    metric("obs_C7plsrF3_rmse", obs); metric("obs_B1_rmse", obs_b1)
    jobs = [("within", i) for i in range(a.n)] + [("block", i) for i in range(1, 120)]
    res = run_pool(_perm_lodo_one, jobs)
    w = np.array([r[2] for r in res if r[0] == "within"])
    bl = [(r[2], r[3]) for r in res if r[0] == "block"]
    metric("n_within_day_perms", len(w)); metric("within_perm_C7_rmse_mean", w.mean())
    metric("within_perm_C7_rmse_p05", np.percentile(w, 5)); metric("within_perm_C7_rmse_p95", np.percentile(w, 95))
    metric("within_perm_p_value", (1 + (w <= obs).sum()) / (1 + len(w)))
    metric("within_perm_share_still_beating_B1", (w < obs_b1).mean())
    bd = np.array([c - b for c, b in bl])
    metric("n_dayblock_perms", len(bd)); metric("dayblock_perm_p_value_delta", (1 + (bd <= obs - obs_b1).sum()) / (1 + len(bd)))
    metric("dayblock_perm_share_C7_beats_B1", (bd < 0).mean())
    metric("dayblock_perm_delta_median", np.median(bd))
    json.dump({"within": w.tolist(), "block": bl}, open(os.path.join(OUTD, "perm_lodo.json"), "w"))


def _perm_within_one(i):
    F0 = get_X("F0")
    o, inn = within_splits(0)
    rng = np.random.default_rng(2000 + i)
    y = Y.copy()
    if i >= 0:
        for d in range(1, 6):
            ix = np.where(DAY == d)[0]
            y[ix] = Y[rng.permutation(ix)]
    c8, _ = nested("C8", F0, y, o, inn, "within")
    pd_, _ = nested("C8perday", F0, y, o, inn, "within", per_day=True)
    return within_scores(c8, y, o).tolist(), within_scores(pd_, y, o).tolist()


def t_perm_within(a):
    res = run_pool(_perm_within_one, [-1] + list(range(a.n)))
    obs8, obsp = np.array(res[0][0]), np.array(res[0][1])
    P8 = np.array([r[0] for r in res[1:]]); PP = np.array([r[1] for r in res[1:]])
    metric("n_perms", len(P8))
    for nm, ob, PM in (("C8", obs8, P8), ("C8perday", obsp, PP)):
        metric(f"obs_{nm}_mean_logratio", ob.mean())
        metric(f"perm_{nm}_mean_logratio_p", (1 + (PM.mean(1) <= ob.mean()).sum()) / (1 + len(PM)))
        metric(f"perm_{nm}_mean_logratio_null_median", np.median(PM.mean(1)))
        for d in range(1, 6):
            metric(f"obs_{nm}_logratio_day{d}", ob[d - 1])
            metric(f"perm_{nm}_p_day{d}", (1 + (PM[:, d - 1] <= ob[d - 1]).sum()) / (1 + len(PM)))
    json.dump({"obs": res[0], "perm": [r for r in res[1:]]}, open(os.path.join(OUTD, "perm_within.json"), "w"))


def _seed_one(args):
    seed, q = args
    F0 = get_X("F0")
    grp = GRP if q == 0 else loose_groups(q)[0]
    o, inn = within_splits(seed, grp)
    c8, _ = nested("C8", F0, Y, o, inn, "within", grp=grp)
    pd_, ch = nested("C8perday", F0, Y, o, inn, "within", grp=grp, per_day=True)
    share0 = np.mean([c["path"] == 0 for c in ch])
    return seed, q, within_scores(c8, Y, o).tolist(), within_scores(pd_, Y, o).tolist(), float(share0)


def t_seeds(a):
    jobs = [(s, 0) for s in range(10)] + [(s, q) for q in (10, 25) for s in range(3)]
    res = run_pool(_seed_one, jobs)
    for q in (0, 10, 25):
        rr = [r for r in res if r[1] == q]
        for j, nm in ((2, "C8"), (3, "C8perday")):
            L = np.array([r[j] for r in rr])
            metric(f"g{q}_{nm}_mean_logratio_mean_over_seeds", L.mean(1).mean())
            metric(f"g{q}_{nm}_mean_logratio_min_over_seeds", L.mean(1).min()); metric(f"g{q}_{nm}_mean_logratio_max_over_seeds", L.mean(1).max())
            metric(f"g{q}_{nm}_n_seeds", len(L))
            for d in range(1, 6):
                metric(f"g{q}_{nm}_logratio_day{d}_mean", L[:, d - 1].mean())
                metric(f"g{q}_{nm}_seeds_beating_B2_day{d}", (L[:, d - 1] < 0).sum())
            metric(f"g{q}_{nm}_seeds_beating_B2_all5", (L < 0).all(1).sum())
        metric(f"g{q}_C8perday_share_folds_choosing_day_mean", np.mean([r[4] for r in rr]))
    json.dump(res, open(os.path.join(OUTD, "seeds.json"), "w"))


def _noday11_one(name):
    lo, lin = lodo_splits((1, 2, 3, 4))
    F0 = get_X("F0")
    if name == "C8":
        oo, _ = nested("C8", F0, Y, lo, lin, "lodo", b1cfg=b1_cfgs_for_c8(Y, lo, lin, F0))
    else:
        meth, f = {"B1": ("B1", "F0"), "B3": ("B3", "F0"), "C1": ("C1", "F0"), "C7-PLSR-F3": ("C7-PLSR", "F3"),
                   "C7-PLSR-F1s": ("C7-PLSR", "F1s"), "B0": ("B0", "none")}[name]
        oo, _ = nested(meth, get_X(f), Y, lo, lin, "lodo")
    return name, oo.tolist()


def t_noday11(a):
    names = ["B0", "B1", "B3", "C1", "C7-PLSR-F3", "C7-PLSR-F1s", "C8"]
    res = dict(run_pool(_noday11_one, names))
    keep = DAY <= 4
    b1 = np.array(res["B1"])
    for nm in names:
        p = np.array(res[nm])
        metric(f"noday11_{nm}_pooled_rmse", rmse(p[keep], Y[keep]))
        wins = 0
        for d in range(1, 5):
            r = DAY == d
            metric(f"noday11_{nm}_rmse_day{d}", rmse(p[r], Y[r]))
            wins += rmse(p[r], Y[r]) < rmse(b1[r], Y[r])
        metric(f"noday11_{nm}_days_beating_B1", wins)
    json.dump(res, open(os.path.join(OUTD, "noday11.json"), "w"))


def t_effects(a):
    """Day-level evidence from the saved fits: per held-out day ΔRMSE vs B1, exact sign test, t interval
    over the 5 days, Holm over all conditions; within-day log ratios vs B2 with the same day-level view."""
    from scipy.stats import binomtest, t as tdist
    import analysis
    D = analysis.Data()
    b1 = D.oof("B1-day-classifier", "lodo")
    names = sorted({k[0] for k in D.fits if k[1] == "lodo" and k[0] != "B1-day-classifier"})
    ps, rows = [], []
    for nm in names:
        p = D.oof(nm, "lodo")
        dd = np.array([rmse(p[DAY == d], Y[DAY == d]) - rmse(b1[DAY == d], Y[DAY == d]) for d in range(1, 6)])
        wins = int((dd < 0).sum())
        pv = binomtest(wins, 5, 0.5, alternative="greater").pvalue
        h = tdist.ppf(0.975, 4) * dd.std(ddof=1) / math.sqrt(5)
        rows.append((nm, dd.mean(), dd.mean() - h, dd.mean() + h, wins, pv)); ps.append(pv)
    adj = analysis.holm(ps)
    for (nm, m_, lo_, hi_, w, pv), pa in zip(rows, adj):
        key = nm.replace("-", "_")
        metric(f"lodo_{key}_mean_day_delta_vs_B1", m_); metric(f"lodo_{key}_day_delta_ci_low", lo_); metric(f"lodo_{key}_day_delta_ci_high", hi_)
        metric(f"lodo_{key}_days_won", w); metric(f"lodo_{key}_sign_p", pv); metric(f"lodo_{key}_sign_p_holm", pa)
        p = D.oof(nm, "lodo")
        metric(f"lodo_{key}_pooled_rel_change_vs_B1_pct", 100 * (rmse(p, Y) / rmse(b1, Y) - 1))
    wn = sorted({k[0] for k in D.fits if k[1] == "within" and k[0] != "B2-within-day-mean"})
    for nm in wn:
        L = np.array([within_scores(D.oof(nm, "within", s), Y, D.outer[("within", s)]) for s in (0, 1, 2)]).mean(0)
        h = tdist.ppf(0.975, 4) * L.std(ddof=1) / math.sqrt(5)
        key = nm.replace("-", "_")
        metric(f"within_{key}_mean_logratio", L.mean()); metric(f"within_{key}_day_ci_low", L.mean() - h); metric(f"within_{key}_day_ci_high", L.mean() + h)
        metric(f"within_{key}_days_won", (L < 0).sum())


def t_select(a):
    """LODO selection rule variants from the saved fits: per fold what is chosen, per-day RMSE vs B1."""
    import analysis
    D = analysis.Data()
    b1 = D.oof("B1-day-classifier", "lodo")
    pool = [c for c in analysis.COMPLEXITY if D.has(c, "lodo")]
    variants = {"prereg_1se": (pool, True), "argmin": (pool, False), "argmin_C_only": ([c for c in pool if c.startswith("C")], False),
                "1se_C_only": ([c for c in pool if c.startswith("C")], True)}
    for vn, (pl, use_se) in variants.items():
        conds = {c: D.cond(c, "lodo", 0) for c in pl}
        auto = np.full(250, np.nan)
        for k in range(5):
            bst = min(pl, key=lambda c: (conds[c][k][0], pl.index(c)))
            thr = conds[bst][k][0] + (conds[bst][k][1] if use_se else 0)
            ch = next(c for c in pl if conds[c][k][0] <= thr)
            auto[conds[ch][k][2]] = conds[ch][k][3]
            print(vn, "fold", k, "selected", ch, flush=True)
            metric(f"sel_{vn}_fold{k}_selected_index_in_complexity", analysis.COMPLEXITY.index(ch))
        metric(f"sel_{vn}_pooled_rmse", rmse(auto, Y))
        w = 0
        for d in range(1, 6):
            r = DAY == d
            metric(f"sel_{vn}_rmse_day{d}", rmse(auto[r], Y[r]))
            w += rmse(auto[r], Y[r]) < rmse(b1[r], Y[r])
        metric(f"sel_{vn}_days_beating_B1", w)
        metric(f"sel_{vn}_pooled_rmse_without_day11", rmse(auto[DAY < 5], Y[DAY < 5]))
    # inner-fold SE size: how permissive is 1 SE under LODO (4 inner days)?
    se = [D.cond("C7-plsr-F3", "lodo")[k][1] / D.cond("C7-plsr-F3", "lodo")[k][0] for k in range(5)]
    metric("lodo_C7plsrF3_inner_se_over_score_median", np.median(se))


def t_trace(a):
    """Refit seeds that ran inside shared/driver runs and compare with the saved fit files."""
    import fit
    od = os.path.join(OUTD, "trace_fits")
    jobs = [("C8-day-plus-residual", "C8", "within", "F0", 1), ("C8-day-plus-residual", "C8", "within", "F0", 2),
            ("B1-day-classifier", "B1", "within", "F0", 1), ("B1-day-classifier", "B1", "within", "F0", 2),
            ("C1-plsr-prep", "C1", "within", "F0", 2), ("C7-plsr-F3", "C7-PLSR", "within", "F3", 1),
            ("C4c-cars-plsr", "C4c", "lodo", "F0", 1), ("C4c-cars-plsr", "C4c", "lodo", "F0", 2)]
    for n, (name, meth, prot, feat, s) in enumerate(jobs, 1):
        res, *_ = fit.run(name, meth, prot, feat, s, out_dir=od)
        sv = saved(name, prot, s)
        metric(f"trace_{name}_{prot}_s{s}_maxdiff", np.nanmax(np.abs(np.array(res["oof"], float) - sv)))
        print(f"RUN_PROGRESS {n}/{len(jobs)} refit", flush=True)


def t_holm(a):
    """Holm over the per-day within-day permutation p-values (5 days x 2 models = one family of 10), from
    critic/out/perm_within.json; plus within-day R2 implied by each observed per-day MSE ratio."""
    import analysis
    P = json.load(open(os.path.join(OUTD, "perm_within.json")))
    obs = np.array(P["obs"])                      # 2 x 5
    perm = np.array(P["perm"])                    # n x 2 x 5
    ps = ((1 + (perm <= obs[None]).sum(0)) / (1 + len(perm))).ravel()
    adj = analysis.holm(ps).reshape(2, 5)
    for mi, nm in enumerate(("C8", "C8perday")):
        for d in range(5):
            metric(f"holm10_{nm}_p_day{d + 1}", adj[mi, d])
            metric(f"{nm}_s0_within_r2_vs_B2_day{d + 1}", 1 - math.exp(obs[mi, d]))


TESTS = {"holm": t_holm, "select": t_select, "trace": t_trace, "leak": t_leak, "best": t_best, "perm_lodo": t_perm_lodo, "perm_within": t_perm_within, "seeds": t_seeds,
         "noday11": t_noday11, "effects": t_effects}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=TESTS)
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    t0 = time.time()
    TESTS[a.test](a)
    metric("seconds", time.time() - t0)
    json.dump(M, open(os.path.join(OUTD, f"{a.test}_metrics.json"), "w"), indent=1)
    rd = os.environ.get("RUN_DIR")
    if rd:
        json.dump({k: v for k, v in M.items() if np.isfinite(v)}, open(os.path.join(rd, "metrics.json"), "w"), indent=1)
