"""Stage 5: the analysis run (PLAN §8-§10). Reads saved predictions only; never refits.

    .venv/bin/python -I src/analysis.py
Applies the selection rule in code (per outer fold, inner scores only, 1-SE toward simpler), computes the
headline metrics per held-out day and within day, the paired group bootstrap (10,000 resamples, seed 0,
near_dup_groups resampled within each day), Holm corrections per family, the replacement bars and the
sensitivity analyses. Writes outputs/analysis.json, outputs/tables/*.csv, outputs/figures/*.png and
$RUN_DIR/metrics.json (every reported number, flattened).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import csv, json, glob
import numpy as np
from scipy.stats import pearsonr, spearmanr

B = 10000
TAB = os.path.join(C.OUTPUTS, "tables")
FIG = os.path.join(C.OUTPUTS, "figures")
# PLAN §8 complexity order (simplest first); C7 entries expand to their F1s then F3 conditions
COMPLEXITY = ["B0-global-mean", "B2-within-day-mean", "B1-day-classifier", "B4-size-only", "B3-plsr-plain",
              "C1-plsr-prep", "C4a-vip-plsr", "C4b-ipls", "C8-day-plus-residual", "C2a-svr-linear",
              "C3b-local-plsr", "C4c-cars-plsr", "C7-plsr-F1s", "C7-plsr-F3", "C7-svr-F1s", "C7-svr-F3",
              "C3a-gpr", "C2b-svr-rbf", "C5-hgb", "C6-cnn1d-pixaug"]
SENS_ONLY = ["C1-plsr-prep-F1", "C2a-svr-linear-F1"]
STOCH = {"C4c-cars-plsr", "C6-cnn1d-pixaug"}
SEEDS_B = (0, 1, 2)


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps, kind="stable")
    adj = np.empty_like(ps)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj


class Data:
    def __init__(self):
        g = C.load_groups()
        self.day, self.grp = g["block"], g["near_dup_group"]
        _, self.y, _, _ = C.load_csv()
        self.fits = {}
        for f in sorted(glob.glob(os.path.join(C.FITS, "*.json"))):
            r = json.load(open(f))
            self.fits[(r["name"], r["protocol"], r["seed"])] = r
        self.outer = {("lodo", 0): C.read_outer("lodo", 0)}
        for s in SEEDS_B:
            self.outer[("within", s)] = C.read_outer("within", s)

    def has(self, name, prot):
        return any(k[0] == name and k[1] == prot for k in self.fits)

    def cond(self, name, prot, seed=0, restricted=None):
        """-> per fold: dict k -> (s, se, test_rows, pred); stochastic lodo = mean over seeds 0-2."""
        seeds = (0, 1, 2) if (prot == "lodo" and name in STOCH) else (seed,)
        recs = [self.fits[(name, prot, s)] for s in seeds]
        out = {}
        for k in range(5):
            fs = [r["folds"][k] for r in recs]
            if restricted:
                fs = [dict(f, **f["restricted"][restricted]) for f in fs]
            preds = np.mean([f["pred"] for f in fs], 0)
            out[k] = (float(np.mean([f["s"] for f in fs])), float(np.mean([f.get("se", 0) for f in fs])),
                      np.array(fs[0]["test_rows"]), preds)
        return out

    def oof(self, name, prot, seed=0, restricted=None):
        p = np.full(250, np.nan)
        for k, (_, _, te, pr) in self.cond(name, prot, seed, restricted).items():
            p[te] = pr
        assert not np.isnan(p).any(), name
        return p

    def b2(self, seed):
        """training-fold day mean for every mushroom (B2 under Protocol B, fold seed `seed`)."""
        o = self.outer[("within", seed)]
        m = np.zeros(250)
        for k in range(5):
            for d in range(1, 6):
                m[(o == k) & (self.day == d)] = self.y[(o != k) & (self.day == d)].mean()
        return m


def select(D, prot, seed):
    """PLAN §8 selection: per outer fold, best inner score, then simplest within 1 SE."""
    pool = [c for c in COMPLEXITY if D.has(c, prot)]
    conds = {c: D.cond(c, prot, seed) for c in pool}
    auto = np.full(250, np.nan)
    sel = []
    for k in range(5):
        s = {c: conds[c][k][0] for c in pool}
        best = min(pool, key=lambda c: (s[c], pool.index(c)))
        thr = s[best] + conds[best][k][1]
        chosen = next(c for c in pool if s[c] <= thr)
        te, pr = conds[chosen][k][2], conds[chosen][k][3]
        auto[te] = pr
        sel.append({"seed": seed, "fold": k, "best": best, "best_s": s[best], "best_se": conds[best][k][1],
                    "selected": chosen, "selected_s": s[chosen]})
    return auto, sel


def boot_weights(D):
    rng = np.random.default_rng(0)
    W = np.zeros((B, 250), np.int32)
    for d in range(1, 6):
        rows = np.where(D.day == d)[0]
        gs = np.unique(D.grp[rows])
        members = [rows[D.grp[rows] == g] for g in gs]
        draw = rng.integers(0, len(gs), size=(B, len(gs)))
        cnt = np.zeros((B, len(gs)), np.int32)
        np.add.at(cnt, (np.repeat(np.arange(B), len(gs)), draw.ravel()), 1)
        for j, mem in enumerate(members):
            W[:, mem] += cnt[:, j:j + 1]
    return W.astype(float)


class Stats:
    def __init__(self, D, W):
        self.D, self.W = D, W
        self.dmask = [(D.day == d) for d in range(1, 6)]

    def pooled_rmse(self, e2, w=None):
        if w is None:
            return float(np.sqrt(e2.mean()))
        return np.sqrt(self.W @ e2 / self.W.sum(1))

    def day_mse(self, e2, boot=False):
        if not boot:
            return np.array([e2[m].mean() for m in self.dmask])
        return np.stack([self.W[:, m] @ e2[m] / self.W[:, m].sum(1) for m in self.dmask], 1)

    def lodo_test(self, e2c, e2b):
        """Delta pooled RMSE (candidate - baseline), percentile CI and one-sided p."""
        obs = self.pooled_rmse(e2c) - self.pooled_rmse(e2b)
        bs = self.pooled_rmse(e2c, 1) - self.pooled_rmse(e2b, 1)
        return self._pack(obs, bs)

    def within_test(self, e2c, e2b):
        """mean over days of log(MSE_c,d / MSE_b,d), CI and one-sided p for 'candidate lower'."""
        obs = float(np.mean(np.log(self.day_mse(e2c) / self.day_mse(e2b))))
        bs = np.mean(np.log(self.day_mse(e2c, True) / self.day_mse(e2b, True)), 1)
        return self._pack(obs, bs)

    @staticmethod
    def _pack(obs, bs):
        return {"delta": float(obs), "ci_low": float(np.percentile(bs, 2.5)), "ci_high": float(np.percentile(bs, 97.5)),
                "p_one_sided": float((1 + np.sum(bs >= 0)) / (1 + B))}

    def day_rmse_ci(self, e2):
        b = np.sqrt(self.day_mse(e2, True))
        return np.percentile(b, 2.5, 0), np.percentile(b, 97.5, 0)

    def day_delta_ci(self, e2c, e2b):
        b = np.sqrt(self.day_mse(e2c, True)) - np.sqrt(self.day_mse(e2b, True))
        return np.percentile(b, 2.5, 0), np.percentile(b, 97.5, 0)


def per_day_lodo(D, p):
    rows = []
    for d in range(1, 6):
        m = D.day == d
        mt = C.metrics(D.y[m], p[m])
        r = pearsonr(D.y[m], p[m]).statistic if np.ptp(p[m]) > 0 else np.nan
        rows.append({"block": d, "day": C.DAY_NAMES[d], "n": int(m.sum()), "sd_day": float(D.y[m].std(ddof=1)),
                     "rmse": mt["rmse"], "bias": mt["bias"], "sep": mt["sep"], "r_within": float(r)})
    return rows


def per_day_within(D, e2_rep, preds, b2s):
    """per-day stats averaged over the 3 fold-seed repeats."""
    rows = []
    for d in range(1, 6):
        m = D.day == d
        mse = np.mean([e[m].mean() for e in e2_rep])
        mse_b2 = np.mean([((b - D.y) ** 2)[m].mean() for b in b2s])
        r2 = np.mean([1 - ((p - D.y) ** 2)[m].sum() / ((D.y - b) ** 2)[m].sum() for p, b in zip(preds, b2s)])
        rp = np.mean([pearsonr((D.y - b)[m], (p - b)[m]).statistic if np.ptp((p - b)[m]) > 0 else np.nan
                      for p, b in zip(preds, b2s)])
        rs = np.mean([spearmanr((D.y - b)[m], (p - b)[m]).statistic if np.ptp((p - b)[m]) > 0 else np.nan
                      for p, b in zip(preds, b2s)])
        bias = np.mean([(p - D.y)[m].mean() for p in preds])
        rows.append({"block": d, "day": C.DAY_NAMES[d], "n": int(m.sum()), "sd_day": float(D.y[m].std(ddof=1)),
                     "rmse": float(np.sqrt(mse)), "rmse_b2": float(np.sqrt(mse_b2)), "mse_ratio_vs_b2": float(mse / mse_b2),
                     "within_r2": float(r2), "r_pearson": float(rp), "r_spearman": float(rs), "bias": float(bias)})
    return rows


def write_table(name, rows):
    os.makedirs(TAB, exist_ok=True)
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(TAB, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in r.items()})


def main():
    D = Data()
    W = boot_weights(D)
    S = Stats(D, W)
    y, day = D.y, D.day
    A = {}
    C.progress(1, 8, "stage")
    # ---------------- label check (Lumi's sanity point): what the target is per block
    A["label_check"] = [{"block": d, "day": C.DAY_NAMES[d], "mean": float(y[day == d].mean()),
                         "sd": float(y[day == d].std(ddof=1)), "min": float(y[day == d].min()),
                         "max": float(y[day == d].max()), "n_above_0_5": int((y[day == d] > 0.5).sum())}
                        for d in range(1, 6)]
    # ---------------- Protocol A: selection and headline
    auto_a, sel_a = select(D, "lodo", 0)
    b1_a = D.oof("B1-day-classifier", "lodo")
    e2 = lambda p: (p - y) ** 2
    A["lodo"] = {"selection": sel_a, "headline_overall": C.metrics(y, auto_a), "b1_overall": C.metrics(y, b1_a),
                 "headline_per_day": per_day_lodo(D, auto_a), "b1_per_day": per_day_lodo(D, b1_a)}
    oracle = np.zeros(250)
    for d in range(1, 6):
        m = np.where(day == d)[0]
        oracle[m] = (y[m].sum() - y[m]) / (len(m) - 1)
    A["lodo"]["oracle_day_mean_loo"] = C.metrics(y, oracle)
    h1 = S.lodo_test(e2(auto_a), e2(b1_a))
    lo, hi = S.day_delta_ci(e2(auto_a), e2(b1_a))
    for i, r in enumerate(A["lodo"]["headline_per_day"]):
        r["rmse_b1"] = A["lodo"]["b1_per_day"][i]["rmse"]
        r["delta_rmse_vs_b1"] = r["rmse"] - r["rmse_b1"]
        r["delta_ci_low"], r["delta_ci_high"] = float(lo[i]), float(hi[i])
        r["selected_this_fold"] = sel_a[i]["selected"]
        ytr = y[day != r["block"]]
        yd = y[day == r["block"]]
        r["train_min"], r["train_max"] = float(ytr.min()), float(ytr.max())
        r["share_outside_training_range"] = float(np.mean((yd > ytr.max()) | (yd < ytr.min())))
    h1["days_won"] = int(sum(r["delta_rmse_vs_b1"] < 0 for r in A["lodo"]["headline_per_day"]))
    C.progress(2, 8, "stage")
    # ---------------- Protocol B
    auto_b, sel_b, b2s = {}, [], {}
    for s in SEEDS_B:
        auto_b[s], sl = select(D, "within", s)
        sel_b += sl
        b2s[s] = D.b2(s)
    e2_auto_b = np.mean([e2(auto_b[s]) for s in SEEDS_B], 0)
    e2_b2 = np.mean([e2(b2s[s]) for s in SEEDS_B], 0)
    b1_b = {s: D.oof("B1-day-classifier", "within", s) for s in SEEDS_B}
    A["within"] = {"selection": sel_b,
                   "headline_per_day": per_day_within(D, [e2(auto_b[s]) for s in SEEDS_B], [auto_b[s] for s in SEEDS_B],
                                                      [b2s[s] for s in SEEDS_B]),
                   "b1_per_day": per_day_within(D, [e2(b1_b[s]) for s in SEEDS_B], [b1_b[s] for s in SEEDS_B],
                                                [b2s[s] for s in SEEDS_B]),
                   "headline_log_ratio_per_repeat": [float(np.mean(np.log(S.day_mse(e2(auto_b[s])) / S.day_mse(e2(b2s[s])))))
                                                     for s in SEEDS_B]}
    h2 = S.within_test(e2_auto_b, e2_b2)
    h2["days_won"] = int(sum(r["mse_ratio_vs_b2"] < 1 for r in A["within"]["headline_per_day"]))
    h2["mean_log_ratio_mean_of_repeats"] = float(np.mean(A["within"]["headline_log_ratio_per_repeat"]))
    pp = holm([h1["p_one_sided"], h2["p_one_sided"]])
    h1["p_holm"], h2["p_holm"] = float(pp[0]), float(pp[1])
    h1["supported"] = bool(h1["p_holm"] < 0.05 and h1["days_won"] >= 4)
    h2["supported"] = bool(h2["p_holm"] < 0.05 and h2["days_won"] == 5)
    h2["partially_supported"] = bool(h2["p_holm"] < 0.05 and h2["days_won"] in (3, 4))
    A["H1"], A["H2"] = h1, h2
    C.progress(3, 8, "stage")
    # ---------------- leaderboard (descriptive, "not for choosing") and secondary family S
    names = [c for c in COMPLEXITY + SENS_ONLY if D.has(c, "lodo") or D.has(c, "within")]
    board, sec = [], []
    e2_cache = {}
    for c in names:
        row = {"condition": c}
        if D.has(c, "lodo"):
            p = D.oof(c, "lodo")
            e2_cache[(c, "lodo")] = e2(p)
            row["lodo_rmse"] = C.rmse(y, p)
            for d in range(1, 6):
                row[f"lodo_rmse_block{d}"] = C.rmse(y[day == d], p[day == d])
            row["lodo_times_selected"] = sum(x["selected"] == c for x in sel_a)
            if c.startswith("C"):
                t = S.lodo_test(e2(p), e2(b1_a))
                sec.append({"condition": c, "protocol": "lodo", "baseline": "B1", **t})
        if D.has(c, "within"):
            ps = [D.oof(c, "within", s) for s in SEEDS_B]
            ee = np.mean([e2(p) for p in ps], 0)
            e2_cache[(c, "within")] = ee
            row["within_log_mse_ratio"] = float(np.mean([np.mean(np.log(S.day_mse(e2(p)) / S.day_mse(e2(b2s[s]))))
                                                         for p, s in zip(ps, SEEDS_B)]))
            row["within_r2_mean"] = float(np.mean([r["within_r2"] for r in per_day_within(
                D, [e2(p) for p in ps], ps, [b2s[s] for s in SEEDS_B])]))
            row["within_times_selected"] = sum(x["selected"] == c for x in sel_b)
            if c.startswith("C"):
                t = S.within_test(ee, e2_b2)
                sec.append({"condition": c, "protocol": "within", "baseline": "B2", **t})
        board.append(row)
    ph = holm([r["p_one_sided"] for r in sec])
    for r, p in zip(sec, ph):
        r["p_holm"] = float(p)
        r["significant"] = bool(p < 0.05)
    A["leaderboard"], A["secondary"] = board, sec
    C.progress(4, 8, "stage")
    # ---------------- H3 cube features
    h3 = []
    for learner, f1, f1s, f3 in (("PLSR", "C1-plsr-prep-F1", "C7-plsr-F1s", "C7-plsr-F3"),
                                 ("SVR", "C2a-svr-linear-F1", "C7-svr-F1s", "C7-svr-F3")):
        for ref in (f1, f1s):
            for prot in ("lodo", "within"):
                if (f3, prot) in e2_cache and (ref, prot) in e2_cache:
                    fn = S.lodo_test if prot == "lodo" else S.within_test
                    h3.append({"learner": learner, "test": f"F3 vs {'F1' if ref == f1 else 'F1s'}", "protocol": prot,
                               **fn(e2_cache[(f3, prot)], e2_cache[(ref, prot)])})
    if h3:
        for r, p in zip(h3, holm([r["p_one_sided"] for r in h3])):
            r["p_holm"] = float(p)
            r["significant"] = bool(p < 0.05)
    A["H3"] = {"tests": h3, "supported": any(sum(r["significant"] for r in h3 if r["learner"] == L) == 4
                                             for L in ("PLSR", "SVR"))}
    # B4 size only for reference
    C.progress(5, 8, "stage")
    # ---------------- literature family L
    lit = []
    for prot in ("lodo", "within"):
        def e2r(name, fam):
            if prot == "lodo":
                return e2(D.oof(name, prot, 0, fam))
            return np.mean([e2(D.oof(name, prot, s, fam)) for s in SEEDS_B], 0)
        fn = S.lodo_test if prot == "lodo" else S.within_test
        ref_c1 = e2_cache[("C1-plsr-prep", prot)]
        try:
            lit.append({"hypothesis": "H4", "test": "C2a(MSC) vs C1(SNV)", "protocol": prot,
                        **fn(e2r("C2a-svr-linear", "msc"), e2r("C1-plsr-prep", "snv"))})
        except KeyError:
            pass
        # H5: best of C3a/C3b per fold by inner score (no outer information), vs C1
        e2s = []
        for s in ((0,) if prot == "lodo" else SEEDS_B):
            ca, cb = D.cond("C3a-gpr", prot, s), D.cond("C3b-local-plsr", prot, s)
            p = np.zeros(250)
            for k in range(5):
                src = ca if ca[k][0] <= cb[k][0] else cb
                p[src[k][2]] = src[k][3]
            e2s.append(e2(p))
        lit.append({"hypothesis": "H5", "test": "best of C3a/C3b vs C1", "protocol": prot, **fn(np.mean(e2s, 0), ref_c1)})
        lit.append({"hypothesis": "H6", "test": "C4c vs C1", "protocol": prot,
                    **fn(e2_cache[("C4c-cars-plsr", prot)], ref_c1)})
    la = [r for r in lit if r["protocol"] == "lodo"]
    for r, p in zip(la, holm([r["p_one_sided"] for r in la])):
        r["p_holm"] = float(p)
        r["supported"] = bool(p < 0.05)
    lw = [r for r in lit if r["protocol"] == "within"]
    for r, p in zip(lw, holm([r["p_one_sided"] for r in lw])):
        r["p_holm"] = float(p)
        r["supported"] = bool(p < 0.05)
    A["literature"] = lit
    C.progress(6, 8, "stage")
    # ---------------- replacement bars (§9) and seed spread
    hd = A["lodo"]["headline_per_day"]
    bar1 = [r["rmse"] <= 0.5 * r["sd_day"] for r in hd]
    bar2 = [r["within_r2"] >= 0.75 for r in A["within"]["headline_per_day"]]
    rpd = A["lodo"]["headline_overall"]["rpd"]
    A["bars"] = {"bar1_days_met": int(sum(bar1)), "bar2_days_met": int(sum(bar2)), "pooled_rpd": rpd,
                 "bar3_met": bool(rpd >= 3), "necessary_met": bool(h1["supported"] and h2["supported"]),
                 "replacement": bool(h1["supported"] and h2["supported"] and all(bar1) and all(bar2) and rpd >= 3),
                 "screening": bool(sum(bar2) >= 3 and h2["supported"] and not all(bar1)),
                 "sel_needed_lodo": A["lodo"]["headline_overall"]["sep"] / 2}
    seedspread = {}
    for c in STOCH:
        if all((c, "lodo", s) in D.fits for s in (0, 1, 2)):
            v = [C.rmse(y, np.array(D.fits[(c, "lodo", s)]["oof"])) for s in (0, 1, 2)]
            seedspread[c] = {"lodo_rmse_seeds": v, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
    A["seed_spread"] = seedspread
    # ---------------- sensitivity (reported, no decisions)
    sens = {}
    copies = np.zeros(250, bool)
    _, _, X0, _ = C.load_csv()
    _, inv, cnt = np.unique(X0, axis=0, return_inverse=True, return_counts=True)
    copies = cnt[inv.ravel()] > 1
    for c0, c1 in (("C1-plsr-prep", "C1-plsr-prep-F1"), ("C2a-svr-linear", "C2a-svr-linear-F1")):
        for prot in ("lodo", "within"):
            if (c1, prot) in e2_cache:
                a, b = e2_cache[(c0, prot)], e2_cache[(c1, prot)]
                sens[f"{c1}_vs_{c0}_{prot}"] = {"rmse_F0_all": float(np.sqrt(a.mean())), "rmse_F1_all": float(np.sqrt(b.mean())),
                                                "rmse_F0_no_copies": float(np.sqrt(a[~copies].mean())),
                                                "rmse_F1_no_copies": float(np.sqrt(b[~copies].mean()))}
    # the audit's 5 flagged rows, same recipe as audit/audit.py: SNV, PCA(10), Hotelling T2 > 23.21 (chi2_10, 99%)
    from sklearn.decomposition import PCA
    snv = (X0 - X0.mean(1, keepdims=True)) / X0.std(1, keepdims=True)
    pc = PCA(10, random_state=0).fit(snv)
    t2 = ((pc.transform(snv) ** 2) / pc.explained_variance_).sum(1)
    out_ids = [int(i) for i in np.where(t2 > 23.21)[0]]
    sens["outlier_rows_used"] = out_ids
    ea, eb = e2(auto_a), e2(b1_a)
    interior, ends = np.isin(day, [2, 3, 4]), np.isin(day, [1, 5])
    sens["lodo_interior_days"] = {"headline_rmse": float(np.sqrt(ea[interior].mean())), "b1_rmse": float(np.sqrt(eb[interior].mean()))}
    sens["lodo_end_days"] = {"headline_rmse": float(np.sqrt(ea[ends].mean())), "b1_rmse": float(np.sqrt(eb[ends].mean()))}
    no11 = day != 5
    sens["lodo_without_day11"] = {"headline_rmse": float(np.sqrt(ea[no11].mean())), "b1_rmse": float(np.sqrt(eb[no11].mean()))}
    if out_ids:
        keep = ~np.isin(np.arange(250), out_ids)
        sens["lodo_without_outliers"] = {"headline_rmse": float(np.sqrt(ea[keep].mean())), "b1_rmse": float(np.sqrt(eb[keep].mean()))}
        sens["within_without_outliers_log_ratio"] = float(np.mean([np.log(e2_auto_b[keep & (day == d)].mean() / e2_b2[keep & (day == d)].mean()) for d in range(1, 6)]))
    A["sensitivity"] = sens
    C.progress(7, 8, "stage")
    # ---------------- tables
    write_table("label_check.csv", A["label_check"])
    write_table("headline_lodo_per_day.csv", hd)
    write_table("headline_within_per_day.csv", A["within"]["headline_per_day"])
    write_table("b1_within_per_day.csv", A["within"]["b1_per_day"])
    write_table("selection.csv", [dict(x, protocol="lodo") for x in sel_a] + [dict(x, protocol="within") for x in sel_b])
    write_table("hypotheses_primary.csv", [{"hypothesis": "H1", **{k: v for k, v in h1.items()}},
                                           {"hypothesis": "H2", **{k: v for k, v in h2.items()}}])
    write_table("leaderboard_not_for_choosing.csv", board)
    write_table("secondary_family.csv", sec)
    if h3:
        write_table("h3_cube_features.csv", h3)
    write_table("literature_family.csv", lit)
    write_table("bars.csv", [A["bars"]])
    json.dump(A, open(os.path.join(C.OUTPUTS, "analysis.json"), "w"), indent=1, default=float)
    figures(D, A, auto_a, b1_a, auto_b, b2s, S)
    # ---------------- flattened metrics for the ledger
    flat = {}

    def walk(pref, v):
        if isinstance(v, dict):
            for k, x in v.items():
                walk(f"{pref}.{k}" if pref else k, x)
        elif isinstance(v, list):
            for i, x in enumerate(v):
                key = x.get("condition") or x.get("day") if isinstance(x, dict) else None
                walk(f"{pref}[{key or i}]" + (f"[{x.get('protocol')}]" if isinstance(x, dict) and "protocol" in x else ""), x)
        elif isinstance(v, (bool, np.bool_)):
            flat[pref] = float(v)
        elif isinstance(v, (int, float, np.floating, np.integer)):
            flat[pref] = float(v)
    walk("", A)
    C.write_run_files(flat)
    print(json.dumps({"H1": h1, "H2": h2, "bars": A["bars"], "H3": A["H3"]["supported"]}, indent=1, default=float))
    C.progress(8, 8, "stage")


def figures(D, A, auto_a, b1_a, auto_b, b2s, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    y, day = D.y, D.day
    cols = plt.cm.viridis(np.linspace(0, 0.9, 5))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
    for a, p, t in ((ax[0], auto_a, "Leave-one-day-out (headline)"), (ax[1], np.mean([auto_b[s] for s in SEEDS_B], 0),
                                                                        "Within-day CV (headline, mean of 3 repeats)")):
        for d in range(1, 6):
            m = day == d
            a.scatter(y[m], p[m], s=12, color=cols[d - 1], label=C.DAY_NAMES[d])
        lim = [0, 0.95]
        a.plot(lim, lim, "k--", lw=0.8)
        a.set_xlabel("oven dry matter (g/g)"); a.set_ylabel("predicted (g/g)"); a.set_title(t, fontsize=10)
    ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "pred_vs_obs.png"), dpi=130); plt.close(fig)
    # per-day RMSE with intervals
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    e2 = lambda p: (p - y) ** 2
    series_a = [("headline", auto_a), ("B1", b1_a), ("B3", D.oof("B3-plsr-plain", "lodo"))]
    series_b = [("headline", None), ("B1", "B1-day-classifier"), ("B2", "B2"), ("B3", "B3-plsr-plain")]
    x = np.arange(5)
    for i, (lab, p) in enumerate(series_a):
        e = e2(p); mid = np.sqrt(S.day_mse(e)); lo, hi = S.day_rmse_ci(e)
        ax[0].errorbar(x + (i - 1) * 0.2, mid, yerr=[mid - lo, hi - mid], fmt="o", capsize=3, label=lab)
    for i, (lab, c) in enumerate(series_b):
        if lab == "headline":
            e = np.mean([e2(auto_b[s]) for s in SEEDS_B], 0)
        elif lab == "B2":
            e = np.mean([e2(b2s[s]) for s in SEEDS_B], 0)
        else:
            e = np.mean([e2(D.oof(c, "within", s)) for s in SEEDS_B], 0)
        mid = np.sqrt(S.day_mse(e)); lo, hi = S.day_rmse_ci(e)
        ax[1].errorbar(x + (i - 1.5) * 0.18, mid, yerr=[mid - lo, hi - mid], fmt="o", capsize=3, label=lab)
    for a, t in ((ax[0], "Held-out day RMSE (leave-one-day-out)"), (ax[1], "Per-day RMSE (within-day CV)")):
        a.set_xticks(x, [C.DAY_NAMES[d] for d in range(1, 6)]); a.set_yscale("log"); a.set_ylabel("RMSE (g/g)")
        a.set_title(t, fontsize=10); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "per_day_rmse.png"), dpi=130); plt.close(fig)
    # within-day residual scatter
    fig, ax = plt.subplots(1, 5, figsize=(16, 3.4))
    for d in range(1, 6):
        m = day == d
        for s in SEEDS_B:
            ax[d - 1].scatter((y - b2s[s])[m], (auto_b[s] - b2s[s])[m], s=8, alpha=0.6)
        lim = np.abs((y - b2s[0])[m]).max() * 1.1
        ax[d - 1].plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
        ax[d - 1].axhline(0, color="grey", lw=0.5)
        ax[d - 1].set_title(C.DAY_NAMES[d], fontsize=10); ax[d - 1].set_xlabel("y - day mean")
    ax[0].set_ylabel("prediction - day mean")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "within_day_residuals.png"), dpi=130); plt.close(fig)
    # leaderboard
    b = [r for r in A["leaderboard"] if "lodo_rmse" in r]
    b.sort(key=lambda r: r["lodo_rmse"])
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([f"{r['condition']} (sel {r.get('lodo_times_selected', 0)}/5)" for r in b], [r["lodo_rmse"] for r in b])
    ax.invert_yaxis(); ax.set_xlabel("pooled leave-one-day-out RMSE (g/g) — descriptive, not for choosing")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "leaderboard_lodo.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
