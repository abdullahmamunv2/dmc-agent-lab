"""Analysis run (PROTOCOL.md §5, §8, §10): reads the ledger's 90 CV runs, applies the selection rule by code,
runs the comparison and within-block tests, writes frozen/selected.json, out/analysis.json, out/tables.md."""
import os, sys, glob, json
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from scipy.stats import t as tdist

RUN_DIR = os.environ.get("RUN_DIR", "."); OUT = os.path.join(EXP, "out"); os.makedirs(OUT, exist_ok=True)
B_BOOT = SET["tests"]["bootstrap_resamples"]; B_FLIP = SET["tests"]["signflip_resamples"]
ALPHA = SET["thresholds"]["alpha_familywise"]; SMALL = SET["thresholds"]["smallest_rmse_difference_dm_points"] / 100
RATIO = SET["tests"]["corrected_cv_ratio_test_over_train"]
M, R = {}, {}

# ---- ledger
runs = {}
for mp in sorted(glob.glob(os.path.join(EXP, "runs", "*", "meta.json"))):
    meta = json.load(open(mp)); dr = os.path.dirname(mp)
    if meta.get("kind") != "cv" or not os.path.exists(os.path.join(dr, "metrics.json")):
        continue
    runs[(meta["protocol"], meta["method"], meta["seed"])] = dict(dir=dr, id=meta["run_id"], meta=meta,
                                                                  metrics=json.load(open(os.path.join(dr, "metrics.json"))))
INTERIM = "--interim" in sys.argv  # descriptive only: never writes frozen/selected.json, never feeds the holdout
missing = [(p, m, s) for p in "AB" for m in POOL for s in range(5) if (p, m, s) not in runs]
if missing and not INTERIM:
    raise SystemExit(f"missing runs: {missing}")
P = [m for m in POOL if all((p, m, s) in runs for p in "AB" for s in range(5))]
TAG = "interim_" if INTERIM else ""
M["n_candidates_complete"] = len(P)
print("candidates with all 10 runs:", P, flush=True)
d = dev_set(); sha = d["data_sha256"]
bad = [k for k, v in runs.items() if v["meta"]["data_sha256"] != sha]
assert not bad, bad
R["run_ids"] = {f"{p}-{m}-s{s}": runs[(p, m, s)]["id"] for (p, m, s) in runs}
print("RUN_PROGRESS 1/6 step", flush=True)

def read_oof(r):
    df = pd.read_csv(os.path.join(r["dir"], "oof.csv"))
    if not r["meta"].get("ids_fixed"):
        # runs started before the ID fix labelled dev position j as "M{j+1}"; X, y, block, groups were right
        df["id"] = [d["ids"][int(s[1:]) - 1] for s in df["id"]]
    return df

def oof(p, m):
    return pd.concat([read_oof(runs[(p, m, s)]) for s in range(5)])

def seedavg(p, m):
    g = oof(p, m).groupby("id").agg(y=("y", "first"), pred=("pred", "mean"), oracle=("oracle", "mean"),
                                     block=("block", "first"), group=("group", "first"))
    return g.loc[d["ids"]]  # dev order

# ---- Protocol A per-fold vectors
rA = {m: np.array([runs[("A", m, s)]["metrics"][f"rmse_fold_{k}"] for s in range(5) for k in range(5)]) for m in P}
J = 25
def seA(m, b):
    return float(np.sqrt((1 / J + RATIO) * np.var(rA[m] - rA[b], ddof=1))) if m != b else 0.0
tcrit = tdist.ppf(0.975, J - 1)
for m in P:
    v = rA[m]; half = tcrit * np.sqrt((1 / J + RATIO) * np.var(v, ddof=1))
    M[f"A_{m}_rmse_mean"] = v.mean(); M[f"A_{m}_rmse_ci_lo"] = v.mean() - half; M[f"A_{m}_rmse_ci_hi"] = v.mean() + half
    M[f"A_{m}_rmse_fold_sd"] = v.std(ddof=1)
    M[f"A_{m}_rmse_mean_dm"] = 100 * v.mean()
    pooled = [runs[("A", m, s)]["metrics"]["rmse"] for s in range(5)]
    M[f"A_{m}_pooled_rmse_seed_min"] = min(pooled); M[f"A_{m}_pooled_rmse_seed_max"] = max(pooled)
    for s in range(5):
        M[f"A_{m}_pooled_rmse_seed{s}"] = pooled[s]
    for key in ["r2", "rpd", "rpd_within", "rmse_within", "rmse_blocks123"] + [f"rmse_block{b}" for b in BLOCKS] + [f"spearman_block{b}" for b in BLOCKS]:
        vals = [runs[("A", m, s)]["metrics"].get(key, np.nan) for s in range(5)]
        M[f"A_{m}_{key}_seedmean"] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
for key in ["rmse", "r2", "rmse_within", "rpd_within"] + [f"rmse_block{b}" for b in BLOCKS]:
    M[f"A_oracle_{key}_seedmean"] = float(np.mean([runs[("A", "mean", s)]["metrics"][f"oracle_{key}"] for s in range(5)]))

def select_A():
    mbar = {m: rA[m].mean() for m in P}; b = min(P, key=lambda m: mbar[m])
    el = [m for m in P if mbar[m] - mbar[b] <= seA(m, b)]
    return el[0], b, el

# ---- Protocol B per-fold vectors (seed-averaged per fold)
rB = {m: np.array([np.mean([runs[("B", m, s)]["metrics"][f"rmse_fold_{k}"] for s in range(5)]) for k in [2, 3, 4]]) for m in P}
def select_B():
    mbar = {m: rB[m].mean() for m in P}; b = min(P, key=lambda m: mbar[m])
    se = lambda m: float(np.std(rB[m] - rB[b], ddof=1) / np.sqrt(3)) if m != b else 0.0
    el = [m for m in P if mbar[m] - mbar[b] <= se(m)]
    return el[0], b, el
selA, bestA, elA = select_A(); selB, bestB, elB = select_B()
R["select_A"] = dict(selected=selA, best_mean=bestA, eligible=elA)
R["select_B"] = dict(selected=selB, best_mean=bestB, eligible=elB)
write_json(os.path.join(OUT if INTERIM else FROZEN, TAG + "selected.json"), {"select_A": selA, "select_B": selB, "best_mean_A": bestA, "best_mean_B": bestB,
                                                   "eligible_A": elA, "eligible_B": elB, "analysis_run": os.environ.get("RUN_ID")})
M["select_A_index_in_pool"] = POOL.index(selA); M["select_B_index_in_pool"] = POOL.index(selB)
print("selected A:", selA, "best", bestA, "eligible", elA, "| B:", selB, "best", bestB, "eligible", elB, flush=True)
print("RUN_PROGRESS 2/6 step", flush=True)

# ---- Protocol B leaderboard with bootstrap
SA = {m: seedavg("B", m) for m in P}
ref = SA["mean"]
W = cluster_weights(ref.block.values, ref.group.values, B_BOOT, 1)
it = ref.block.isin([2, 3, 4]).values
Wi = W * it[None, :]
for m in P:
    s = SA[m]
    for tag, mask, w in [("all", np.ones(len(s), bool), W), ("interior", it, Wi)]:
        r = rmse(s.y[mask], s.pred[mask]); bs = boot_rmse(s.y.values, s.pred.values, w)
        M[f"B_{m}_{tag}_rmse"] = r; M[f"B_{m}_{tag}_ci_lo"] = np.percentile(bs, 2.5); M[f"B_{m}_{tag}_ci_hi"] = np.percentile(bs, 97.5)
        M[f"B_{m}_{tag}_rmse_dm"] = 100 * r
    for k in BLOCKS:
        M[f"B_{m}_fold{k}_rmse_seedmean"] = float(np.mean([runs[("B", m, sd)]["metrics"][f"rmse_fold_{k}"] for sd in range(5)]))
    per = [runs[("B", m, sd)]["metrics"]["interior_rmse"] for sd in range(5)]
    M[f"B_{m}_interior_rmse_seed_min"] = min(per); M[f"B_{m}_interior_rmse_seed_max"] = max(per)
    for sd in range(5):
        M[f"B_{m}_interior_rmse_seed{sd}"] = per[sd]
    sm = summarize(s.y[it], s.pred[it], s.block[it])
    M[f"B_{m}_interior_rmse_within"] = sm["rmse_within"]; M[f"B_{m}_interior_rpd_within"] = sm["rpd_within"]
    for k in [2, 3, 4]:
        if f"spearman_block{k}" in sm:
            M[f"B_{m}_spearman_block{k}"] = sm[f"spearman_block{k}"]
print("RUN_PROGRESS 3/6 step", flush=True)

# ---- tests
def holm(ps):
    keys = sorted(ps, key=lambda k: ps[k]); out = {}; run = 0.0; n = len(ps)
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (n - i) * ps[k])); out[k] = run
    return out
pA = {}
def ctest(a, b):  # H1: a lower RMSE than b
    dd = rA[a] - rA[b]; se = np.sqrt((1 / J + RATIO) * np.var(dd, ddof=1))
    tt = dd.mean() / se; return dd.mean(), tt, float(tdist.cdf(tt, J - 1)), float(2 * tdist.sf(abs(tt), J - 1))
for o in (["ridge", "plsr", "krr", "svr", "rf", "gbm"] if "cnn1d" in P else []):
    md, tt, p1, p2 = ctest("cnn1d", o); k = f"C3_cnn1d_vs_{o}"
    M[f"{k}_diff"] = md; M[f"{k}_diff_dm"] = 100 * md; M[f"{k}_t"] = tt; M[f"{k}_p_onesided"] = p1; M[f"{k}_p_twosided"] = p2
    pA[k] = p1
for o in ["mean", "stage_clf"]:
    if selA != o and not (selA == "mean" and o == "stage_clf"):
        md, tt, p1, p2 = ctest(selA, o); k = f"C1_selected_vs_{o}"
        M[f"{k}_diff"] = md; M[f"{k}_diff_dm"] = 100 * md; M[f"{k}_t"] = tt; M[f"{k}_p_onesided"] = p1; pA[k] = p1
hA = holm(pA)
for k, v in hA.items():
    M[f"{k}_p_holm"] = v
c3 = "cnn1d" in P and all(hA[f"C3_cnn1d_vs_{o}"] < ALPHA and -M[f"C3_cnn1d_vs_{o}_diff"] >= SMALL for o in ["ridge", "plsr", "krr", "svr", "rf", "gbm"])
c1 = all(k in hA and hA[k] < ALPHA for k in ["C1_selected_vs_mean", "C1_selected_vs_stage_clf"])
M["C3_supported"] = int(c3); M["C1_supported"] = int(c1)

# C4 sign-flip, interior, seed-averaged
rng = np.random.default_rng(2)
pB = {}
for o in ["mean", "stage_clf"]:
    if selA == o:
        continue
    s, q = SA[selA][it], SA[o][it]
    dd = ((s.pred - s.y) ** 2 - (q.pred - q.y) ** 2).values
    obs = dd.mean(); S = rng.choice([-1.0, 1.0], size=(B_FLIP, len(dd)))
    p = (1 + np.sum((S * dd).mean(1) <= obs)) / (B_FLIP + 1)
    k = f"C4_selected_vs_{o}"; M[f"{k}_msediff"] = obs; M[f"{k}_p_onesided"] = p; pB[k] = p
    bs = boot_rmse(s.y.values, s.pred.values, Wi[:, it]) - boot_rmse(q.y.values, q.pred.values, Wi[:, it])
    M[f"{k}_rmse_diff"] = rmse(s.y, s.pred) - rmse(q.y, q.pred); M[f"{k}_ci_lo"] = np.percentile(bs, 2.5); M[f"{k}_ci_hi"] = np.percentile(bs, 97.5)
hB = holm(pB) if pB else {}
for k, v in hB.items():
    M[f"{k}_p_holm"] = v
M["C4_supported"] = int(len(hB) == 2 and all(v < ALPHA for v in hB.values()) and all(M[f"{k}_rmse_diff"] < 0 for k in hB))
# B descriptive CNN comparisons
for o in (["ridge", "plsr", "krr", "svr", "rf", "gbm"] if "cnn1d" in P else []):
    s, q = SA["cnn1d"][it], SA[o][it]
    bs = boot_rmse(s.y.values, s.pred.values, Wi[:, it]) - boot_rmse(q.y.values, q.pred.values, Wi[:, it])
    k = f"B_cnn1d_vs_{o}"; M[f"{k}_interior_rmse_diff"] = rmse(s.y, s.pred) - rmse(q.y, q.pred)
    M[f"{k}_ci_lo"] = np.percentile(bs, 2.5); M[f"{k}_ci_hi"] = np.percentile(bs, 97.5)
    for j, k2 in enumerate([2, 3, 4]):
        M[f"{k}_fold{k2}_diff"] = rB["cnn1d"][j] - rB[o][j]
print("RUN_PROGRESS 4/6 step", flush=True)

# C2 within-block, Protocol A seed-averaged
s = seedavg("A", selA)
WA = cluster_weights(s.block.values, s.group.values, B_BOOT, 3)
dd = ((s.pred - s.y) ** 2 - (s.oracle - s.y) ** 2).values
Dst = (WA @ dd) / WA.sum(1)
M["C2_D"] = dd.mean(); M["C2_D_ci_lo"] = np.percentile(Dst, 2.5); M["C2_D_ci_hi"] = np.percentile(Dst, 97.5)
pC = {"C2_D": (1 + np.sum(Dst >= 0)) / (B_BOOT + 1)}
M["C2_D_p_onesided"] = pC["C2_D"]
for b in BLOCKS:
    m = (s.block == b).values; yb, pb = s.y.values[m], s.pred.values[m]
    if np.std(pb) == 0:
        continue
    M[f"C2_spearman_block{b}"] = float(spearmanr(yb, pb).correlation)
    Wb = WA[:, m]; rr = []
    for w in Wb:
        ii = np.repeat(np.arange(m.sum()), w.astype(int))
        rr.append(spearmanr(yb[ii], pb[ii]).correlation if len(np.unique(pb[ii])) > 1 else np.nan)
    rr = np.array(rr)
    M[f"C2_spearman_block{b}_ci_lo"] = np.nanpercentile(rr, 2.5); M[f"C2_spearman_block{b}_ci_hi"] = np.nanpercentile(rr, 97.5)
    if b == 4:
        pC["C2_spearman_block4"] = (1 + np.sum(~(rr > 0))) / (B_BOOT + 1); M["C2_spearman_block4_p_onesided"] = pC["C2_spearman_block4"]
hC = holm(pC)
for k, v in hC.items():
    M[f"{k}_p_holm"] = v
M["C2_supported"] = int(all(v < ALPHA for v in hC.values()) and M["C2_D"] < 0)
sm = summarize(s.y, s.pred, s.block); so = summarize(s.y, s.oracle, s.block)
M["A_selected_seedavg_rmse"] = sm["rmse"]; M["A_selected_seedavg_rmse_within"] = sm["rmse_within"]
M["A_oracle_seedavg_rmse"] = so["rmse"]; M["A_oracle_seedavg_rmse_within"] = so["rmse_within"]
print("RUN_PROGRESS 5/6 step", flush=True)

# ---- usefulness (thresholds: planner's pick)
M["U1_value_dm"] = M[f"B_{selA}_interior_rmse_dm"]; M["U1_pass"] = int(M["U1_value_dm"] <= SET["thresholds"]["useful_U1_protocolB_interior_rmse_max_dm_points"])
M["U2_value_dm"] = 100 * M[f"A_{selA}_rmse_blocks123_seedmean"]; M["U2_pass"] = int(M["U2_value_dm"] <= SET["thresholds"]["useful_U2_fresh_blocks123_protocolA_rmse_max_dm_points"])
M["U3_pass"] = int(c1 and M["C2_supported"])
M["label_fruit_level_fresh_le_1dm"] = int(M["U2_value_dm"] <= 1.0)  # secondary label only (person, 28 Nov); never drives selection or verdict

# ---- tables
L = ["## Protocol A (25 folds = 5 seeds x 5; mean fold RMSE g/g with corrected 95% interval)", "",
     "| Model | mean fold RMSE | 95% interval | fold SD | pooled RMSE per seed (min-max) | R2 | RPD_within | RMSE within | RMSE blocks 1-3 | rho block 4 |", "|---|---|---|---|---|---|---|---|---|---|"]
for m in P:
    L.append(f"| {m} | {M[f'A_{m}_rmse_mean']:.4f} | {M[f'A_{m}_rmse_ci_lo']:.4f} to {M[f'A_{m}_rmse_ci_hi']:.4f} | {M[f'A_{m}_rmse_fold_sd']:.4f} | {M[f'A_{m}_pooled_rmse_seed_min']:.4f}-{M[f'A_{m}_pooled_rmse_seed_max']:.4f} | {M[f'A_{m}_r2_seedmean']:.4f} | {M[f'A_{m}_rpd_within_seedmean']:.4f} | {M[f'A_{m}_rmse_within_seedmean']:.4f} | {M[f'A_{m}_rmse_blocks123_seedmean']:.4f} | {M.get(f'A_{m}_spearman_block4_seedmean', float('nan')):.4f} |")
L.append(f"| block_mean_oracle (reference) | pooled {M['A_oracle_rmse_seedmean']:.4f} | | | | {M['A_oracle_r2_seedmean']:.4f} | {M['A_oracle_rpd_within_seedmean']:.4f} | {M['A_oracle_rmse_within_seedmean']:.4f} | | |")
L += ["", "## Protocol A per-block RMSE (mean over seeds)", "", "| Model | " + " | ".join(f"block {b}" for b in BLOCKS) + " |", "|---|---|---|---|---|---|"]
for m in P:
    L.append(f"| {m} | " + " | ".join(f"{M[f'A_{m}_rmse_block{b}_seedmean']:.4f}" for b in BLOCKS) + " |")
L.append("| block_mean_oracle | " + " | ".join(f"{M[f'A_oracle_rmse_block{b}_seedmean']:.4f}" for b in BLOCKS) + " |")
L += ["", "## Protocol B (leave one day out; seed-averaged predictions; 95% cluster bootstrap)", "",
      "| Model | interior RMSE (days 2-4) | 95% interval | per-seed interior (min-max) | day 2 | day 3 | day 4 | day 1 (extrap.) | day 5 (extrap.) | all-5 RMSE |", "|---|---|---|---|---|---|---|---|---|---|"]
for m in P:
    L.append(f"| {m} | {M[f'B_{m}_interior_rmse']:.4f} | {M[f'B_{m}_interior_ci_lo']:.4f} to {M[f'B_{m}_interior_ci_hi']:.4f} | {M[f'B_{m}_interior_rmse_seed_min']:.4f}-{M[f'B_{m}_interior_rmse_seed_max']:.4f} | " +
             " | ".join(f"{M[f'B_{m}_fold{k}_rmse_seedmean']:.4f}" for k in [2, 3, 4, 1, 5]) + f" | {M[f'B_{m}_all_rmse']:.4f} |")
open(os.path.join(OUT, TAG + "tables.md"), "w").write("\n".join(L) + "\n")
R["metrics"] = M
write_json(os.path.join(OUT, TAG + "analysis.json"), R)
write_json(os.path.join(RUN_DIR, "metrics.json"), clean(M))
print("\n".join(L)); print(json.dumps({k: v for k, v in M.items() if k.startswith(("C", "U", "select"))}, indent=1))
print("RUN_PROGRESS 6/6 step", flush=True)
