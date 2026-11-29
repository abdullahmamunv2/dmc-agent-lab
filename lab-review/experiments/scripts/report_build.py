"""Compile the final numbers of every stage into out/final_results.md (numbers only, each with its run id).
Waits until analysis, both permutations, holdout, ablation and the four-nines sensitivity have finished."""
import os, sys, glob, json, time
sys.path.insert(0, os.path.dirname(__file__))
from common import *
OUT = os.path.join(EXP, "out")

def latest(kind, **kw):
    best = None
    for mp in sorted(glob.glob(os.path.join(EXP, "runs", "*", "meta.json"))):
        m = json.load(open(mp)); dr = os.path.dirname(mp)
        if m.get("kind") == kind and all(m.get(k) == v for k, v in kw.items()) and os.path.exists(os.path.join(dr, "metrics.json")):
            best = (m, json.load(open(os.path.join(dr, "metrics.json"))))
    return best

def ready():
    return all([os.path.exists(os.path.join(OUT, "analysis.json")), latest("permutation", scheme="within_block"),
                latest("permutation", scheme="global"), latest("holdout"), latest("ablation"),
                os.path.exists(os.path.join(OUT, "sensitivity_four_nines.md"))])
t0 = time.time()
while not ready():
    print("RUN_PROGRESS 0/1 waiting-for-stages", flush=True)
    if time.time() - t0 > 40 * 3600:
        raise SystemExit("gave up")
    time.sleep(120)
A = json.load(open(os.path.join(OUT, "analysis.json"))); M = A["metrics"]; sel = A["select_A"]["selected"]; selB = A["select_B"]["selected"]
f = lambda v: "n/a" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))
L = ["# Final results (compiled by scripts/report_build.py from the ledger)", "",
     f"Selection rule (analysis run {A['run_ids'] and json.load(open(os.path.join(FROZEN, 'selected.json')))['analysis_run']}):",
     f"- Protocol A: best mean = {A['select_A']['best_mean']}; eligible within one corrected SE = {A['select_A']['eligible']}; **selected = {sel}**",
     f"- Protocol B: best mean = {A['select_B']['best_mean']}; eligible = {A['select_B']['eligible']}; selected = {selB}", "",
     open(os.path.join(OUT, "tables.md")).read(), "", "## Tests (one-sided; Holm within family)", "", "| Test | difference (g/g) | DM points | p | p Holm |", "|---|---|---|---|---|"]
for o in ["ridge", "plsr", "krr", "svr", "rf", "gbm"]:
    k = f"C3_cnn1d_vs_{o}"; L.append(f"| C3 cnn1d < {o} (A, corrected t) | {f(M.get(k + '_diff'))} | {f(M.get(k + '_diff_dm'))} | {f(M.get(k + '_p_onesided'))} | {f(M.get(k + '_p_holm'))} |")
for o in ["mean", "stage_clf"]:
    k = f"C1_selected_vs_{o}"; L.append(f"| C1 {sel} < {o} (A, corrected t) | {f(M.get(k + '_diff'))} | {f(M.get(k + '_diff_dm'))} | {f(M.get(k + '_p_onesided'))} | {f(M.get(k + '_p_holm'))} |")
for o in ["mean", "stage_clf"]:
    k = f"C4_selected_vs_{o}"; L.append(f"| C4 {sel} < {o} (B interior, sign-flip on squared errors; RMSE diff, 95% CI {f(M.get(k + '_ci_lo'))} to {f(M.get(k + '_ci_hi'))}) | {f(M.get(k + '_rmse_diff'))} | | {f(M.get(k + '_p_onesided'))} | {f(M.get(k + '_p_holm'))} |")
L.append(f"| C2 D = mean(e_model² − e_oracle²) < 0 (95% CI {f(M.get('C2_D_ci_lo'))} to {f(M.get('C2_D_ci_hi'))}) | {f(M.get('C2_D'))} | | {f(M.get('C2_D_p_onesided'))} | {f(M.get('C2_D_p_holm'))} |")
L.append(f"| C2 Spearman day 4 > 0 (95% CI {f(M.get('C2_spearman_block4_ci_lo'))} to {f(M.get('C2_spearman_block4_ci_hi'))}) | {f(M.get('C2_spearman_block4'))} | | {f(M.get('C2_spearman_block4_p_onesided'))} | {f(M.get('C2_spearman_block4_p_holm'))} |")
L += ["", f"Supported: C1 {M.get('C1_supported')}, C2 {M.get('C2_supported')}, C3 {M.get('C3_supported')}, C4 {M.get('C4_supported')} (1 = yes)",
      f"Usefulness (person's bar): U1 new-day {f(M.get('U1_value_dm'))} DM points (limit 3) pass={M.get('U1_pass')}; U2 fresh {f(M.get('U2_value_dm'))} DM points (limit 2) pass={M.get('U2_pass')}; U3 pass={M.get('U3_pass')}; secondary label 'fruit DM NIR level' (fresh ≤ 1 DM point) = {M.get('label_fruit_level_fresh_le_1dm')}", ""]
L += ["## Protocol B, CNN vs each (descriptive)", "", "| vs | interior RMSE diff | 95% CI |", "|---|---|---|"]
for o in ["ridge", "plsr", "krr", "svr", "rf", "gbm"]:
    k = f"B_cnn1d_vs_{o}"; L.append(f"| {o} | {f(M.get(k + '_interior_rmse_diff'))} | {f(M.get(k + '_ci_lo'))} to {f(M.get(k + '_ci_hi'))} |")
L += ["", "## Permutation test on the selected model (C5)", ""]
for sch in ["within_block", "global"]:
    m, pm = latest("permutation", scheme=sch)
    L.append(f"- {sch} (run {m['run_id']}, {m['n_perm']} permutations, model {m['method']}): observed pooled RMSE {f(pm['rmse_observed'])}; permuted mean {f(pm['perm_rmse_mean'])} (min {f(pm['perm_rmse_min'])}); p = {f(pm['p_value'])} (floor {f(pm['p_floor'])})")
hm, H = latest("holdout")
L += ["", f"## Holdout, opened once (run {hm['run_id']}; 50 rows, 10 per day; cluster-bootstrap 95% CI)", "",
      "| Model | RMSE | 95% CI | DM points | RMSE days 1-3 | R² | RPD_within |", "|---|---|---|---|---|---|---|"]
for m in POOL:
    L.append(f"| {m} | {f(H.get(m + '_rmse'))} | {f(H.get(m + '_rmse_ci_lo'))} to {f(H.get(m + '_rmse_ci_hi'))} | {f(H.get(m + '_rmse_dm'))} | {f(H.get(m + '_rmse_blocks123'))} | {f(H.get(m + '_r2'))} | {f(H.get(m + '_rpd_within'))} |")
L.append(f"| block_mean_oracle | {f(H.get('oracle_rmse'))} | | | | {f(H.get('oracle_r2'))} | |")
L += ["", f"Paired bootstrap, {sel} minus each (negative = {sel} better):", ""]
for o in POOL:
    k = f"diff_{sel}_vs_{o}"
    if k in H:
        L.append(f"- vs {o}: {f(H[k])} (95% CI {f(H[k + '_ci_lo'])} to {f(H[k + '_ci_hi'])}; one-sided p {f(H[k + '_p_onesided'])})")
am, AB = latest("ablation")
L += ["", f"## Ablation: {am['method']}, Protocol A seed 0, 6 audit outliers dropped from training (run {am['run_id']})", "",
      f"- pooled RMSE {f(AB.get('rmse'))}; folds " + ", ".join(f(AB.get(f'rmse_fold_{k}')) for k in range(5)), "",
      "## Sensitivity: Protocol A with four-nines twin groups (never feeds selection)", "", open(os.path.join(OUT, "sensitivity_four_nines.md")).read()]
open(os.path.join(OUT, "final_results.md"), "w").write("\n".join(L) + "\n")
write_json(os.path.join(os.environ.get("RUN_DIR", "."), "metrics.json"), {"compiled": 1})
print("\n".join(L))
