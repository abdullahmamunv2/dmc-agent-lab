"""Declared sensitivity (Lumi's decision, 28 Nov 2026): Protocol A, all 9 candidates, twin groups rebuilt at the
audit's four-nines r on raw spectra (holdout unchanged), seeds given by --seeds. Same search, budget and code as the
main runs. Reported separately; never feeds the selection. One ledger run; per-(model, seed) results in sub/."""
import os, sys, json, time, argparse, runpy
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from scipy.sparse.csgraph import connected_components
ap = argparse.ArgumentParser(); ap.add_argument("--twin-r", type=float, required=True)
ap.add_argument("--seeds", default="0,1"); ap.add_argument("--jobs", type=int, default=4); a = ap.parse_args()
RUN_DIR = os.environ.get("RUN_DIR", "."); SUB = os.path.join(RUN_DIR, "sub"); os.makedirs(SUB, exist_ok=True)
seeds = [int(s) for s in a.seeds.split(",")]
d = dev_set()
_, X_all, _, _ = load_raw(); C = np.corrcoef(X_all); np.fill_diagonal(C, 0)
_, g_all = connected_components((C > a.twin_r).astype(int), directed=False)
is_ho = load_frozen()["is_ho"]
assert len(np.intersect1d(g_all[is_ho], g_all[~is_ho])) == 0
d["groups"] = g_all[~is_ho]
print("largest group", np.bincount(d["groups"]).max(), flush=True)

def task(m, s):
    oof, chosen = run_cv(m, "A", s, d, n_jobs=1, progress=False)
    M = clean(cv_metrics(oof, "A")); out = os.path.join(SUB, f"{m}_s{s}"); os.makedirs(out, exist_ok=True)
    write_json(os.path.join(out, "metrics.json"), M); oof.to_csv(os.path.join(out, "oof.csv"), index=False)
    write_json(os.path.join(out, "chosen.json"), chosen)
    write_json(os.path.join(out, "meta.json"), dict(kind="sensitivity", method=m, seed=s, twin_r=a.twin_r, run_id=f"{os.environ.get('RUN_ID')}/sub/{m}_s{s}"))
    return m, s
tasks = [("cnn1d", s) for s in seeds] + [(m, s) for m in POOL if m != "cnn1d" for s in seeds]
from joblib import Parallel, delayed
done = 0
for res in Parallel(n_jobs=a.jobs, return_as="generator_unordered")(delayed(task)(m, s) for m, s in tasks):
    done += 1; print(f"RUN_PROGRESS {done}/{len(tasks)} model-seed  ({res})", flush=True)
sys.argv = ["sens_summary.py", SUB]
runpy.run_path(os.path.join(os.path.dirname(__file__), "sens_summary.py"), run_name="__main__")
