"""Critic rerun 1: re-execute the Engineer's analysis from the saved fits into critic/outputs_rerun/ (never
touching outputs/), then compare it exactly with outputs/, and independently compare outputs/ with
_clean_rerun/outputs/ (every fit, table and analysis.json). Writes $RUN_DIR/metrics.json.
"""
import sys, os, json, glob, csv
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import common as C
OUT = os.path.join(HERE, "outputs_rerun")
os.makedirs(OUT, exist_ok=True)
C.OUTPUTS = OUT                     # analysis writes here; it still reads C.FITS = outputs/fits (unchanged)
import numpy as np
import analysis


def flat(o, pre=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flat(v, f"{pre}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from flat(v, f"{pre}[{i}]")
    else:
        yield pre, o


def cmp_json(a, b, skip=("seconds", "mean_inner_fit_seconds")):
    fa, fb = dict(flat(a)), dict(flat(b))
    if set(fa) != set(fb):
        return False, float("inf"), len(set(fa) ^ set(fb))
    mx, ndiff = 0.0, 0
    for k in fa:
        if any(k.endswith("/" + s) for s in skip):
            continue
        x, y = fa[k], fb[k]
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            if not (x == y or (np.isnan(x) and np.isnan(y))):
                ndiff += 1
                mx = max(mx, abs(x - y))
        elif x != y:
            ndiff += 1
    return ndiff == 0, mx, ndiff


def cmp_csv(p, q):
    A = list(csv.reader(open(p))); Bq = list(csv.reader(open(q)))
    if len(A) != len(Bq):
        return False, float("inf")
    mx, same = 0.0, True
    for r, s in zip(A, Bq):
        if len(r) != len(s):
            return False, float("inf")
        for x, y in zip(r, s):
            if x == y:
                continue
            try:
                d = abs(float(x) - float(y))
                if not (np.isnan(float(x)) and np.isnan(float(y))):
                    mx = max(mx, d); same = False
            except ValueError:
                same = False
    return same, mx


analysis.main()
print("RUN_PROGRESS 1/3 step", flush=True)
m = {}
# (a) my analysis rerun vs the Engineer's outputs
a_ok, a_mx, a_nd = cmp_json(json.load(open(os.path.join(OUT, "analysis.json"))),
                            json.load(open(os.path.join(ROOT, "outputs", "analysis.json"))))
tabs = sorted(glob.glob(os.path.join(ROOT, "outputs", "tables", "*.csv")))
t_same, t_mx = 0, 0.0
for t in tabs:
    q = os.path.join(OUT, "tables", os.path.basename(t))
    s, mx = cmp_csv(t, q) if os.path.exists(q) else (False, float("inf"))
    t_same += s; t_mx = max(t_mx, mx)
m.update(rerun_analysis_json_identical=float(a_ok), rerun_analysis_json_ndiff=a_nd, rerun_analysis_json_maxdiff=a_mx,
         rerun_tables_n=len(tabs), rerun_tables_identical=t_same, rerun_tables_maxdiff=t_mx)
print("RUN_PROGRESS 2/3 step", flush=True)
# (b) independent check of outputs/ vs _clean_rerun/outputs/
CL = os.path.join(ROOT, "_clean_rerun", "outputs")
fits = sorted(glob.glob(os.path.join(ROOT, "outputs", "fits", "*.json")))
f_same, f_mx, f_missing = 0, 0.0, 0
for f in fits:
    q = os.path.join(CL, "fits", os.path.basename(f))
    if not os.path.exists(q):
        f_missing += 1; continue
    s, mx, _ = cmp_json(json.load(open(f)), json.load(open(q)))
    f_same += s; f_mx = max(f_mx, mx)
c_same, c_mx = 0, 0.0
for t in tabs:
    q = os.path.join(CL, "tables", os.path.basename(t))
    s, mx = cmp_csv(t, q) if os.path.exists(q) else (False, float("inf"))
    c_same += s; c_mx = max(c_mx, mx)
ca_ok, ca_mx, _ = cmp_json(json.load(open(os.path.join(ROOT, "outputs", "analysis.json"))),
                           json.load(open(os.path.join(CL, "analysis.json"))))
extra_clean = len(set(map(os.path.basename, glob.glob(os.path.join(CL, "fits", "*.json")))) - set(map(os.path.basename, fits)))
m.update(clean_fits_n=len(fits), clean_fits_identical=f_same, clean_fits_missing=f_missing, clean_fits_maxdiff=f_mx,
         clean_fits_extra=extra_clean, clean_tables_identical=c_same, clean_tables_maxdiff=c_mx,
         clean_analysis_identical=float(ca_ok), clean_analysis_maxdiff=ca_mx)
for k, v in m.items():
    print(k, v)
print("RUN_PROGRESS 3/3 step", flush=True)
rd = os.environ.get("RUN_DIR")
if rd:
    p = os.path.join(rd, "metrics.json")
    old = json.load(open(p)) if os.path.exists(p) else {}
    old.update({k: float(v) for k, v in m.items() if np.isfinite(float(v))})
    json.dump(old, open(p, "w"), indent=1)
