"""Block until a protocol stage's inputs exist, so later stages can be queued in order.
--stage analysis: all 90 CV runs finished; permutation: frozen/selected.json; holdout: both permutation runs finished;
ablation: the holdout run finished. Gives up after --hours."""
import os, sys, glob, json, time, argparse
sys.path.insert(0, os.path.dirname(__file__))
from common import EXP, FROZEN, POOL
ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--hours", type=float, default=36); a = ap.parse_args()

def metas(kind):
    out = []
    for mp in glob.glob(os.path.join(EXP, "runs", "*", "meta.json")):
        m = json.load(open(mp))
        if m.get("kind") == kind and os.path.exists(os.path.join(os.path.dirname(mp), "metrics.json")):
            out.append(m)
    return out

def ready():
    if a.stage == "analysis":
        have = {(m["protocol"], m["method"], m["seed"]) for m in metas("cv")}
        n = sum((p, mm, s) in have for p in "AB" for mm in POOL for s in range(5)); return n >= 90, n, 90
    if a.stage == "permutation":
        return os.path.exists(os.path.join(FROZEN, "selected.json")), 0, 1
    if a.stage == "holdout":
        n = len({m["scheme"] for m in metas("permutation")}); return n >= 2, n, 2
    if a.stage == "ablation":
        n = len(metas("holdout")); return n >= 1, n, 1
    raise SystemExit(a.stage)

t0 = time.time()
while True:
    ok, n, tot = ready()
    print(f"RUN_PROGRESS {n}/{tot} waiting-for-inputs", flush=True)
    if ok:
        break
    if time.time() - t0 > a.hours * 3600:
        raise SystemExit("gave up waiting")
    time.sleep(60)
print("inputs ready", flush=True)
