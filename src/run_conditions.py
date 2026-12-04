"""Run the fixed list of fit conditions from src/conditions.py (a plain Python driver, no xargs).

    .venv/bin/python -I src/run_conditions.py [--wave 1|2] [--jobs 8] [--only NAME[,NAME...]] [--protocol lodo|within]

Each condition (one line of conditions.py = one name/protocol/seed) runs as its own single-threaded
process, at most --jobs at once, started in the fixed list order. Each one is recorded on its own:
log in outputs/logs/<name>__<protocol>__s<seed>.log, metrics in <RUN_DIR>/<name>__<protocol>__s<seed>/metrics.json
when run under the ledger. A failing condition is recorded as failed and does not stop the others or the
merged $RUN_DIR/metrics.json (keys "<condition>.<metric>", plus "<condition>.ok" = 1 or 0).
Exit status is 1 if any condition failed, so ./run_all.sh still stops at a failure.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import argparse, json, subprocess, time
import conditions

ap = argparse.ArgumentParser()
ap.add_argument("--wave", type=int)
ap.add_argument("--jobs", type=int, default=8)
ap.add_argument("--only")
ap.add_argument("--protocol")
a = ap.parse_args()

todo = [c for c in conditions.all_conditions()
        if (a.wave is None or conditions.wave(c) == a.wave)
        and (a.only is None or c[0] in a.only.split(","))
        and (a.protocol is None or c[2] == a.protocol)]
base = os.environ.get("RUN_DIR") or ""
os.makedirs(os.path.join(C.OUTPUTS, "logs"), exist_ok=True)
py = sys.executable
running, status, t0 = [], {}, time.time()
queue = list(todo)
while queue or running:
    while queue and len(running) < a.jobs:
        name, meth, prot, feat, seed = queue.pop(0)
        key = f"{name}__{prot}__s{seed}"
        env = dict(os.environ)
        env["RUN_DIR"] = os.path.join(base, key) if base else ""
        log = open(os.path.join(C.OUTPUTS, "logs", key + ".log"), "w")
        p = subprocess.Popen([py, "-I", os.path.join(C.ROOT, "src", "fit.py"), "--name", name, "--method", meth,
                              "--protocol", prot, "--features", feat, "--seed", str(seed)],
                             cwd=C.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        running.append((key, p, log, time.time()))
    for item in list(running):
        key, p, log, ts = item
        if p.poll() is not None:
            log.close()
            status[key] = {"ok": p.returncode == 0, "seconds": time.time() - ts}
            print(f"{'done' if p.returncode == 0 else 'FAILED'} {key} ({time.time() - ts:.0f} s)", flush=True)
            running.remove(item)
            C.progress(len(status), len(todo), "condition")
    time.sleep(0.5)

merged = {}
for key, s in status.items():
    merged[f"{key}.ok"] = float(s["ok"])
    merged[f"{key}.wall_seconds"] = s["seconds"]
    mf = os.path.join(base, key, "metrics.json") if base else ""
    if mf and os.path.exists(mf):
        for k, v in json.load(open(mf)).items():
            merged[f"{key}.{k}"] = v
json.dump(status, open(os.path.join(C.OUTPUTS, "logs", f"conditions_status_wave{a.wave or 'all'}.json"), "w"), indent=1)
C.write_run_files(merged, extra_env=False)
print(f"{sum(s['ok'] for s in status.values())}/{len(status)} conditions ok in {time.time() - t0:.0f} s")
sys.exit(0 if all(s["ok"] for s in status.values()) else 1)
