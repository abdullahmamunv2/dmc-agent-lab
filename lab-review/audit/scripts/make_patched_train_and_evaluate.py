"""Copy the team's train_and_evaluate.py to lab-review/audit/repro/ and apply only the patches it needs to run here.
Writes the unified diff to repro/train_and_evaluate.patch."""
import os, difflib, json
ROOT = os.path.expanduser("~/dmc-agent-labrun")
DST = os.path.join(ROOT, "lab-review/audit/repro"); os.makedirs(DST, exist_ok=True)
src = open(os.path.join(ROOT, "train_and_evaluate.py")).read()
new = src
edits = [
    # P0 paths: the copy lives in lab-review/, so point WORKSPACE_ROOT at the project root
    ('WORKSPACE_ROOT = os.path.normpath(os.path.dirname(__file__))', 'WORKSPACE_ROOT = os.path.expanduser("~/dmc-agent-labrun")  # PATCH P0: copy lives under lab-review/'),
    # P1 split-ID lookup
    ('sp_df = pd.read_csv(split_csv).set_index("Mush No").loc[df["Mush No"]].reset_index()',
     'sp_df = pd.read_csv(split_csv).set_index("Mush No").loc[df["Mush No"].astype(str).str.replace("M", "", regex=False).astype(int)].reset_index()  # PATCH P1'),
    # P2 record the printed metrics
    ('        results_table.append({"model": name, "split": "Prediction/Test", "n": len(y_tst), **m_tst})',
     '        results_table.append({"model": name, "split": "Prediction/Test", "n": len(y_tst), **m_tst})\n'
     '        _rec(name, m_cal, m_val, m_tst)  # PATCH P2'),
    ('def main():', 'def _rec(name, *ms):  # PATCH P2: write printed metrics to $RUN_DIR/metrics.json\n'
     '    import json as _j\n    p = os.path.join(os.environ.get("RUN_DIR", "."), "metrics.json")\n'
     '    d = _j.load(open(p)) if os.path.exists(p) else {}\n'
     '    tag = name.split(" ")[0].lower().replace("-", "")\n'
     '    for part, m in zip(["cal", "val", "test"], ms):\n'
     '        for k in ["r2", "rmse", "rpd", "mae"]: d[f"{tag}_{part}_{k}"] = m[k]\n'
     '    _j.dump(d, open(p, "w"), indent=1)\n\ndef main():'),
]
log = []
for old, rep in edits:
    n = new.count(old); log.append({"old": old[:70], "found": n}); assert n == 1, old
    new = new.replace(old, rep)
open(os.path.join(DST, "train_and_evaluate_patched.py"), "w").write(new)
diff = "".join(difflib.unified_diff(src.splitlines(True), new.splitlines(True), "train_and_evaluate.py", "lab-review/audit/repro/train_and_evaluate_patched.py"))
open(os.path.join(DST, "train_and_evaluate.patch"), "w").write(diff)
rd = os.environ.get("RUN_DIR")
if rd: json.dump({"n_patches": len(edits), "diff_lines": diff.count("\n")}, open(os.path.join(rd, "metrics.json"), "w"))
print(json.dumps(log, indent=1)); print(diff)
