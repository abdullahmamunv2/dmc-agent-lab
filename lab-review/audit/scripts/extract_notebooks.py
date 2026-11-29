"""Extract code cells and text outputs (no images) from the team's notebooks, read-only."""
import json, os, sys, hashlib

ROOT = os.path.expanduser("~/dmc-agent-labrun")
OUT = os.path.join(ROOT, "lab-review/audit/nb_extract")
os.makedirs(OUT, exist_ok=True)
metrics = {}
for nb in ["final_trial.ipynb", "Manual_training.ipynb"]:
    p = os.path.join(ROOT, nb)
    d = json.load(open(p))
    lines = []
    ncode = 0
    for i, c in enumerate(d["cells"]):
        src = "".join(c.get("source", []))
        lines.append(f"\n{'#'*100}\n# CELL {i} [{c['cell_type']}] id={c.get('id')} exec={c.get('execution_count')}\n{'#'*100}\n")
        if c["cell_type"] == "code":
            ncode += 1
            lines.append(src)
            for o in c.get("outputs", []):
                txt = ""
                if o.get("output_type") == "stream":
                    txt = "".join(o.get("text", []))
                elif o.get("output_type") in ("execute_result", "display_data"):
                    txt = "".join(o.get("data", {}).get("text/plain", []))
                elif o.get("output_type") == "error":
                    txt = o.get("ename", "") + ": " + o.get("evalue", "")
                if txt:
                    lines.append("\n# ---- OUTPUT ----\n" + "\n".join("#>> " + l for l in txt.splitlines()))
        else:
            lines.append("\n".join("# MD: " + l for l in src.splitlines()))
    open(os.path.join(OUT, nb.replace(".ipynb", "_extract.py.txt")), "w").write("\n".join(lines))
    metrics[nb.replace(".", "_") + "_n_cells"] = len(d["cells"])
    metrics[nb.replace(".", "_") + "_n_code_cells"] = ncode
    print(nb, len(d["cells"]), ncode, hashlib.sha256(open(p, "rb").read()).hexdigest())

# list the team's package tree
tree = []
for base, dirs, files in os.walk(ROOT):
    if any(s in base for s in [".venv", ".git", "lab-review", "__pycache__"]):
        continue
    for f in files:
        fp = os.path.join(base, f)
        tree.append(f"{os.path.getsize(fp):>9}  {os.path.relpath(fp, ROOT)}")
open(os.path.join(OUT, "tree.txt"), "w").write("\n".join(sorted(tree)))
rd = os.environ.get("RUN_DIR")
if rd:
    json.dump({k: v for k, v in metrics.items()}, open(os.path.join(rd, "metrics.json"), "w"))
