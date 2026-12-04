"""Map every number in the result tables to the file and key that backs it (outputs/number_index.csv).

    .venv/bin/python -I src/number_index.py
One row per numeric cell of outputs/tables/*.csv: table file, row key (first column value), column, value.
Also writes $RUN_DIR/metrics.json with a few counts when run under the ledger.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import csv, glob

rows = []
for f in sorted(glob.glob(os.path.join(C.OUTPUTS, "tables", "*.csv"))):
    rs = list(csv.DictReader(open(f)))
    if not rs:
        continue
    keycols = [k for k in ("condition", "hypothesis", "learner", "test", "day", "protocol", "seed", "fold") if k in rs[0]]
    for i, r in enumerate(rs):
        key = "|".join(f"{k}={r[k]}" for k in keycols) or f"row={i}"
        for col, v in r.items():
            try:
                float(v)
            except (TypeError, ValueError):
                continue
            if col in keycols:
                continue
            rows.append({"file": os.path.relpath(f, C.ROOT), "row": key, "column": col, "value": v})
out = os.path.join(C.OUTPUTS, "number_index.csv")
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["file", "row", "column", "value"], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} numbers indexed in {out}")
C.write_run_files({"n_numbers_indexed": len(rows)})
