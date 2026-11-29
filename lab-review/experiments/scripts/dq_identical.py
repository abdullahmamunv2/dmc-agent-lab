"""Data-quality check: rows whose spectra are byte-identical in the CSV text, with their dry matter."""
import os, sys, json, csv
sys.path.insert(0, os.path.dirname(__file__))
from common import *
RUN_DIR = os.environ.get("RUN_DIR", ".")
rows = list(csv.reader(open(DATA, newline="")))
hdr, body = [h.strip().lstrip("﻿") for h in rows[0]], rows[1:]
print("header first/last:", hdr[:2], hdr[-2:])
iid, idm = hdr.index("Mush No"), hdr.index("Dry matter")
spec_cols = [i for i in range(len(hdr)) if i not in (iid, idm)]
key = {}
for r in body:
    key.setdefault("|".join(r[i] for i in spec_cols), []).append((r[iid], r[idm]))
sets = [v for v in key.values() if len(v) > 1]
M = {"n_identical_sets": len(sets), "n_rows_in_identical_sets": sum(len(v) for v in sets)}
claimed = [["M18", "M19"], ["M77", "M78"], ["M88", "M89"], ["M175", "M176"], ["M230", "M231"], ["M248", "M249", "M250"]]
byid = {r[iid]: r for r in body}
out = []
for c in claimed:
    tag = "_".join(c)
    same = all("|".join(byid[x][i] for i in spec_cols) == "|".join(byid[c[0]][i] for i in spec_cols) for x in c)
    M[f"{tag}_byte_identical"] = int(same)
    dms = [float(byid[x][idm]) for x in c]
    for x, v in zip(c, dms):
        M[f"{tag}_dm_{x}"] = v
    M[f"{tag}_dm_range"] = max(dms) - min(dms)
    out.append({"ids": c, "byte_identical": same, "dm": dms})
found = sorted([[i for i, _ in v] for v in sets])
M["all_sets_match_claimed"] = int(sorted(sorted(s) for s in found) == sorted(sorted(s) for s in claimed))
ho = set(pd.read_csv(os.path.join(FROZEN, "holdout_ids.csv"))["Mush No"])
M["n_identical_rows_in_holdout"] = sum(i in ho for s in found for i in s)
write_json(os.path.join(RUN_DIR, "metrics.json"), M)
write_json(os.path.join(RUN_DIR, "identical_sets.json"), {"found": [[list(t) for t in v] for v in sets], "claimed_check": out})
print(json.dumps(M, indent=1)); print(found)
