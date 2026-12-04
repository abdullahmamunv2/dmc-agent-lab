"""Stage 6: compare an original run of the pipeline with a clean-copy rerun (PLAN §13).

    .venv/bin/python -I src/compare.py <original_root> <clean_root>
Checks: input checksums identical; every file in splits/ and configs/ byte-identical; every fit's chosen
configuration and predictions, every table cell and every number in analysis.json exactly equal (tolerances
of §13 reported only if exact equality fails). Writes <original>/outputs/REPRODUCIBILITY-CHECK.md.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import csv, glob, json, math

orig, clean = (os.path.abspath(a) for a in sys.argv[1:3])
lines, n_files, n_same, diffs, maxdiff = [], 0, 0, [], 0.0


def leaves(v, p=""):
    if isinstance(v, dict):
        for k, x in v.items():
            yield from leaves(x, f"{p}.{k}")
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from leaves(x, f"{p}[{i}]")
    else:
        yield p, v


def cmp_values(tag, a, b):
    global maxdiff
    la, lb = dict(leaves(a)), dict(leaves(b))
    bad = []
    for k in sorted(set(la) | set(lb)):
        if k.endswith("seconds"):           # run times differ by nature; never compared or counted
            continue
        x, y = la.get(k, "<missing>"), lb.get(k, "<missing>")
        if x == y or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y)):
            continue
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            maxdiff = max(maxdiff, abs(x - y))
        bad.append((k, x, y))
    return bad


def check(rel, kind):
    global n_files, n_same
    fa, fb = os.path.join(orig, rel), os.path.join(clean, rel)
    n_files += 1
    if not os.path.exists(fb):
        diffs.append((rel, "missing in clean copy"))
        return
    if rel.endswith(".npz"):            # zip container holds write times: compare the arrays
        from splits import npz_content_sha256
        same = npz_content_sha256(fa) == npz_content_sha256(fb)
        bad = [] if same else [("arrays", "content differs", "")]
    elif kind == "bytes":
        same = C.sha256_file(fa) == C.sha256_file(fb)
        bad = [] if same else [("file", "sha256 differs", "")]
    elif kind == "json":
        bad = cmp_values(rel, json.load(open(fa)), json.load(open(fb)))
        bad = [d for d in bad if not d[0].endswith(".seconds") and not d[0].endswith("mean_inner_fit_seconds")
               and d[0] != ".seconds"]
    else:  # csv
        ra, rb = list(csv.reader(open(fa))), list(csv.reader(open(fb)))
        bad = cmp_values(rel, ra, rb)
    if bad:
        diffs.append((rel, bad[:5]))
    else:
        n_same += 1


groups = {"inputs": ["checksums/inputs.csv"],
          "splits+configs": sorted(os.path.relpath(f, orig) for f in glob.glob(f"{orig}/splits/*") + glob.glob(f"{orig}/configs/*.json")),
          "group file and masks": ["audit/mushroom_groups.csv", "audit/masks.npz", "features/pixel_samples.npz",
                                   "features/cube_features.npz"],
          "fits": sorted(os.path.relpath(f, orig) for f in glob.glob(f"{orig}/outputs/fits/*.json")),
          "tables": sorted(os.path.relpath(f, orig) for f in glob.glob(f"{orig}/outputs/tables/*.csv")),
          "analysis": ["outputs/analysis.json"]}
summary = []
for g, files in groups.items():
    before = (n_files, n_same)
    for rel in files:
        check(rel, "json" if rel.endswith(".json") else ("csv" if rel.endswith(".csv") and g in ("tables",) else "bytes"))
    summary.append((g, n_files - before[0], n_same - before[1]))

ok = not diffs
lines = ["# Reproducibility check: original vs clean-copy rerun", "",
         f"Original: `{orig}`  ", f"Clean copy: `{clean}`", "",
         "| what | files compared | identical |", "|---|---|---|"]
lines += [f"| {g} | {n} | {s} |" for g, n, s in summary]
lines += ["", f"**Result: {'all identical (exact equality, no tolerance used)' if ok else 'DIFFERENCES FOUND'}.** "
          f"Largest absolute numeric difference (run times excluded): {maxdiff:.3g}. Run times (`seconds` fields) are excluded from the comparison. Plan tolerances (§13): 1e-9 g/g for numpy/scikit-learn metrics, 1e-4 g/g for the CNN (not run).", ""]
if diffs:
    lines += ["## Differences", ""] + [f"- `{r}`: {d}" for r, d in diffs]
open(os.path.join(orig, "outputs", "REPRODUCIBILITY-CHECK.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
C.write_run_files({"files_compared": n_files, "files_identical": n_same, "max_abs_diff": maxdiff,
                   "all_identical": float(ok)})
