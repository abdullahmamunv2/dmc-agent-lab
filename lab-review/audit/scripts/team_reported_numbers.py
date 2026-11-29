"""Record the team's REPORTED numbers (not re-computed) from fixed lines of the notebook extract, so the audit can quote
them side by side with re-runs. Metric names: nb_L<line>_<k> = k-th number on that line of
nb_extract/final_trial_extract.py.txt (extract of final_trial.ipynb outputs). Writes $RUN_DIR/metrics.json."""
import os, re, json
ROOT = os.path.expanduser("~/dmc-agent-labrun/lab-review/audit")
lines = open(os.path.join(ROOT, "nb_extract/final_trial_extract.py.txt"), encoding="utf-8").read().split("\n")
WANT = list(range(96, 99)) + [298, 301, 304, 307, 310, 313, 316, 516, 522, 825] + list(range(985, 989)) + \
       list(range(1329, 1335)) + [1426, 1427, 1428, 1429, 1430, 1431, 2609] + list(range(3380, 3386)) + \
       list(range(3483, 3487)) + [3554, 3555, 3556, 3786, 3787, 3846]
num = re.compile(r"(?<![A-Za-z_])-?\d+\.\d+(?:e-?\d+)?|(?<![A-Za-z_\d.])\d+(?![\d.])")
M = {}
for L in WANT:
    t = lines[L - 1]
    print(f"L{L}: {t[:200]}")
    for k, s in enumerate(num.findall(t)):
        try: M[f"nb_L{L}_{k}"] = float(s)
        except ValueError: pass
json.dump(M, open(os.path.join(os.environ.get("RUN_DIR", "."), "metrics.json"), "w"), indent=1)
print(len(M), "numbers recorded")
