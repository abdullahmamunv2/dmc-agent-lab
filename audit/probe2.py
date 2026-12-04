"""Probe 2: CSV sections; one cube file opened fully (labels, wavelengths, value ranges, background)."""
import os, json, csv, time
import numpy as np
import scipy.io as sio

D = "data"
rows = list(csv.reader(open(os.path.join(D, "SpectroFood_dataset.csv"), encoding="utf-8-sig", newline="")))
def isnum(x):
    try: float(x); return True
    except ValueError: return False
print("RUN_PROGRESS 0/3 step")
for i, r in enumerate(rows):
    if r and r[0].strip() and not isnum(r[0]):
        nz = [x for x in r if x.strip()]
        print(f"SECTION line {i}: {r[0]!r} {r[1]!r} n_nonempty={len(nz)} first_wl={r[2] if len(r)>2 else ''} last_wl={nz[-1]}")
    if r and not r[0].strip() and any(x.strip() for x in r):
        print(f"ODD line {i}: first empty, nonempty cells={sum(1 for x in r if x.strip())}")
blank = [i for i, r in enumerate(rows) if not any(x.strip() for x in r)]
print("blank lines:", len(blank), "first/last", blank[:3], blank[-3:])
print("RUN_PROGRESS 1/3 step")
t0 = time.time()
m = sio.loadmat(os.path.join(D, "cubes", "Mushroom_1.mat"))
t_load = time.time() - t0
print("load s", t_load)
print("Labels raw:", repr(m["Labels"])[:3000])
print("Wavelengths:", m["Wavelengths"].ravel()[:5], m["Wavelengths"].ravel()[-5:])
print("RUN_PROGRESS 2/3 step")
for k in ["M001", "M002", "M025", "M050"]:
    c = m[k]
    flat = c.reshape(-1, c.shape[2])
    s = flat.sum(1)
    print(k, c.shape, "min", c.min(), "max", c.max(), "nan", np.isnan(c).sum(),
          "zero-pixel frac", float((np.abs(flat).sum(1) == 0).mean()),
          "pixel-mean quantiles", np.quantile(flat.mean(1), [0, .05, .25, .5, .75, .95, 1]).round(4))
    # corner pixels (likely background)
    print("   corner spectrum (0,0) 5 bands", c[0, 0, [0, 50, 100, 150, 203]].round(4), "centre", c[c.shape[0]//2, c.shape[1]//2, [0, 50, 100, 150, 203]].round(4))
print("other keys:", [k for k in m if not k.startswith("M") or not k[1:].isdigit()])
print("RUN_PROGRESS 3/3 step")
json.dump({"load_seconds_file1": t_load}, open(os.path.join(os.environ.get("RUN_DIR", "."), "metrics.json"), "w"))
