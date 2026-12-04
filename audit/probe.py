"""Probe: layout of SpectroFood_dataset.csv and structure of the raw cubes (no heavy reads)."""
import os, json, csv, glob, time
import numpy as np

D = "data"
out = {}
print("RUN_PROGRESS 0/2 step")
# --- CSV layout
rows = []
with open(os.path.join(D, "SpectroFood_dataset.csv"), encoding="utf-8-sig", newline="") as f:
    for r in csv.reader(f):
        rows.append(r)
print("n_lines", len(rows))
lens = [len(r) for r in rows]
print("row lengths (unique):", sorted(set(lens)))
for i, r in enumerate(rows):
    first = r[0].strip()
    try:
        float(first); isnum = True
    except ValueError:
        isnum = False
    if not isnum or i < 2:
        nonempty = sum(1 for x in r if x.strip() != "")
        print(f"line {i}: first={first!r} second={r[1] if len(r)>1 else None!r} nonempty={nonempty} head={r[:4]} tail={[x for x in r if x.strip()][-3:]}")
# column-wise: maybe foods side by side
hdr = rows[0]
print("header labels (non-numeric):", [(j, h) for j, h in enumerate(hdr) if h.strip() and not h.replace('.', '', 1).replace('-', '', 1).isdigit()])
# count non-empty per column block
colfill = [sum(1 for r in rows[1:] if j < len(r) and r[j].strip() != "") for j in range(len(hdr))]
print("fill per column (first, each label col):", [(j, hdr[j], colfill[j]) for j in range(len(hdr)) if hdr[j].strip() and not hdr[j].replace('.', '', 1).isdigit()])
print("RUN_PROGRESS 1/2 step")
# --- cubes
cdir = os.path.join(D, "cubes")
print("cubes path:", cdir, "islink", os.path.islink(cdir), "->", os.path.realpath(cdir))
files = sorted(glob.glob(os.path.join(cdir, "*")))
for fp in files:
    sz = os.path.getsize(fp)
    with open(fp, "rb") as fh:
        head = fh.read(128)
    print(fp, sz, head[:116])
    try:
        import h5py
        with h5py.File(fp, "r") as h:
            def vis(name, obj):
                if isinstance(obj, h5py.Dataset):
                    print("   ds", name, obj.shape, obj.dtype, "chunks", obj.chunks, "compr", obj.compression, dict(obj.attrs).get("MATLAB_class"))
                else:
                    print("   grp", name, dict(obj.attrs).get("MATLAB_class"))
            h.visititems(vis)
    except Exception as e:
        print("   not hdf5:", e)
        try:
            import scipy.io as sio
            print("   whosmat:", sio.whosmat(fp))
        except Exception as e2:
            print("   whosmat failed", e2)
print("RUN_PROGRESS 2/2 step")
json.dump({"n_lines": len(rows), "n_cube_files": len(files)}, open(os.path.join(os.environ.get("RUN_DIR", "."), "metrics.json"), "w"))
