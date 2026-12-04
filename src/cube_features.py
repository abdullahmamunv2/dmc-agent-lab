"""Stage 0: label-free cube features per mushroom (PLAN §6c), read from the cubes in place.

    .venv/bin/python -I src/cube_features.py
Reads data/cubes/Mushroom_k.mat (one file at a time), audit/masks.npz, audit/mushroom_cube_map.csv.
Writes features/cube_features.npz (F1, log_area, center, ring, pixdist, texture, shape, glare, n_used,
fallback) and features/pixel_samples.npz (25 non-glare pixel spectra per mushroom, seed 0).
Nothing is fitted across mushrooms: every feature of a mushroom comes from its own pixels only.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import csv, time
import numpy as np
import scipy.io as sio
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.measure import regionprops, label

N_PIX = 25
LEVELS = 64


def texture(img, mask):
    q = np.clip(img, 0, 1)
    q = (np.minimum((q * LEVELS).astype(int), LEVELS - 1) + 1) * mask          # 0 = background, 1..64 mushroom
    gl = graycomatrix(q.astype(np.uint8), [1, 2, 4], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                      levels=LEVELS + 1, symmetric=True, normed=False)[1:, 1:].astype(float)
    gl /= np.maximum(gl.sum(axis=(0, 1), keepdims=True), 1)
    props = [graycoprops(gl, p).mean() for p in ("contrast", "homogeneity", "energy", "correlation")]
    lbp = local_binary_pattern(np.clip(img, 0, 1), P=8, R=1, method="uniform")
    h = np.bincount(lbp[mask].astype(int), minlength=10)[:10].astype(float)
    return np.r_[props, h / h.sum()]


def main():
    cmap = list(csv.DictReader(open(os.path.join(C.ROOT, "audit", "mushroom_cube_map.csv"))))
    assert [int(r["csv_row"]) for r in cmap] == list(range(250))
    masks = np.load(os.path.join(C.ROOT, "audit", "masks.npz"))
    _, _, _, wl = C.load_csv()
    bands = [int(np.argmin(np.abs(wl - t))) for t in (450, 680, 970)]
    out = {k: [None] * 250 for k in ("F1", "center", "ring", "pixdist", "texture", "shape")}
    log_area, glare, n_used, fallback = np.zeros(250), np.zeros(250), np.zeros(250), np.zeros(250)
    pix = np.zeros((250, N_PIX, 204), np.float32)
    rng = np.random.default_rng(0)
    files = sorted(set(r["cube_file"] for r in cmap))
    t0 = time.time()
    for fi, cf in enumerate(files):
        name = os.path.basename(cf)
        p = C.verify_input(name)
        m = sio.loadmat(p)
        for r in [r for r in cmap if r["cube_file"] == cf]:
            i = int(r["csv_row"])
            cube = np.asarray(m[r["cube_var"]], dtype=np.float64)
            mask = masks[f"{name[:-4]}__{r['cube_var']}"]
            h, w, b = cube.shape
            flat = cube.reshape(-1, b)
            mi = np.flatnonzero(mask.ravel())
            g = (flat[mi] > 1).any(1)
            glare[i] = g.mean()
            if (~g).sum() >= 0.2 * len(mi):
                use = mi[~g]
                S = flat[use]
            else:
                use = mi
                S = np.minimum(flat[use], 1.0)
                fallback[i] = 1
            n_used[i] = len(use)
            out["F1"][i] = S.mean(0)
            log_area[i] = np.log(mask.sum())
            # central disc holding 50% of the mask area, and the outer ring
            rr, cc = np.nonzero(mask)
            cy, cx = rr.mean(), cc.mean()
            ur, uc = np.unravel_index(use, (h, w))
            dist_all = np.hypot(rr - cy, cc - cx)
            rad = np.median(dist_all)
            inner = np.hypot(ur - cy, uc - cx) <= rad
            out["center"][i] = S[inner].mean(0) if inner.any() else S.mean(0)
            out["ring"][i] = S[~inner].mean(0) if (~inner).any() else S.mean(0)
            stats = np.stack([np.percentile(S, 10, 0), np.percentile(S, 50, 0), np.percentile(S, 90, 0), S.std(0)])
            out["pixdist"][i] = stats.reshape(4, 34, 6).mean(2).ravel()
            imgs = [np.minimum(cube, 1.0).mean(2)] + [cube[:, :, k] for k in bands]
            out["texture"][i] = np.concatenate([texture(im, mask) for im in imgs])
            rp = regionprops(label(mask.astype(int)))[0]
            out["shape"][i] = np.array([rp.area, rp.perimeter, rp.eccentricity, rp.solidity], float)
            sel = rng.choice(len(use), N_PIX, replace=len(use) < N_PIX)
            pix[i] = S[sel].astype(np.float32)
        del m
        C.progress(fi + 1, len(files), "cube file")
        print(f"{name} done at {time.time() - t0:.1f}s", flush=True)
    os.makedirs(C.FEATURES, exist_ok=True)
    np.savez(os.path.join(C.FEATURES, "cube_features.npz"), log_area=log_area, glare=glare, n_used=n_used,
             fallback=fallback, **{k: np.array(v) for k, v in out.items()})
    np.savez(os.path.join(C.FEATURES, "pixel_samples.npz"), pixels=pix)
    import splits
    splits.write_sums()
    F1 = np.array(out["F1"])
    C.write_run_files({"n_mushrooms": 250, "n_fallback_clipped": fallback.sum(), "glare_fraction_mean": glare.mean(),
                       "F1_min": F1.min(), "F1_max": F1.max(), "seconds": time.time() - t0})


if __name__ == "__main__":
    main()
