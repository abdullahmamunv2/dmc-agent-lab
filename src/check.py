"""Stage 1 implementation check (PLAN §12): every condition on outer fold 0 with 2 configurations
(timing and projection of the full run), a within-day label permutation, and a leakage test.

    CNN_EPOCHS=25 .venv/bin/python -I src/check.py
Writes outputs/check/stage1.json and $RUN_DIR/metrics.json. Nothing here is a reported result.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import json, time
import numpy as np
import fit

OUT = os.path.join(C.OUTPUTS, "check")
CONDS = [("B0-global-mean", "B0", "none"), ("B1-day-classifier", "B1", "F0"), ("B2-within-day-mean", "B2", "day"),
         ("B3-plsr-plain", "B3", "F0"), ("B4-size-only", "B4", "size"), ("C1-plsr-prep", "C1", "F0"),
         ("C2a-svr-linear", "C2a", "F0"), ("C2b-svr-rbf", "C2b", "F0"), ("C3a-gpr", "C3a", "F0"),
         ("C3b-local-plsr", "C3b", "F0"), ("C4a-vip-plsr", "C4a", "F0"), ("C4b-ipls", "C4b", "F0"),
         ("C4c-cars-plsr", "C4c", "F0"), ("C5-hgb", "C5", "F0"), ("C8-day-plus-residual", "C8", "F0"),
         ("C1-plsr-prep-F1", "C1", "F1"), ("C2a-svr-linear-F1", "C2a", "F1"), ("C7-plsr-F1s", "C7-PLSR", "F1s"),
         ("C7-plsr-F3", "C7-PLSR", "F3"), ("C7-svr-F1s", "C7-SVR", "F1s"), ("C7-svr-F3", "C7-SVR", "F3"),
         ]   # C6 not run (PLAN Changes, amendment 2)
STOCH = {"C4c", "C6"}


def time_cnn(prot):
    """One CNN fit (largest of the first 3 configurations) on a typical inner training set; seconds."""
    from models import make_model
    g = C.load_groups()
    _, y, _, _ = C.load_csv()
    X, blocks, wl, pix = fit.get_X("F1+pixels")
    cfgs = json.load(open(os.path.join(C.CONFIGS, "C6.json")))[:3]
    cfg = max(cfgs, key=lambda c: c["filters"] * c["kernel"] * c["n_layers"])
    rows, ifold = C.read_inner(prot, 0)[0]
    a, b = rows[ifold != 0], rows[ifold == 0]
    info = lambda r: {"day": g["block"][r], "group": g["near_dup_group"][r], "rows": r, "pixels": pix[r]}
    t0 = time.time()
    m = make_model("C6", cfg, {"blocks": blocks, "wl": wl, "protocol": prot, "seed": 0}).fit(X[a], y[a], info(a))
    m.predict(X[b], info(b))
    return time.time() - t0


def main():
    m, rep = {}, {"timing": {}}
    total_fit_s = 0.0
    for i, (name, meth, feat) in enumerate(CONDS):
        for prot in ("lodo", "within"):
            if meth == "B2" and prot == "lodo":
                continue
            f = "F0+day" if (meth == "C8" and prot == "within") else feat
            if meth == "C6":
                t = time_cnn(prot)              # at the amended C6 spec (100 epochs, 5 pixels, MPS)
            else:
                res, *_ = fit.run(name, meth, prot, f, 0, quick=True, out_dir=OUT)
                t = res["mean_inner_fit_seconds"]
            ncfg = 4 if meth == "C6" else len(json.load(open(os.path.join(C.CONFIGS, f"{meth}.json"))))
            n_in = 4
            per_fold = ncfg * n_in + 1 + (2 if meth in ("C1", "C2a") else 0)
            reps = 3 if (prot == "within" or meth in STOCH) else 1
            proj = t * per_fold * 5 * reps
            total_fit_s += proj
            rep["timing"][f"{name}__{prot}"] = {"sec_per_fit": t, "projected_s": proj}
            m[f"projected_s__{name}__{prot}"] = proj
            print(f"{name} {prot}: {t:.3f} s/fit, projected {proj / 60:.1f} min", flush=True)
        C.progress(i + 1, len(CONDS) + 2, "check")
    m["projected_total_cpu_hours"] = total_fit_s / 3600
    m["projected_wall_hours_8_processes"] = total_fit_s / 3600 / 8
    # within-day permutation: dry matter shuffled inside each day, C1 on Protocol B seed 0 (full)
    res, y, day, outer = fit.run("perm-C1", "C1", "within", "F0", 0, permute=True, out_dir=OUT)
    s = fit.summary(res, y, day, outer)
    m["perm_C1_within_r2_mean"] = s["within_r2_mean"]
    m["perm_pass"] = float(s["within_r2_mean"] <= 0)
    rep["permutation"] = s
    C.progress(len(CONDS) + 1, len(CONDS) + 2, "check")
    # leakage test: a deliberate ID feature must be rejected
    try:
        fit.run("leak-B3", "B3", "lodo", "F0", 0, quick=True, inject_id=True, out_dir=OUT)
        m["leak_test_pass"] = 0.0
    except C.LeakageError as e:
        m["leak_test_pass"] = 1.0
        rep["leak_message"] = str(e)
    C.progress(len(CONDS) + 2, len(CONDS) + 2, "check")
    rep["metrics"] = m
    json.dump(rep, open(os.path.join(OUT, "stage1.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in m.items() if not k.startswith("projected_s__")}, indent=1))
    C.write_run_files(m)


if __name__ == "__main__":
    main()
