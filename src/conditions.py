"""Every fit condition of PLAN §14 (the prereg block), one per line, for run_all.sh.

    .venv/bin/python -I src/conditions.py [--wave 1|2]
prints: name method protocol features seed   (wave 2 = conditions that read another fit's output)
"""
import sys

LODO = [("B0-global-mean", "B0", "none"), ("B1-day-classifier", "B1", "F0"), ("B3-plsr-plain", "B3", "F0"),
        ("B4-size-only", "B4", "size"), ("C1-plsr-prep", "C1", "F0"), ("C2a-svr-linear", "C2a", "F0"),
        ("C2b-svr-rbf", "C2b", "F0"), ("C3a-gpr", "C3a", "F0"), ("C3b-local-plsr", "C3b", "F0"),
        ("C4a-vip-plsr", "C4a", "F0"), ("C4b-ipls", "C4b", "F0"), ("C5-hgb", "C5", "F0"),
        ("C8-day-plus-residual", "C8", "F0"), ("C1-plsr-prep-F1", "C1", "F1"), ("C2a-svr-linear-F1", "C2a", "F1"),
        ("C7-plsr-F1s", "C7-PLSR", "F1s"), ("C7-plsr-F3", "C7-PLSR", "F3"), ("C7-svr-F1s", "C7-SVR", "F1s"),
        ("C7-svr-F3", "C7-SVR", "F3")]
# C6 (1D-CNN) is not run: PLAN Changes, amendment 2 (MPS crash in torch 2.15 on macOS 14.5; CPU infeasible).
LODO_STOCH = [("C4c-cars-plsr", "C4c", "F0")]
WITHIN = [("B0-global-mean", "B0", "none"), ("B1-day-classifier", "B1", "F0"), ("B2-within-day-mean", "B2", "day"),
          ("B3-plsr-plain", "B3", "F0"), ("B4-size-only", "B4", "size"), ("C1-plsr-prep", "C1", "F0"),
          ("C2a-svr-linear", "C2a", "F0"), ("C2b-svr-rbf", "C2b", "F0"), ("C3a-gpr", "C3a", "F0"),
          ("C3b-local-plsr", "C3b", "F0"), ("C4a-vip-plsr", "C4a", "F0"), ("C4b-ipls", "C4b", "F0"),
          ("C4c-cars-plsr", "C4c", "F0"), ("C5-hgb", "C5", "F0"),
          ("C8-day-plus-residual", "C8", "F0+day"), ("C1-plsr-prep-F1", "C1", "F1"), ("C2a-svr-linear-F1", "C2a", "F1"),
          ("C7-plsr-F1s", "C7-PLSR", "F1s"), ("C7-plsr-F3", "C7-PLSR", "F3"), ("C7-svr-F1s", "C7-SVR", "F1s"),
          ("C7-svr-F3", "C7-SVR", "F3")]


def all_conditions():
    out = [(n, m, "lodo", f, 0) for n, m, f in LODO]
    out += [(n, m, "lodo", f, s) for n, m, f in LODO_STOCH for s in (0, 1, 2)]
    out += [(n, m, "within", f, s) for n, m, f in WITHIN for s in (0, 1, 2)]
    return out


def wave(c):
    return 2 if (c[1] == "C8" and c[2] == "lodo") else 1


if __name__ == "__main__":
    w = int(sys.argv[sys.argv.index("--wave") + 1]) if "--wave" in sys.argv else None
    for c in all_conditions():
        if w is None or wave(c) == w:
            print(*c)
