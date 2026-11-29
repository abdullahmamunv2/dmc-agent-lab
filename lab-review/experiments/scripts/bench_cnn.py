"""Timing check only (smoke): one CNN fit of 100 epochs, batch 16, on 107 dev rows, CPU (1 and 4 threads) vs MPS."""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import torch
d = dev_set(); X, y = d["X"][:107], d["y"][:107]
cfg = {"spectral": "raw", "target": "identity", "lr": 1e-3, "weight_decay": 1e-5, "epochs": 100, "dropout": 0.2, "batch": 16}
M = {}
for dev, th in [("cpu", 1), ("cpu", 2), ("cpu", 4)]:
    import common
    orig = torch.set_num_threads
    torch.set_num_threads(th); common_set = torch.set_num_threads
    torch.set_num_threads = lambda n: None  # keep th for this timing
    t0 = time.time(); fit_predict("cnn1d", cfg, X, y, d["block"][:107], X[:10], 0, dev)
    if dev == "mps": torch.mps.synchronize()
    M[f"sec_100ep_{dev}_{th}thr"] = time.time() - t0
    torch.set_num_threads = orig
    print(M, flush=True)
    write_json(os.path.join(os.environ.get("RUN_DIR", "."), "metrics.json"), M)
write_json(os.path.join(os.environ.get("RUN_DIR", "."), "metrics.json"), M)
