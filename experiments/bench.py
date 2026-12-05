"""Compute time per control step, measured alone (no other jobs running)."""
import os, sys, json, pickle, platform
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch
torch.set_num_threads(1)
from experiments.common import run, CFG, TS
from experiments.run_all import mk_pid, load_ens, MOD, _imports

if __name__ == "__main__":
    m = _imports()
    out = {}
    c1 = m["PIDFF"](mk_pid(m))
    inv = pickle.load(open(os.path.join(MOD, "inv_20000_0.pkl"), "rb"))
    c2 = m["PIDFF"](mk_pid(m), ff=inv.ff)
    e, tm = load_ens(20000, 0, m)
    c3 = m["LearnedMPC"](e, tau_init=tm, seed=0)
    c4 = m["OracleMPC"](m["Arm"](), seed=0)
    for name, c, n in (("M1", c1, 1000), ("M2", c2, 1000), ("M3", c3, 300), ("M3_oracle", c4, 300)):
        o = run(c, "T1", seed=0, n_steps=n)
        out[name] = float(np.median(o["ctime"]) * 1e3)
        out[name + "_p95"] = float(np.percentile(o["ctime"], 95) * 1e3)
    out["cpu"] = platform.processor()
    out["torch_threads"] = 1
    json.dump(out, open(os.path.join(ROOT, "results", "timing.json"), "w"), indent=1)
    print(out)
