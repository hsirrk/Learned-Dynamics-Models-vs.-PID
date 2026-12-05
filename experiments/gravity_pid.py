"""Extra reference: PID + nominal gravity compensation G(q_d) (no learning). Results -> results/m1_gravity.csv"""
import os, sys, math
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from experiments.common import run, CFG, TS
from controllers.pid import PID
from controllers.pid_ff import PIDFF
from plant.arm_env import Arm

if __name__ == "__main__":
    c = CFG["pid"]; arm = Arm(); rows = []
    for task in ("T1", "T2", "T3"):
        for s in range(5):
            ctrl = PIDFF(PID(c["Kp"], c["Ki"], c["Kd"], TS, c["N"], CFG["plant"]["tau_max"]), ff=lambda r: arm.Gc * math.cos(r[0]))
            o = run(ctrl, task, seed=s)
            rows.append(dict(task=task, ctrl="M1_gravity", seed=s, rms_mrad=o["rms"], max_mrad=o["maxerr"]))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(ROOT, "results", "m1_gravity.csv"), index=False)
    print(df.groupby("task")[["rms_mrad", "max_mrad"]].agg(["mean", "std"]).round(3))
