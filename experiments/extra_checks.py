"""Backlash engagement check, anti-windup demo, PID step response."""
import os, sys, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from experiments.common import *
from controllers.pid import PID
from controllers.pid_ff import PIDFF
from plant.arm_env import Arm

RES = os.path.join(ROOT, "results")


def gap_check():
    c = CFG["pid"]; out = {}
    for task in ("T1", "T2", "T3"):
        spec = TASKS[task]
        arm = Arm(m_p=spec["m_p"], seed=1000)
        q0, qd0, _ = spec["ref"](0.0); y = arm.reset(q0, qd0)
        ctrl = PIDFF(PID(c["Kp"], c["Ki"], c["Kd"], TS, c["N"], CFG["plant"]["tau_max"]))
        gaps = []
        for k in range(N_STEPS):
            tau = ctrl.act(k * TS, y, spec["ref"])
            for _ in range(10):
                arm.step(tau, h=arm.dt); gaps.append(arm.s[2] - arm.s[0])
            y = arm.measure()
        g = np.array(gaps[2000:])
        out[task] = dict(min_gap=float(g.min()), max_gap=float(g.max()),
                         frac_in_deadzone=float(np.mean(np.abs(g) < arm.c["delta"])), delta=arm.c["delta"])
    json.dump(out, open(os.path.join(RES, "backlash_check.json"), "w"), indent=1)
    return out


def windup_demo():
    c = CFG["pid"]; out = {}
    ref = lambda t: (1.2, 0.0, 0.0)
    for name, aw in (("with_antiwindup", True), ("without", False)):
        arm = Arm(seed=1); y = arm.reset(0.0, 0.0)
        pid = PID(c["Kp"], c["Ki"], c["Kd"], TS, c["N"], 60.0, antiwindup=aw)  # 60 N m limit in this demo
        pid.reset(); qs = []
        for k in range(500):
            tau = pid.pid(1.2 - y[0]); qs.append(arm.s[0]); y = arm.step(tau)
        out[name] = qs
    np.savez(os.path.join(RES, "windup.npz"), **{k: np.array(v) for k, v in out.items()})
    q = {k: np.array(v) for k, v in out.items()}
    info = {k: dict(overshoot_rad=float(max(0, v.max() - 1.2))) for k, v in q.items()}
    json.dump(info, open(os.path.join(RES, "windup.json"), "w"))
    return info


def step_resp():
    c = CFG["pid"]
    arm = Arm(seed=2); y = arm.reset(0.3, 0.0)
    pid = PID(c["Kp"], c["Ki"], c["Kd"], TS, c["N"], CFG["plant"]["tau_max"]); pid.reset(); qs = []
    for k in range(400):
        tau = pid.pid((0.3 + 0.1) - y[0]); qs.append(arm.s[0]); y = arm.step(tau)
    qs = np.array(qs); np.save(os.path.join(RES, "step.npy"), qs)
    ov = (qs.max() - 0.4) / 0.1 * 100
    tol = np.where(np.abs(qs - 0.4) > 0.02 * 0.1)[0]
    return dict(overshoot_pct=float(ov), settling_2pct_s=float((tol[-1] + 1) * TS if len(tol) else 0))


if __name__ == "__main__":
    print(gap_check()); print(windup_demo()); s = step_resp(); print(s)
    json.dump(s, open(os.path.join(RES, "step.json"), "w"))
