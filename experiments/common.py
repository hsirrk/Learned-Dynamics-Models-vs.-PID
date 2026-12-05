"""References T1 to T3, closed-loop runner, metrics."""
import math, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from plant.arm_env import Arm, load_cfg

CFG = load_cfg()
TS = CFG["plant"]["ctrl_dt"]
T_END = 10.0
N_STEPS = int(round(T_END / TS))
T_SKIP = 1.0  # start-up transient excluded from metrics


def ref_T1(t, A=0.5, f=0.5):
    w = 2 * math.pi * f
    return A * math.sin(w * t), A * w * math.cos(w * t), -A * w * w * math.sin(w * t)


def _quintic(tau):
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    s1 = 30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4
    s2 = 60 * tau - 180 * tau ** 2 + 120 * tau ** 3
    return s, s1, s2


# T2: hold 0.5 s, then 1 s moves with 0.5 s holds, positions 0, .5, -.5, .5, -.5, .5, -.5
_T2_POS = [0.0, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5]
_T2_HOLD, _T2_MOVE = 0.5, 1.0


def ref_T2(t):
    t0 = _T2_HOLD
    q0 = _T2_POS[0]
    if t < t0:
        return q0, 0.0, 0.0
    for i in range(1, len(_T2_POS)):
        if t < t0 + _T2_MOVE:
            tau = (t - t0) / _T2_MOVE
            d = _T2_POS[i] - _T2_POS[i - 1]
            s, s1, s2 = _quintic(tau)
            return _T2_POS[i - 1] + d * s, d * s1 / _T2_MOVE, d * s2 / _T2_MOVE ** 2
        t0 += _T2_MOVE
        if t < t0 + _T2_HOLD:
            return _T2_POS[i], 0.0, 0.0
        t0 += _T2_HOLD
    return _T2_POS[-1], 0.0, 0.0


TASKS = {
    "T1": dict(ref=ref_T1, m_p=CFG["plant"]["m2_nominal"]),
    "T2": dict(ref=ref_T2, m_p=CFG["plant"]["m2_nominal"]),
    "T3": dict(ref=ref_T1, m_p=CFG["plant"]["m2_t3"]),
}


def run(ctrl, task, seed=0, time_it=True, n_steps=N_STEPS):
    """Closed loop. Returns dict of logs. ctrl.act(t, y, ref) -> torque."""
    spec = TASKS[task]
    ref = spec["ref"]
    arm = Arm(m_p=spec["m_p"], seed=1000 + seed)
    q0, qd0, _ = ref(0.0)
    y = arm.reset(q0, qd0)
    ctrl.reset()
    ts, q, r, u, ct, extra = [], [], [], [], [], []
    for k in range(n_steps):
        t = k * TS
        t0 = time.perf_counter()
        tau = ctrl.act(t, y, ref)
        ct.append(time.perf_counter() - t0)
        tau = float(np.clip(tau, -arm.c["tau_max"], arm.c["tau_max"]))
        ts.append(t); q.append(arm.s[0]); r.append(ref(t)[0]); u.append(tau)
        extra.append(getattr(ctrl, "last_info", 0.0))
        y = arm.step(tau)
    out = dict(t=np.array(ts), q=np.array(q), r=np.array(r), u=np.array(u),
               ctime=np.array(ct), info=np.array(extra))
    out.update(metrics(out))
    return out


def metrics(o):
    m = o["t"] >= T_SKIP
    e = o["q"][m] - o["r"][m]
    return dict(rms=float(np.sqrt(np.mean(e ** 2))) * 1e3, maxerr=float(np.max(np.abs(e))) * 1e3,
                ms_step=float(np.median(o["ctime"])) * 1e3,
                sat_frac=float(np.mean(np.abs(o["u"]) >= arm_tau_max() - 1e-9)))


def arm_tau_max():
    return CFG["plant"]["tau_max"]
