"""Training data at 100 Hz, nominal payload only.
Sources: (a) random torque pulses with soft joint stops, (b) PID on random sine references,
(c) PID on random point-to-point moves. Torque noise is added in (b) and (c)."""
import os, sys, math
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from plant.arm_env import Arm, load_cfg
from controllers.pid import PID
from experiments.common import _quintic

CFG = load_cfg()
TS = CFG["plant"]["ctrl_dt"]
QR = CFG["data"]["q_range"]
N_STEPS = int(CFG["data"]["traj_len_s"] / TS)


def rand_sines(rng):
    n = 2
    A = rng.uniform(0.1, 0.45, n); f = rng.uniform(0.1, 1.0, n); ph = rng.uniform(0, 2 * math.pi, n)
    w = 2 * math.pi * f
    def ref(t):
        return (float(np.sum(A * np.sin(w * t + ph))), float(np.sum(A * w * np.cos(w * t + ph))),
                float(-np.sum(A * w * w * np.sin(w * t + ph))))
    return ref


def rand_moves(rng):
    segs = []; t = 0.0; q = float(rng.uniform(-0.5, 0.5))
    first = q
    while t < 12.0:
        hold = float(rng.uniform(0.0, 0.6)); mv = float(rng.uniform(0.6, 2.0))
        qn = float(rng.uniform(-0.7, 0.7))
        segs.append((t, hold, mv, q, qn)); t += hold + mv; q = qn
    def ref(t):
        for t0, hold, mv, qa, qb in segs:
            if t < t0 + hold:
                return qa, 0.0, 0.0
            if t < t0 + hold + mv:
                tau = (t - t0 - hold) / mv; d = qb - qa
                s, s1, s2 = _quintic(tau)
                return qa + d * s, d * s1 / mv, d * s2 / mv ** 2
        return segs[-1][4], 0.0, 0.0
    return ref


def one_traj(kind, rng, seed):
    arm = Arm(seed=seed)
    ref = None
    if kind == "pulse":
        y = arm.reset(float(rng.uniform(-0.5, 0.5)), 0.0)
    else:
        ref = rand_sines(rng) if kind == "sine" else rand_moves(rng)
        q0, qd0, _ = ref(0.0)
        y = arm.reset(q0, qd0)
    pid = PID(CFG["pid"]["Kp"], CFG["pid"]["Ki"], CFG["pid"]["Kd"], TS, CFG["pid"]["N"], CFG["plant"]["tau_max"])
    pid.reset()
    rows = []
    hold_left = 0; tau_pulse = 0.0
    for k in range(N_STEPS):
        t = k * TS
        if kind == "pulse":
            if hold_left <= 0:
                tau_pulse = float(rng.uniform(0.0, 70.0)); hold_left = int(rng.integers(5, 50))
            hold_left -= 1
            q, qd = arm.s[0], arm.s[1]
            tau = tau_pulse
            if q > QR: tau += -600.0 * (q - QR) - 60.0 * qd
            if q < -QR: tau += -600.0 * (q + QR) - 60.0 * qd
        else:
            tau = pid.act(t, y, ref) + float(rng.normal(0, 4.0))
        tau = float(np.clip(tau, -arm.c["tau_max"], arm.c["tau_max"]))
        qdd = arm.qdd(tau)
        q0_, qd0_ = arm.s[0], arm.s[1]
        y_next = arm.step(tau)
        rows.append([*y, tau, *y_next, q0_, qd0_, qdd])
        y = y_next
    return np.array(rows)


def collect(n_traj=62, seed=123, out=None):
    rng = np.random.default_rng(seed)
    kinds = ["pulse", "sine", "moves"]
    data = []
    for i in range(n_traj):
        kind = kinds[i % 3]
        r = one_traj(kind, rng, seed=seed + i)
        data.append(r)
    arr = np.stack(data)  # (traj, steps, 9)
    out = out or os.path.join(ROOT, "data", "dataset.npz")
    np.savez_compressed(out, y=arr[..., 0:2], tau=arr[..., 2], ynext=arr[..., 3:5],
                        qtrue=arr[..., 5], qdtrue=arr[..., 6], qddtrue=arr[..., 7 - 0 + 1 - 1] if False else arr[..., 7],
                        kind=np.array([kinds[i % 3] for i in range(n_traj)]))
    return arr


if __name__ == "__main__":
    a = collect()
    print(a.shape, "q range", a[..., 5].min(), a[..., 5].max(), "qd range", a[..., 6].min(), a[..., 6].max(),
          "tau", a[..., 2].min(), a[..., 2].max())
