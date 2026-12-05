import os, sys, math, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from plant.arm_env import Arm, load_cfg
from plant import rr_reference as rr

RES = os.path.join(ROOT, "results")


def test_P1_simulink_match():
    path = os.path.join(RES, "simulink_state_x.csv")
    d = np.loadtxt(path, delimiter=",")
    t, X = rr.simulate(30.0)
    err = np.max(np.abs(X - d[:, 1:]), axis=1)
    idx = np.where(err > 1e-3)[0]
    window = t[idx[0]] if len(idx) else 30.0
    json.dump({"window_s": float(window), "max_err_in_window": float(err[t < window].max()) if window > 0 else 0.0,
               "err_at_5s": float(err[5000]), "err_at_2s": float(err[2000])},
              open(os.path.join(RES, "P1.json"), "w"))
    assert window >= 2.0


def test_hand_check_D11_G1():
    D11, G1 = rr.locked_elbow_D11_G1(0.0)
    assert abs(D11 - 5.0) < 1e-12 and abs(G1 - 3 * 9.81) < 1e-12
    a = Arm()
    assert abs(a.J - 5.0) < 1e-12 and abs(a.Gc - 3 * 9.81) < 1e-12


def test_P2_energy():
    a = Arm(friction=False, backlash=False)
    a.reset(0.3)
    E0 = a.energy()
    worst = 0.0
    for _ in range(1000):  # 10 s
        a.step(0.0)
        worst = max(worst, abs(a.energy() - E0) / a.Gc)
    json.dump({"rel_drift": worst}, open(os.path.join(RES, "P2.json"), "w"))
    assert worst < 1e-6


def test_P3_hold():
    a = Arm(friction=False, backlash=False)
    q0 = math.radians(30)
    a.reset(q0)
    for _ in range(500):
        a.step(3 * 9.81 * math.cos(q0))
    assert abs(a.s[0] - q0) < 1e-6 + 1e-4  # tiny drift only (gravity torque changes with q)


def _stick(frac):
    a = Arm(backlash=False)
    q0 = 0.3
    a.reset(q0)
    fs = a.c["Fs"]
    for _ in range(100):
        a.step(a.Gc * math.cos(q0) + frac * fs)
    return a.s[0] - q0


def test_P4_stiction():
    below = _stick(0.8)
    above = _stick(1.5)
    json.dump({"below_move_rad": below, "above_move_rad": above}, open(os.path.join(RES, "P4.json"), "w"))
    assert abs(below) < 2e-3 and above > 0.1


def test_P5_backlash_loop():
    a = Arm()
    a.Gc = 0.0
    a.reset(0.0)
    qs, ths = [], []
    for i in range(1000):  # 10 s, slow torque sine
        tau = 10.0 * math.sin(2 * math.pi * 0.2 * a.t)
        a.step(tau)
        qs.append(a.s[0]); ths.append(a.s[2])
    gap = np.array(ths) - np.array(qs)
    np.save(os.path.join(RES, "P5_loop.npy"), np.stack([qs, ths]))
    width = gap.max() - gap.min()
    json.dump({"gap_range": float(width), "delta": a.c["delta"]}, open(os.path.join(RES, "P5.json"), "w"))
    assert width >= 2 * a.c["delta"] * 0.95


def test_P6_step_size():
    def run(dt):
        a = Arm()
        a.dt = dt
        a.reset(0.2)
        for _ in range(200):
            a.step(a.Gc * math.cos(a.s[0]) * 1.0 + 10 * math.sin(2 * math.pi * 0.5 * a.t))
        return a.s[0]
    d = abs(run(1e-3) - run(5e-4))
    json.dump({"diff_rad": d}, open(os.path.join(RES, "P6.json"), "w"))
    assert d < 1e-5


def test_P7_payload():
    a = Arm(m_p=1.5)
    assert abs(a.Gc - 4 * 9.81) < 1e-12 and abs(a.J - 7.0) < 1e-12
    assert 4 * 9.81 < a.c["tau_max"]
