import os, sys, math
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from experiments.common import metrics, ref_T1, ref_T2, TS, run, CFG
from controllers.pid import PID
from controllers.pid_ff import PIDFF


def test_rms_of_sine_is_A_over_sqrt2():
    t = np.arange(0, 10, 0.001)
    A = 0.37
    o = dict(t=t, q=A * np.sin(2 * math.pi * 0.5 * t), r=np.zeros_like(t), u=np.zeros_like(t), ctime=np.ones_like(t) * 1e-3)
    m = metrics(o)
    assert abs(m["rms"] - A / math.sqrt(2) * 1e3) < 1.0   # mrad, window excludes first 1 s (whole periods remain)
    assert abs(m["maxerr"] - A * 1e3) < 0.1


def test_T2_reference_is_smooth_and_hits_waypoints():
    t = np.arange(0, 10, 0.001)
    q = np.array([ref_T2(x)[0] for x in t]); qd = np.array([ref_T2(x)[1] for x in t])
    assert abs(q).max() <= 0.5 + 1e-9
    assert np.abs(np.diff(q)).max() < 0.005          # no jumps
    assert np.abs(np.diff(qd)).max() < 0.02          # velocity continuous
    assert abs(ref_T2(0.2)[0]) < 1e-12 and abs(ref_T2(1.7)[0] - 0.5) < 1e-9


def test_zero_feedforward_equals_M1():
    c = CFG["pid"]
    mk = lambda: PID(c["Kp"], c["Ki"], c["Kd"], TS, c["N"], CFG["plant"]["tau_max"])
    a = run(PIDFF(mk()), "T2", seed=3); b = run(PIDFF(mk(), ff=lambda r: 0.0), "T2", seed=3)
    assert np.array_equal(a["q"], b["q"])


def test_holding_torques_below_limit():
    tm = CFG["plant"]["tau_max"]
    assert 3 * 9.81 < tm and 4 * 9.81 < tm
