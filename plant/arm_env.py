"""Single-joint arm: link with Stribeck friction, gravity, payload, driven through a
two-mass transmission with backlash. Parameters come from config.yaml.

Link:   J_tot(m_p) qdd = tau_t - b qd - F_f(qd) - G(q)
Motor:  Jm thdd = tau - tau_t
Gear:   tau_t = k dz(th - q, delta) + c (thd - qd) [only while in contact]
"""
import math
import os
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_cfg(path=None):
    path = path or os.path.join(ROOT, "config.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


class Arm:
    """Pure python scalar RK4 (fast enough for 1 kHz runs)."""

    def __init__(self, cfg=None, m_p=None, friction=True, backlash=True, seed=0):
        c = (cfg or load_cfg())["plant"]
        self.c = c
        self.m_p = c["m2_nominal"] if m_p is None else m_p
        self.friction = friction
        self.backlash = backlash  # False => direct drive (tau_t = tau)
        self.L = c["l1"] + c["l2"]
        self.J = c["m1"] * c["l1"] ** 2 + self.m_p * self.L ** 2
        self.Gc = (c["m1"] * c["l1"] + self.m_p * self.L) * c["g"]
        self.dt = c["dt"]
        self.rng = np.random.default_rng(seed)
        self.s = [0.0, 0.0, 0.0, 0.0]
        self.t = 0.0
        self.reset(0.0)

    # ---- model pieces -------------------------------------------------
    def fric(self, v):
        c = self.c
        if not self.friction:
            return 0.0
        return (c["Fc"] + (c["Fs"] - c["Fc"]) * math.exp(-(v / c["vs"]) ** 2)) * math.tanh(v / c["eps"])

    def visc(self, v):
        return self.c["b"] * v if self.friction else 0.0

    def deriv(self, s, tau):
        q, qd, th, thd = s
        c = self.c
        if self.backlash:
            x = th - q
            d = c["delta"]
            if x > d:
                tt = c["k"] * (x - d) + c["c"] * (thd - qd)
            elif x < -d:
                tt = c["k"] * (x + d) + c["c"] * (thd - qd)
            else:
                tt = 0.0
            thdd = (tau - tt) / c["Jm"]
        else:
            tt = tau
            thdd = 0.0
        qdd = (tt - self.visc(qd) - self.fric(qd) - self.Gc * math.cos(q)) / self.J
        return [qd, qdd, thd, thdd]

    def rk4(self, s, tau, h):
        f = self.deriv
        k1 = f(s, tau)
        k2 = f([s[i] + 0.5 * h * k1[i] for i in range(4)], tau)
        k3 = f([s[i] + 0.5 * h * k2[i] for i in range(4)], tau)
        k4 = f([s[i] + h * k3[i] for i in range(4)], tau)
        return [s[i] + h / 6.0 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(4)]

    # ---- interface ----------------------------------------------------
    def reset(self, q0=0.0, qd0=0.0):
        c = self.c
        if self.backlash:
            load = self.Gc * math.cos(q0)
            off = c["delta"] * (1 if load >= 0 else -1) + load / c["k"]
            self.s = [q0, qd0, q0 + off, qd0]
        else:
            self.s = [q0, qd0, q0, qd0]
        self.t = 0.0
        return self.measure()

    def step(self, tau, h=None):
        """Hold torque tau for one controller period (zero-order hold)."""
        h = h or self.c["ctrl_dt"]
        tau = float(np.clip(tau, -self.c["tau_max"], self.c["tau_max"]))
        n = int(round(h / self.dt))
        s = self.s
        for _ in range(n):
            s = self.rk4(s, tau, self.dt)
        self.s = s
        self.t += n * self.dt
        return self.measure()

    def qdd(self, tau):
        """True link acceleration for the current state (used as a data label)."""
        return self.deriv(self.s, tau)[1]

    def measure(self):
        """Link encoder only: noisy [q, qd]."""
        c = self.c
        return np.array([self.s[0] + self.rng.normal(0, c["noise_q"]),
                         self.s[1] + self.rng.normal(0, c["noise_q"] * 10)])

    def energy(self):
        q, qd = self.s[0], self.s[1]
        return 0.5 * self.J * qd ** 2 + self.Gc * math.sin(q)


try:  # thin Gymnasium wrapper (interface follows Pendulum-v1)
    import gymnasium as gym
    from gymnasium import spaces

    class ArmEnv(gym.Env):
        def __init__(self, m_p=None, seed=0):
            self.arm = Arm(m_p=m_p, seed=seed)
            tm = self.arm.c["tau_max"]
            self.action_space = spaces.Box(-tm, tm, (1,), np.float32)
            self.observation_space = spaces.Box(-np.inf, np.inf, (2,), np.float64)

        def reset(self, seed=None, options=None):
            return self.arm.reset((options or {}).get("q0", 0.0)), {}

        def step(self, a):
            y = self.arm.step(float(np.asarray(a).ravel()[0]))
            return y, 0.0, False, False, {}
except Exception:  # gymnasium missing
    ArmEnv = None
