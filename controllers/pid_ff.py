import math
from controllers.pid import PID


class PIDFF:
    """M2: tau = tau_ff(q_d, qd_d, qdd_d) + PID(e). ff=None gives plain PID (M1)."""

    def __init__(self, pid, ff=None):
        self.pid, self.ff = pid, ff

    def reset(self):
        self.pid.reset()

    @property
    def last_info(self):
        return 0.0

    def act(self, t, y, ref):
        r = ref(t)
        u_ff = self.ff(r) if self.ff is not None else 0.0
        return u_ff + self.pid.pid(r[0] - y[0])


class AnalyticFF:
    """Upper bound: exact inverse dynamics of the rigid link at nominal payload."""

    def __init__(self, arm):
        self.arm = arm

    def __call__(self, r):
        a = self.arm
        q, qd, qdd = r
        return a.J * qdd + a.visc(qd) + a.fric(qd) + a.Gc * math.cos(q)
