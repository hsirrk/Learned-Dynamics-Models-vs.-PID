import numpy as np


class PID:
    """Discrete PID with filtered derivative and clamping anti-windup (torque saturation)."""

    def __init__(self, Kp, Ki, Kd, Ts=0.01, N=10.0, umax=100.0, antiwindup=True):
        self.Kp, self.Ki, self.Kd, self.Ts, self.N, self.umax = Kp, Ki, Kd, Ts, N, umax
        self.Td = Kd / Kp if Kp else 0.0
        self.Tf = max(self.Td / N, 1e-6)
        self.aw = antiwindup
        self.reset()

    def reset(self):
        self.I = 0.0
        self.xf = None
        self.last_info = 0.0

    def pid(self, e):
        if self.xf is None:
            self.xf = e
        a = self.Ts / (self.Tf + self.Ts)
        self.xf = self.xf + a * (e - self.xf)          # low-pass of e
        d = (e - self.xf) / self.Tf                      # filtered derivative
        u_unsat = self.Kp * e + self.I + self.Kd * d
        u = float(np.clip(u_unsat, -self.umax, self.umax))
        if (not self.aw) or (u == u_unsat) or (e * u_unsat < 0):
            self.I += self.Ki * e * self.Ts
        return u

    def act(self, t, y, ref):
        r = ref(t)[0]
        return self.pid(r - y[0])
