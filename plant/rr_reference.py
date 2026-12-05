"""Python port of the course RR_planar Simulink model (m1=m2=1, l1=l2=1, g=9.81).
State x = [q1, q2, qd1, qd2], zero torque by default, angles from horizontal."""
import numpy as np
from scipy.integrate import solve_ivp

M1 = M2 = L1 = L2 = 1.0
G = 9.81


def qdd(u, x):
    q1, q2, d1, d2 = x
    D = np.array([[(M1 + M2) * L1 ** 2 + M2 * L2 ** 2 + 2 * M2 * L1 * L2 * np.cos(q2),
                   M2 * L2 * (L2 + L1 * np.cos(q2))],
                  [M2 * L2 * (L2 + L1 * np.cos(q2)), M2 * L2 ** 2]])
    C = np.array([-M2 * L1 * L2 * np.sin(q2) * d2 * (2 * d1 + d2),
                  M2 * L1 * L2 * np.sin(q2) * d1 ** 2])
    Gv = np.array([(M1 + M2) * G * L1 * np.cos(q1) + M2 * G * L2 * np.cos(q1 + q2),
                   M2 * G * L2 * np.cos(q1 + q2)])
    return np.linalg.solve(D, np.asarray(u) - C - Gv)


def simulate(T=30.0, dt=0.001, u=(0.0, 0.0), x0=(0, 0, 0, 0)):
    f = lambda t, x: np.concatenate([x[2:], qdd(u, x)])
    t = np.arange(0, T + dt / 2, dt)
    sol = solve_ivp(f, (0, T), x0, t_eval=t, method="DOP853", rtol=1e-11, atol=1e-12)
    return sol.t, sol.y.T


def locked_elbow_D11_G1(q):
    """Hand check: D11 and G1 with q2 = 0."""
    D11 = (M1 + M2) * L1 ** 2 + M2 * L2 ** 2 + 2 * M2 * L1 * L2
    G1 = (M1 + M2) * G * L1 * np.cos(q) + M2 * G * L2 * np.cos(q)
    return D11, G1


if __name__ == "__main__":
    t, x = simulate(5.0)
    print(x[-1])
    print(locked_elbow_D11_G1(0.0))
