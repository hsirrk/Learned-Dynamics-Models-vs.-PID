"""M3: sampling-based MPC (CEM) with a learned probabilistic ensemble (PETS style).
Also an oracle variant that plans with the exact rigid-link model (upper bound for the planner)."""
import math
import numpy as np
import torch

torch.set_num_threads(1)


class CEMPlanner:
    def __init__(self, step_fn, n_part, Ts=0.01, H=20, N=200, iters=4, elites=20, alpha=0.1,
                 sigma0=10.0, tau_max=100.0, w_v=0.05, lam=2e-8, tau_init=30.0, seed=0, noise_dim=None):
        self.step_fn, self.P, self.Ts, self.H, self.N = step_fn, n_part, Ts, H, N
        self.iters, self.elites, self.alpha, self.sigma0 = iters, elites, alpha, sigma0
        self.tau_max, self.w_v, self.lam, self.tau_init = tau_max, w_v, lam, tau_init
        self.noise_dim = noise_dim
        self.g = torch.Generator().manual_seed(seed)
        self.last_info = 0.0
        self.reset()

    def reset(self):
        self.mu = torch.full((self.H,), float(self.tau_init))
        self.prev = float(self.tau_init)
        self.last_info = 0.0

    def cost(self, s0, taus, rq, rv, eps):
        """s0 (2,), taus (N,H), rq/rv (H,), eps (H,P,1,2) or None -> cost (N,)"""
        N, H = taus.shape
        s = s0.view(1, 1, 2).expand(self.P, N, 2)
        c = torch.zeros(N)
        prev = torch.full((N,), self.prev)
        for h in range(H):
            s = self.step_fn(s, taus[:, h], None if eps is None else eps[h])
            e = s[..., 0] - rq[h]; ev = s[..., 1] - rv[h]
            c = c + (e ** 2 + self.w_v * ev ** 2).mean(0) + self.lam * (taus[:, h] - prev) ** 2
            prev = taus[:, h]
        return c

    def plan(self, t, y, ref):
        H = self.H
        r = np.array([ref(t + (j + 1) * self.Ts)[:2] for j in range(H)])
        rq = torch.tensor(r[:, 0], dtype=torch.float32); rv = torch.tensor(r[:, 1], dtype=torch.float32)
        s0 = torch.tensor(y, dtype=torch.float32)
        eps = None if self.noise_dim is None else torch.randn(H, self.P, 1, self.noise_dim, generator=self.g)
        mu = torch.cat([self.mu[1:], self.mu[-1:]])
        sig = torch.full((H,), self.sigma0)
        for _ in range(self.iters):
            taus = (mu + sig * torch.randn(self.N, H, generator=self.g)).clamp(-self.tau_max, self.tau_max)
            c = self.cost(s0, taus, rq, rv, eps)
            el = taus[torch.topk(-c, self.elites).indices]
            mu = self.alpha * mu + (1 - self.alpha) * el.mean(0)
            sig = self.alpha * sig + (1 - self.alpha) * el.std(0)
        self.mu = mu
        u = float(mu[0].clamp(-self.tau_max, self.tau_max))
        self.prev = u
        return u

    def act(self, t, y, ref):
        return self.plan(t, y, ref)


def ensemble_step_fn(model):
    def f(s, tau, eps):
        x = torch.cat([s, tau.view(1, -1, 1).expand(s.shape[0], -1, 1)], -1)
        return s + model.predict(x, sample=eps.expand(-1, s.shape[1], -1))
    return f


class LearnedMPC(CEMPlanner):
    def __init__(self, model, tau_init=30.0, seed=0, **kw):
        super().__init__(ensemble_step_fn(model), model.E, tau_init=tau_init, seed=seed, noise_dim=2, **kw)
        self.model = model

    def act(self, t, y, ref):
        u = self.plan(t, y, ref)
        # ensemble disagreement: spread of members' mean predictions for the chosen torque (rad/s)
        with torch.no_grad():
            s = torch.tensor(y, dtype=torch.float32).view(1, 1, 2).expand(self.P, 1, 2)
            x = torch.cat([s, torch.full((self.P, 1, 1), u)], -1)
            mu, _ = self.model.forward((x - self.model.xm) / self.model.xs)
            self.last_info = float((mu * self.model.ys).std(0).max())
        return u


def oracle_step_fn(arm, substeps=2):
    """Rigid-link exact model (Stribeck friction, gravity, nominal payload), RK4, torch batched."""
    c = arm.c
    J, Gc, b, Fc, Fs, vs, eps_ = arm.J, arm.Gc, c["b"], c["Fc"], c["Fs"], c["vs"], c["eps"]
    h = c["ctrl_dt"] / substeps

    def acc(q, v, tau):
        fr = (Fc + (Fs - Fc) * torch.exp(-(v / vs) ** 2)) * torch.tanh(v / eps_)
        return (tau - b * v - fr - Gc * torch.cos(q)) / J

    def f(s, tau, eps):
        q, v = s[..., 0], s[..., 1]
        tau = tau.view(1, -1)
        for _ in range(substeps):
            k1q, k1v = v, acc(q, v, tau)
            k2q, k2v = v + 0.5 * h * k1v, acc(q + 0.5 * h * k1q, v + 0.5 * h * k1v, tau)
            k3q, k3v = v + 0.5 * h * k2v, acc(q + 0.5 * h * k2q, v + 0.5 * h * k2v, tau)
            k4q, k4v = v + h * k3v, acc(q + h * k3q, v + h * k3v, tau)
            q = q + h / 6 * (k1q + 2 * k2q + 2 * k3q + k4q)
            v = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        return torch.stack([q, v], -1)
    return f


class OracleMPC(CEMPlanner):
    def __init__(self, arm, seed=0, **kw):
        super().__init__(oracle_step_fn(arm), 1, seed=seed, noise_dim=None, **kw)
