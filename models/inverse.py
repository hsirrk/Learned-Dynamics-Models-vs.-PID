"""M2 inverse model: (q, qd, qdd) -> torque. Small tanh MLP, numpy forward for fast inference."""
import numpy as np, torch, torch.nn as nn


def load_split(path, n_samples, seed, n_val=12, steps=1000):
    d = np.load(path)
    n_traj = d["tau"].shape[0]
    rng = np.random.default_rng(10_000 + seed)
    perm = rng.permutation(n_traj)
    # fixed validation set (last 12 by index order), training pool permuted per seed
    val_idx = np.arange(n_traj - n_val, n_traj)
    pool = rng.permutation(n_traj - n_val)
    n_tr = max(1, int(round(n_samples / steps)))
    tr_idx = pool[:n_tr]
    return d, tr_idx, val_idx


class InverseModel:
    def __init__(self, hidden=64):
        self.hidden = hidden
        self.net = None

    def _xy(self, d, idx, ts=0.01):
        """Inputs: step-mean motion (q, qd, qdd) achieved under zero-order-hold torque tau_k."""
        q, qd = d["qtrue"][idx], d["qdtrue"][idx]
        qm = 0.5 * (q[:, 1:] + q[:, :-1]); qdm = 0.5 * (qd[:, 1:] + qd[:, :-1])
        qddm = (qd[:, 1:] - qd[:, :-1]) / ts
        X = np.stack([qm, qdm, qddm], -1).reshape(-1, 3)
        Y = d["tau"][idx][:, :-1].reshape(-1, 1)
        return X, Y

    def fit(self, d, tr_idx, val_idx, seed=0, max_epochs=150, patience=10, lr=2e-3, bs=512):
        torch.manual_seed(seed); np.random.seed(seed)
        X, Y = self._xy(d, tr_idx); Xv, Yv = self._xy(d, val_idx)
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-6
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-6
        f = lambda a, m, s: torch.tensor((a - m) / s, dtype=torch.float32)
        Xt, Yt, Xvt, Yvt = f(X, self.xm, self.xs), f(Y, self.ym, self.ys), f(Xv, self.xm, self.xs), f(Yv, self.ym, self.ys)
        h = self.hidden
        self.net = nn.Sequential(nn.Linear(3, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        best, bad, best_sd = 1e9, 0, None
        n = len(Xt)
        for ep in range(max_epochs):
            p = torch.randperm(n)
            for i in range(0, n, bs):
                b = p[i:i + bs]
                loss = ((self.net(Xt[b]) - Yt[b]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                v = ((self.net(Xvt) - Yvt) ** 2).mean().item()
            if v < best - 1e-7:
                best, bad = v, 0
                best_sd = {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience: break
        self.net.load_state_dict(best_sd)
        self._np()
        # torque RMS error on validation set (N m)
        pred = self.predict(Xv)
        self.val_rms = float(np.sqrt(np.mean((pred - Yv[:, 0]) ** 2)))
        return self

    def _np(self):
        sd = {k: v.numpy().astype(np.float64) for k, v in self.net.state_dict().items()}
        self.W = [sd["0.weight"], sd["2.weight"], sd["4.weight"]]
        self.B = [sd["0.bias"], sd["2.bias"], sd["4.bias"]]

    def predict(self, X):
        x = (np.atleast_2d(X) - self.xm) / self.xs
        x = np.tanh(x @ self.W[0].T + self.B[0])
        x = np.tanh(x @ self.W[1].T + self.B[1])
        x = x @ self.W[2].T + self.B[2]
        return x[:, 0] * self.ys[0] + self.ym[0]

    def ff(self, r):
        """r = (q_d, qd_d, qdd_d) -> torque."""
        return float(self.predict(np.array([[r[0], r[1], r[2]]]))[0])
