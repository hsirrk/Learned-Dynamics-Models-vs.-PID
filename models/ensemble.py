"""M3 forward model: bootstrap ensemble of probabilistic MLPs (PETS style).
Input [q, qd, tau] -> Gaussian over delta [dq, dqd]. Batched over members with bmm."""
import numpy as np, torch, torch.nn as nn

torch.set_num_threads(1)


class BLinear(nn.Module):
    def __init__(self, E, i, o):
        super().__init__()
        self.w = nn.Parameter(torch.randn(E, i, o) / (2 * i ** 0.5))
        self.b = nn.Parameter(torch.zeros(E, 1, o))

    def forward(self, x):
        return torch.baddbmm(self.b, x, self.w)


class Ensemble(nn.Module):
    def __init__(self, E=5, hidden=64, layers=3, din=3, dout=2):
        super().__init__()
        self.E, self.dout = E, dout
        dims = [din] + [hidden] * layers
        self.hid = nn.ModuleList([BLinear(E, dims[i], dims[i + 1]) for i in range(layers)])
        self.out = BLinear(E, hidden, 2 * dout)
        self.max_lv = nn.Parameter(torch.full((1, 1, dout), 0.5))
        self.min_lv = nn.Parameter(torch.full((1, 1, dout), -8.0))
        self.act = nn.SiLU()
        self.register_buffer("xm", torch.zeros(din)); self.register_buffer("xs", torch.ones(din))
        self.register_buffer("ym", torch.zeros(dout)); self.register_buffer("ys", torch.ones(dout))

    def forward(self, xn):
        h = xn
        for l in self.hid:
            h = self.act(l(h))
        o = self.out(h)
        mu, lv = o[..., :self.dout], o[..., self.dout:]
        lv = self.max_lv - nn.functional.softplus(self.max_lv - lv)
        lv = self.min_lv + nn.functional.softplus(lv - self.min_lv)
        return mu, lv

    @torch.no_grad()
    def predict(self, x, sample=None):
        """x: (E, B, 3) raw. Returns raw next-state delta; sample = (E,B,dout) standard normal or None."""
        mu, lv = self.forward((x - self.xm) / self.xs)
        if sample is not None:
            mu = mu + torch.exp(0.5 * lv) * sample
        return mu * self.ys + self.ym

    def fit(self, X, Y, Xv, Yv, seed=0, steps=6000, bs=128, lr=1e-3, eval_every=250, patience=8):
        g = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        X, Y, Xv, Yv = [torch.tensor(a, dtype=torch.float32) for a in (X, Y, Xv, Yv)]
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-6
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-6
        Xn, Yn = (X - self.xm) / self.xs, (Y - self.ym) / self.ys
        Xvn, Yvn = (Xv - self.xm) / self.xs, (Yv - self.ym) / self.ys
        opt = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=1e-5)
        n = len(Xn)
        best, bad, best_sd = 1e9, 0, None
        for it in range(1, steps + 1):
            idx = torch.randint(0, n, (self.E, bs), generator=g)  # per member resampling = bootstrap
            xb, yb = Xn[idx], Yn[idx]
            mu, lv = self.forward(xb)
            loss = (((mu - yb) ** 2) * torch.exp(-lv) + lv).mean() + 0.01 * (self.max_lv.sum() - self.min_lv.sum())
            opt.zero_grad(); loss.backward(); opt.step()
            if it % eval_every == 0:
                with torch.no_grad():
                    m, _ = self.forward(Xvn.unsqueeze(0).expand(self.E, -1, -1))
                    v = ((m - Yvn) ** 2).mean().item()
                if v < best - 1e-6:
                    best, bad = v, 0
                    best_sd = {k: t.clone() for k, t in self.state_dict().items()}
                else:
                    bad += 1
                    if bad >= patience: break
        self.load_state_dict(best_sd)
        self.val_mse_norm = best
        return self


def make_xy(d, idx):
    y, yn, tau = d["y"][idx], d["ynext"][idx], d["tau"][idx]
    X = np.concatenate([y, tau[..., None]], -1).reshape(-1, 3)
    Y = (yn - y).reshape(-1, 2)
    return X, Y


def train_ensemble(d, tr_idx, val_idx, seed=0, **kw):
    X, Y = make_xy(d, tr_idx); Xv, Yv = make_xy(d, val_idx)
    torch.manual_seed(seed)
    m = Ensemble().fit(X, Y, Xv, Yv, seed=seed, **kw)
    return m


@torch.no_grad()
def multistep_error(m, d, idx, horizons=(1, 5, 10, 20), stride=5):
    """Open-loop RMS error of q (mrad) and qd (mrad/s) using the mean of member means."""
    y, tau, ytrue = d["y"][idx], d["tau"][idx], d["ynext"][idx]
    H = max(horizons)
    n_tr, T = tau.shape
    starts = np.arange(0, T - H, stride)
    s = torch.tensor(np.stack([y[i, starts] for i in range(n_tr)]).reshape(-1, 2), dtype=torch.float32)
    traj_i = np.repeat(np.arange(n_tr), len(starts)); st = np.tile(starts, n_tr)
    out = {}
    for h in range(1, H + 1):
        u = torch.tensor(tau[traj_i, st + h - 1], dtype=torch.float32)
        x = torch.cat([s, u[:, None]], -1).unsqueeze(0).expand(m.E, -1, -1)
        s = s + m.predict(x).mean(0)
        if h in horizons:
            tgt = torch.tensor(ytrue[traj_i, st + h - 1], dtype=torch.float32)
            out[h] = (((s - tgt) ** 2).mean(0).sqrt() * 1e3).tolist()
    return out
