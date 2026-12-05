"""All figures and tables are generated from results/ only."""
import os, sys, json, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results"); FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 300, "legend.frameon": False})
COL = {"M1": "#D55E00", "M2": "#0072B2", "M3": "#009E73", "ref": "#000000"}
NAME = {"M1": "M1 PID", "M2": "M2 PID + NN FF", "M3": "M3 Learned MPC"}
MAIN_N = 20000

df = pd.read_csv(os.path.join(RES, "results.csv"))


def sel(ctrl, task, n=None):
    d = df[(df.ctrl == ctrl) & (df.task == task)]
    if n is not None:
        d = d[d.n_data == n]
    return d


def ms(ctrl, task, col, n=None):
    v = sel(ctrl, task, n)[col].values
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def fmt(m, s, d=2):
    return f"{m:.{d}f} ± {s:.{d}f}"


def log(ctrl, task):
    p = os.path.join(RES, "logs", f"{ctrl}_{task}.npz")
    return np.load(p)


# ---- Table 5.1 -------------------------------------------------------------------
bench = json.load(open(os.path.join(RES, "timing.json"))) if os.path.exists(os.path.join(RES, "timing.json")) else {}
rows = []
for task, metric, col, label in (("T1", "RMS error (mrad)", "rms_mrad", "T1 smooth"), ("T2", "RMS error (mrad)", "rms_mrad", "T2 reversals"),
                                 ("T2", "Max error (mrad)", "max_mrad", "T2 reversals"), ("T3", "RMS error (mrad)", "rms_mrad", "T3 new payload")):
    r = [label, metric]
    for c in ("M1", "M2", "M3"):
        m, s = ms(c, task, col, 0 if c == "M1" else MAIN_N)
        r.append(fmt(m, s))
    rows.append(r)
rows.append(["All", "Compute per step (ms)"] + [f"{bench.get(c, float('nan')):.2f}" for c in ("M1", "M2", "M3")])
rows.append(["All", "Training samples used", "0", f"{MAIN_N:,}", f"{MAIN_N:,}"])
tab = pd.DataFrame(rows, columns=["Task", "Metric", "M1 PID", "M2 PID + NN FF", "M3 Learned MPC"])
tab.to_csv(os.path.join(RES, "table_main.csv"), index=False)

# ---- summary numbers for the text -------------------------------------------------
S = {}
for task in ("T1", "T2", "T3"):
    for c in ("M1", "M2", "M3", "M2_analytic", "M3_oracle"):
        n = 0 if c in ("M1", "M2_analytic", "M3_oracle") else MAIN_N
        m, s = ms(c, task, "rms_mrad", n); S[f"{c}_{task}_rms"] = [m, s]
        m, s = ms(c, task, "max_mrad", n); S[f"{c}_{task}_max"] = [m, s]
    for c in ("M2", "M3"):
        S[f"{c}_{task}_cut_pct"] = 100 * (1 - S[f"{c}_{task}_rms"][0] / S[f"M1_{task}_rms"][0])
for c in ("M2", "M3"):
    for task in ("T1", "T2"):
        sub = df[(df.ctrl == c) & (df.task == task)].groupby("n_data").rms_mrad.mean()
        S[f"{c}_{task}_by_n"] = sub.to_dict()
        beat = [n for n, v in sub.items() if v < S[f"M1_{task}_rms"][0]]
        S[f"{c}_{task}_first_n_beating_M1"] = int(min(beat)) if beat else None
    S[f"{c}_T3_degradation_x"] = S[f"{c}_T3_rms"][0] / S[f"{c}_T1_rms"][0]
S["M1_T3_degradation_x"] = S["M1_T3_rms"][0] / S["M1_T1_rms"][0]
S["sat_frac_mean"] = df.groupby("ctrl").sat_frac.mean().to_dict()
json.dump(S, open(os.path.join(RES, "summary.json"), "w"), indent=1, default=float)

# ---- Fig 1: T1 tracking -----------------------------------------------------------
fig, ax = plt.subplots(2, 1, figsize=(7, 5), sharex=True, gridspec_kw={"height_ratios": [2, 1.4]})
L = {c: log(c, "T1") for c in ("M1", "M2", "M3")}
t = L["M1"]["t"]
ax[0].plot(t, L["M1"]["r"], "--", color=COL["ref"], lw=1.2, label="Reference")
for c in ("M1", "M2", "M3"):
    ax[0].plot(t, L[c]["q"], color=COL[c], lw=1.2, label=NAME[c])
ax[0].set_ylabel("Joint angle (rad)"); ax[0].legend(ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
for c in ("M1", "M2", "M3"):
    ax[1].plot(t, (L[c]["q"] - L[c]["r"]) * 1e3, color=COL[c], lw=1.0, label=NAME[c])
ax[1].set_ylabel("Tracking error (mrad)"); ax[1].set_xlabel("Time (s)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_T1_tracking.png")); plt.close(fig)

# ---- Fig 2: T2 reversal zoom ------------------------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(7, 6), sharex=True, gridspec_kw={"height_ratios": [1.6, 1.2, 1.2]})
L = {c: log(c, "T2") for c in ("M1", "M2", "M3")}
t = L["M1"]["t"]; m = (t >= 1.8) & (t <= 3.4)
ax[0].plot(t[m], L["M1"]["r"][m], "--", color=COL["ref"], label="Reference")
for c in ("M1", "M2", "M3"):
    ax[0].plot(t[m], L[c]["q"][m], color=COL[c], label=NAME[c])
ax[0].set_ylabel("Angle (rad)"); ax[0].legend(fontsize=8, ncol=2)
for c in ("M1", "M2", "M3"):
    ax[1].plot(t[m], (L[c]["q"][m] - L[c]["r"][m]) * 1e3, color=COL[c])
ax[1].set_ylabel("Error (mrad)")
for c in ("M1", "M2", "M3"):
    ax[2].plot(t[m], L[c]["u"][m], color=COL[c])
ax[2].set_ylabel("Torque (N·m)"); ax[2].set_xlabel("Time (s)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_T2_reversal.png")); plt.close(fig)

# ---- Fig 3: RMS vs samples --------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(8, 3.4), sharey=False)
for a, task in zip(ax, ("T1", "T2")):
    a.axhline(S[f"M1_{task}_rms"][0], ls="--", color=COL["M1"], label=NAME["M1"])
    for c in ("M2", "M3"):
        g = df[(df.ctrl == c) & (df.task == task)].groupby("n_data").rms_mrad
        a.errorbar(g.mean().index, g.mean().values, yerr=g.std(ddof=1).values, color=COL[c], marker="o", capsize=3, label=NAME[c])
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("Training samples"); a.set_title(task)
ax[0].set_ylabel("RMS error (mrad)"); ax[0].legend(fontsize=8)
for a in ax: a.set_ylim(bottom=0.2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_rms_vs_samples.png")); plt.close(fig)

# ---- Fig 4: nominal vs new payload -------------------------------------------------
fig, ax = plt.subplots(figsize=(5.5, 3.4))
w = 0.35; x = np.arange(3)
for i, (task, lab) in enumerate((("T1", "Nominal payload (T1)"), ("T3", "New payload (T3)"))):
    mm = [ms(c, task, "rms_mrad", 0 if c == "M1" else MAIN_N) for c in ("M1", "M2", "M3")]
    ax.bar(x + (i - 0.5) * w, [a for a, b in mm], w, yerr=[b for a, b in mm], capsize=3, label=lab,
           color=["#9ecae1", "#3182bd"][i], edgecolor="black", linewidth=0.5)
ax.set_xticks(x); ax.set_xticklabels([NAME[c] for c in ("M1", "M2", "M3")], fontsize=8)
ax.set_ylabel("RMS error (mrad)"); ax.set_yscale("log"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig4_payload.png")); plt.close(fig)

# ---- Fig 5: ensemble disagreement -------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 3))
for task, c in (("T1", "#009E73"), ("T3", "#CC79A7")):
    L3 = log("M3", task)
    ax.plot(L3["t"], L3["info"] * 1e3, color=c, lw=1, label=f"{task} ({'nominal' if task == 'T1' else 'new'} payload)")
ax.set_xlabel("Time (s)"); ax.set_ylabel("Ensemble spread (mrad/s)"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig5_ensemble_disagreement.png")); plt.close(fig)

# ---- Appendix figures ---------------------------------------------------------------
from plant import rr_reference as rr
d = np.loadtxt(os.path.join(RES, "simulink_state_x.csv"), delimiter=",")
t, X = rr.simulate(10.0)
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(d[:10001, 0], d[:10001, 1], lw=2.5, color="#999999", label="Simulink q1")
ax.plot(t, X[:, 0], "k--", lw=1, label="Python q1")
ax.plot(d[:10001, 0], d[:10001, 2], lw=2.5, color="#bbbbbb", label="Simulink q2")
ax.plot(t, X[:, 1], "--", color="#D55E00", lw=1, label="Python q2")
ax.set_xlabel("Time (s)"); ax.set_ylabel("Angle (rad)"); ax.legend(fontsize=8, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "figA1_simulink_match.png")); plt.close(fig)

lp = np.load(os.path.join(RES, "P5_loop.npy"))
fig, ax = plt.subplots(figsize=(6, 2.8))
tt = (np.arange(lp.shape[1]) + 1) * 0.01
ax.plot(tt, (lp[1] - lp[0]) * 1e3, lw=1, color="#0072B2", label=r"Gear gap $\theta_m - q$")
for v in (-10, 10): ax.axhline(v, ls="--", color="k", lw=0.8)
ax.set_xlabel("Time (s)"); ax.set_ylabel(r"$\theta_m - q$ (mrad)"); ax.legend(fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "figA2_backlash_loop.png")); plt.close(fig)

dd = np.load(os.path.join(ROOT, "data", "dataset.npz"))
fig, ax = plt.subplots(1, 3, figsize=(9, 2.8))
for a, key, lab, rng_ in ((ax[0], "qtrue", "q (rad)", (-0.5, 0.5)), (ax[1], "qdtrue", r"$\dot{q}$ (rad/s)", (-1.9, 1.9)), (ax[2], "tau", "Torque (N·m)", None)):
    a.hist(dd[key].ravel(), bins=80, color="#0072B2", alpha=0.8); a.set_xlabel(lab); a.set_yscale("log")
    if rng_: a.axvspan(*rng_, color="#D55E00", alpha=0.2)
ax[0].set_ylabel("Samples")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "figA3_data_coverage.png")); plt.close(fig)

qs = [json.load(open(f)) for f in glob.glob(os.path.join(RES, "models", "q_*_*.json"))]
fig, ax = plt.subplots(figsize=(5.5, 3.2))
for n in (1000, 5000, 20000, 50000):
    e = np.array([[v for h, v in q["multistep_q_mrad"].items()] for q in qs if q["n"] == n])
    hs = [int(h) for h in qs[0]["multistep_q_mrad"].keys()]
    ax.errorbar(hs, e.mean(0), yerr=e.std(0), marker="o", capsize=2, label=f"{n:,} samples")
ax.set_xticks([1, 5, 10, 20]); ax.set_xlabel("Prediction horizon (steps of 10 ms)"); ax.set_ylabel("RMS error in q (mrad)"); ax.set_yscale("log"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "figA4_multistep.png")); plt.close(fig)

w = np.load(os.path.join(RES, "windup.npz")); st = np.load(os.path.join(RES, "step.npy"))
fig, ax = plt.subplots(1, 2, figsize=(8, 3))
tt = np.arange(500) * 0.01
ax[0].plot(tt, w["without"], color=COL["M1"], label="No anti-windup"); ax[0].plot(tt, w["with_antiwindup"], color=COL["M3"], label="Clamping")
ax[0].axhline(1.2, ls="--", color="k", lw=0.8); ax[0].set_xlabel("Time (s)"); ax[0].set_ylabel("Angle (rad)"); ax[0].legend(fontsize=8)
ax[1].plot(np.arange(400) * 0.01, st, color=COL["M2"]); ax[1].axhline(0.4, ls="--", color="k", lw=0.8)
ax[1].set_xlabel("Time (s)"); ax[1].set_ylabel("Angle (rad)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "figA5_pid_checks.png")); plt.close(fig)
print(tab.to_string()); print(json.dumps({k: v for k, v in S.items() if 'cut' in k or 'first_n' in k}, indent=1))
