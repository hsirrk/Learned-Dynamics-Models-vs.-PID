"""Stage 1: train models. Stage 2: closed-loop runs. Results -> results/results.csv. Resumable."""
import os, sys, json, time, pickle
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import multiprocessing as mp

RES = os.path.join(ROOT, "results")
MOD = os.path.join(RES, "models")
LOG = os.path.join(RES, "logs")
SIZES = [1000, 5000, 20000, 50000]
SEEDS = [0, 1, 2, 3, 4]
MAIN_N = 20000


def _imports():
    import torch
    torch.set_num_threads(1)
    from experiments.common import run, CFG, TS
    from controllers.pid import PID
    from controllers.pid_ff import PIDFF, AnalyticFF
    from controllers.mpc import LearnedMPC, OracleMPC
    from models.inverse import InverseModel, load_split
    from models.ensemble import Ensemble, train_ensemble, multistep_error
    from plant.arm_env import Arm
    return locals()


def mk_pid(m):
    c = m["CFG"]["pid"]
    return m["PID"](c["Kp"], c["Ki"], c["Kd"], m["TS"], c["N"], m["CFG"]["plant"]["tau_max"])


def train_job(a):
    n, seed = a
    out = os.path.join(MOD, f"q_{n}_{seed}.json")
    if os.path.exists(out):
        return None
    m = _imports()
    import torch
    d, tr, va = m["load_split"](os.path.join(ROOT, "data", "dataset.npz"), n, seed)
    inv = m["InverseModel"]().fit(d, tr, va, seed=seed)
    pickle.dump(inv, open(os.path.join(MOD, f"inv_{n}_{seed}.pkl"), "wb"))
    t0 = time.time()
    ens = m["train_ensemble"](d, tr, va, seed=seed)
    tau_mean = float(d["tau"][tr].mean())
    torch.save({"sd": ens.state_dict(), "tau_mean": tau_mean}, os.path.join(MOD, f"ens_{n}_{seed}.pt"))
    ms = m["multistep_error"](ens, d, va)
    q = dict(n=n, seed=seed, inv_val_rms_Nm=inv.val_rms, ens_val_mse_norm=ens.val_mse_norm,
             multistep_q_mrad={h: v[0] for h, v in ms.items()}, multistep_qd_mrads={h: v[1] for h, v in ms.items()},
             ens_train_s=time.time() - t0, n_traj=len(tr))
    json.dump(q, open(out, "w"))
    return q


def load_ens(n, seed, m):
    import torch
    ck = torch.load(os.path.join(MOD, f"ens_{n}_{seed}.pt"))
    e = m["Ensemble"](); e.load_state_dict(ck["sd"]); e.eval()
    return e, ck["tau_mean"]


def eval_job(a):
    ctrl, task, seed, n = a
    m = _imports()
    run = m["run"]
    if ctrl == "M1":
        c = m["PIDFF"](mk_pid(m))
    elif ctrl == "M2":
        inv = pickle.load(open(os.path.join(MOD, f"inv_{n}_{seed}.pkl"), "rb"))
        c = m["PIDFF"](mk_pid(m), ff=inv.ff)
    elif ctrl == "M2_analytic":
        c = m["PIDFF"](mk_pid(m), ff=m["AnalyticFF"](m["Arm"]()))
    elif ctrl == "M3":
        e, tm = load_ens(n, seed, m)
        c = m["LearnedMPC"](e, tau_init=tm, seed=seed)
    elif ctrl == "M3_oracle":
        c = m["OracleMPC"](m["Arm"](), seed=seed)
    o = run(c, task, seed=seed)
    if seed == 0 and n in (0, MAIN_N):
        np.savez_compressed(os.path.join(LOG, f"{ctrl}_{task}.npz"), t=o["t"], q=o["q"], r=o["r"], u=o["u"], info=o["info"])
    return dict(task=task, ctrl=ctrl, seed=seed, n_data=n, rms_mrad=o["rms"], max_mrad=o["maxerr"],
                ms_step_loaded=o["ms_step"], sat_frac=o["sat_frac"])


def build_jobs():
    jobs = []
    for s in SEEDS:
        for t in ("T1", "T2", "T3"):
            jobs.append(("M1", t, s, 0))
            jobs.append(("M2_analytic", t, s, 0))
            jobs.append(("M3_oracle", t, s, 0))
    for n in SIZES:
        for s in SEEDS:
            for t in ("T1", "T2", "T3"):
                jobs.append(("M2", t, s, n))
                if t != "T3" or n == MAIN_N:
                    jobs.append(("M3", t, s, n))
    # slow M3 / oracle jobs first for load balance
    jobs.sort(key=lambda j: 0 if j[0] in ("M3", "M3_oracle") else 1)
    return jobs


def main(workers=10):
    os.makedirs(MOD, exist_ok=True); os.makedirs(LOG, exist_ok=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        tj = [(n, s) for n in SIZES[::-1] for s in SEEDS]
        t0 = time.time()
        for q in pool.imap_unordered(train_job, tj):
            if q: print("trained", q["n"], q["seed"], round(time.time() - t0), flush=True)
        part = os.path.join(RES, "results_partial.jsonl")
        rows = []
        jobs = build_jobs()
        done = set()
        if os.path.exists(part):
            for line in open(part):
                r = json.loads(line); rows.append(r); done.add((r["ctrl"], r["task"], r["seed"], r["n_data"]))
        todo = [j for j in jobs if j not in done]
        print("eval jobs todo", len(todo), "of", len(jobs), flush=True)
        with open(part, "a") as f:
            for i, r in enumerate(pool.imap_unordered(eval_job, todo)):
                rows.append(r); f.write(json.dumps(r) + "\n"); f.flush()
                if i % 10 == 0: print(i, len(todo), round(time.time() - t0), flush=True)
    import pandas as pd
    df = pd.DataFrame(rows).sort_values(["ctrl", "task", "n_data", "seed"])
    df.to_csv(os.path.join(RES, "results.csv"), index=False)
    print("rows", len(df), "nan", int(df.isna().sum().sum()))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
