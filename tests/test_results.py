import os, sys, json
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def test_results_complete():
    df = pd.read_csv(os.path.join(RES, "results.csv"))
    assert df.isna().sum().sum() == 0
    exp = 0
    exp += 3 * 5 * 3                      # M1, M2_analytic, M3_oracle on T1..T3, 5 seeds
    exp += 4 * 5 * 3                      # M2: 4 sizes x 5 seeds x 3 tasks
    exp += 4 * 5 * 2 + 5                  # M3: 4 sizes x 5 seeds x (T1,T2) + T3 at 20k
    assert len(df) == exp, (len(df), exp)
    assert df.duplicated(["ctrl", "task", "seed", "n_data"]).sum() == 0


def test_oracle_mpc_tracks_well_on_nominal_tasks():
    df = pd.read_csv(os.path.join(RES, "results.csv"))
    o = df[(df.ctrl == "M3_oracle") & (df.task.isin(["T1", "T2"]))].rms_mrad.mean()
    m1 = df[(df.ctrl == "M1") & (df.task.isin(["T1", "T2"]))].rms_mrad.mean()
    assert o < 0.2 * m1


def test_analytic_ff_upper_bounds_learned_m2_on_T1():
    df = pd.read_csv(os.path.join(RES, "results.csv"))
    a = df[(df.ctrl == "M2_analytic") & (df.task == "T1")].rms_mrad.mean()
    m = df[(df.ctrl == "M2") & (df.task == "T1") & (df.n_data == 20000)].rms_mrad.mean()
    assert m < 3 * a + 1.0
