# Learned Dynamics Models vs. PID

ELEC 442 term report. PID control reacts only to the error it can already see, so friction, gear compliance and payload changes limit how closely a robot joint follows a reference. This project compares three controllers on a simulated single joint built from the course RR arm model, with Stribeck friction, a compliant gear with backlash, and a tip payload.

| | Controller | Idea |
|---|---|---|
| **M1** | Tuned PID | Baseline, no model |
| **M2** | PID + neural network feedforward | A network predicts the torque the motion needs; PID corrects the rest |
| **M3** | Learned-model MPC (PETS style) | An ensemble of networks predicts the next state; CEM plans torques ahead |

Tasks: **T1** smooth sine tracking, **T2** stop-and-reverse moves, **T3** T1 with a payload the networks never saw.

**Report:** [`paper/ELEC442_Term_Report.pdf`](paper/ELEC442_Term_Report.pdf) (also `.docx`, `.tex` and [`report.md`](paper/report.md)).

## Results

RMS tracking error in mrad, mean ± std over 5 seeds, 20k training samples.

| | M1 PID | M2 PID + NN FF | M3 Learned MPC |
|---|---|---|---|
| T1 smooth | 17.55 ± 0.00 | 0.38 ± 0.10 | 0.44 ± 0.06 |
| T2 reversals | 16.06 ± 0.00 | 1.16 ± 0.19 | 0.47 ± 0.05 |
| T3 new payload | 24.85 ± 0.00 | 7.02 ± 0.09 | 12.12 ± 0.16 |
| Compute per step | 0.007 ms | 0.031 ms | 85.8 ms |

- Both learned methods cut the PID error by more than 90% on the nominal tasks, and about 5,000 samples (50 s of motion) are enough.
- M3 is best on reversals but is 8.6 times too slow for the 10 ms control period on one CPU core.
- On the unseen payload M2 degrades less than M3, because its PID part still corrects the missing torque.

## Repository layout

```
config.yaml        all plant, PID and data parameters (single source of truth)
plant/             single-joint arm (arm_env.py) and a Python port of the course RR Simulink model
controllers/       PID (M1), PID + feedforward (M2), CEM-based MPC (M3 and an oracle version)
models/            inverse model for M2, probabilistic ensemble for M3
data/              data collection script and the dataset used (dataset.npz)
experiments/       experiment runner, timing, extra checks, plots and final checks
results/           results.csv, summaries, trained models and run logs
figures/           all figures used in the report
report/            report builder: one content source rendered to PDF, Word, LaTeX and Markdown
paper/             the built report
simulink/          course RR_planar.slx and the script that exports its reference run
tests/             plant verification (P1 to P7), metric and results tests
docs/              design decisions, review notes and the final check log
```

## Reproduce

```bash
pip install -r requirements.txt

python -m pytest tests                 # plant checks, metrics, results (about 5 s)
python data/collect.py                 # training data -> data/dataset.npz
python experiments/run_all.py 10       # train models and run all experiments (about 25 min, 10 workers)
python experiments/bench.py            # compute time per step (run with nothing else busy)
python experiments/extra_checks.py     # backlash, anti-windup and step-response checks
python experiments/gravity_pid.py      # PID + gravity compensation reference
python experiments/plots.py            # figures/ and results tables
python report/build_report.py          # paper/ (PDF, DOCX, TEX, MD)
python experiments/final_checks.py     # consistency and reproducibility checks -> docs/CHECKS.md
```

The Simulink reference run (`results/simulink_state_x.csv`) is already included. To regenerate it, run `simulink/export_simulink.m` in MATLAB.

To build the LaTeX version, compile `paper/ELEC442_Term_Report.tex` with pdflatex from inside `paper/` (figures are read from `../figures`). On Overleaf, upload the `.tex` file together with the `figures/` folder.

## References

1. A. Nagabandi, G. Kahn, R. S. Fearing, and S. Levine, "Neural network dynamics for model-based deep reinforcement learning with model-free fine-tuning," ICRA 2018. [arXiv:1708.02596](https://arxiv.org/abs/1708.02596)
2. K. Chua, R. Calandra, R. McAllister, and S. Levine, "Deep reinforcement learning in a handful of trials using probabilistic dynamics models," NeurIPS 2018. [arXiv:1805.12114](https://arxiv.org/abs/1805.12114)

The full reference list is in the report.
