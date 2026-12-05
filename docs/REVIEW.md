# Review of the report (paper/report.md) and the work behind it

Every finding below was checked against the code, the results files or the figures, and then fixed. The PDF, Word file and Markdown are now built from one source (`report/build_report.py`).

## Correctness fixes
| # | Finding | Evidence | Fix |
|---|---|---|---|
| 1 | The report blamed PID's error on "lag and gravity". Gravity is not the cause. | New run `experiments/gravity_pid.py`: PID + gravity compensation gives 17.51 mrad on T1 against 17.55 for plain PID. | Text now says the error comes from the inertial torque; gravity-compensated PID added to Table 4. |
| 2 | "Ensemble spread does not rise on T3" was too strong. | Mean spread is 0.68 mrad/s on T1 and 0.78 on T3 (+15%). | Text says it rises 15%, well inside its normal swing. |
| 3 | The ensemble was described as trained on "bootstrap resamples". | `models/ensemble.py` draws independent random minibatches per member from the full data. | Wording corrected (own initial weights and own random minibatches). |
| 4 | Oracle MPC on T3 was called "exact". | It plans with the nominal payload. | Setup states both references use the nominal payload. |
| 5 | M2 training targets use noise-free simulator states, which was not stated. | `models/inverse.py` uses `qtrue`, `qdtrue`. | Stated in Setup and in Limitations. |
| 6 | "4 N·m torque noise" read as if it applied to all data. | Only the PID data runs add it. | Clarified. |
| 7 | One limitation said gravity compensation would close the gap. | See finding 1. | Now says inertia feedforward would, gravity compensation alone does not. |

## Figure fixes
| Figure | Problem | Fix |
|---|---|---|
| Fig. 1 (T1 tracking) | Legend covered the curves. | Legend moved above the plot. |
| Fig. 5 (ensemble spread) | Axis in rad/s with long decimals. | Now in mrad/s. |
| Fig. 7 (backlash) | Motor vs link angle plot showed a straight line; the 20 mrad loop was invisible because the link drifted 4.7 rad. | Replaced with the gear gap over time, with the ±δ dead zone marked. |
| Fig. 8 (data coverage) | Axis label "qd". | Uses q̇. |
| Fig. 9 (model error) | Odd x ticks (2.5, 7.5...). | Ticks at the tested horizons 1, 5, 10, 20. |
| Fig. 3 | Error bars ran off the log axis. | Lower limit fixed. |

## Writing
- Shorter sentences, plainer words, and every Discussion subsection opens with a bold one-line answer.
- No em or en dashes anywhere (checked in the PDF, Word and Markdown text).
- Hyphens are only used inside compound words (model-based, zero-order hold).

## What was checked and found correct
- All numbers in the Abstract and Conclusion match the results tables.
- RMS values recomputed from raw logs match `results.csv` exactly.
- Three experiment runs and one model training were repeated and matched exactly.
- Hand calculations (D11 = 5 kg·m², G1 = 3g cos q, holding torques 29.43 and 39.24 N·m, RK4 step argument) are correct.
- 15 unit tests pass.

## Still for you to check
- References: Hewing et al. [12] venue and year are from your skeleton, not confirmed by search. [13] is cited as arXiv. Textbooks [3] and [6] were cited from memory.
- Page limit for the course (the PDF is 12 pages including a 2-page appendix).
- Author line says "Krish".
