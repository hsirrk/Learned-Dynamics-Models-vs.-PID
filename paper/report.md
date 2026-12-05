# Learned Dynamics Models vs. PID: Tracking Control of a Single Robot Joint with Friction and Payload Change

*ELEC 442 Term Report · Krish · December 2026*

## Abstract

PID control reacts only to the error it can already see, so friction, gear compliance and payload changes limit how closely a robot joint follows a reference. This report compares three controllers on a simulated single joint built from the course RR arm model, with Stribeck friction, a compliant gear with backlash, and a tip payload: a tuned PID (M1), PID plus a neural network feedforward (M2), and model predictive control with a learned ensemble model (M3). On smooth tracking, M2 and M3 reduce the RMS error from 17.6 mrad to 0.38 and 0.44 mrad. On stop-and-reverse motions M3 is best at 0.47 mrad (M2: 1.16 mrad), but it needs 85.8 ms per control step against 0.03 ms for M2. With a payload the networks never saw, M2 holds 7.0 mrad while M3 rises to 12.1 mrad. About 5,000 training samples are enough for both. PID is fine when about a degree of error is acceptable, a learned feedforward gives the best value for accurate tracking, and learned MPC is only worth it with spare compute and a well-known payload.

## 1. Introduction

PID is the default controller for robot joints because it needs no plant model and is easy to tune. Its weakness is that it is purely reactive: an error has to appear before the controller does anything about it. Friction, gear backlash and payload changes therefore force conservative gains and leave visible tracking errors.

The idea tested here is to learn how the joint behaves from recorded data and then use that knowledge in one of two ways. In M2 a neural network predicts the torque the motion needs, and PID only corrects what is left. In M3 a neural network predicts the next state, and a model predictive controller (MPC) uses it to plan torques ahead of time.

Recent work suggests this can be done with little data. Nagabandi et al. [1] controlled simulated legged robots with a neural network model and a simple sampling-based MPC, and Chua et al. [2] matched the best model-free learners with far fewer samples by using ensembles of probabilistic networks. Both papers compare against other learning methods, not against PID. That comparison is what this report adds.

The report makes three contributions:

- a focused review of PID, PID with learned feedforward, and MPC with a learned model;
- a controlled simulation of all three on one joint, over three tasks and five seeds, with exact-model versions of M2 and M3 as upper bounds;
- practical guidance on when each approach is worth its data, compute and risk.

Section 2 covers the background, Section 3 the literature, Section 4 the setup, Section 5 the results and Section 6 the discussion. Section 7 concludes.

## 2. Background

### 2.1 Plant model

The plant comes from the RR planar arm model used in class, which is the standard two-link model in [3]: two 1 m links with 1 kg point masses at their ends. Locking the elbow (q2 = 0) turns it into one rigid 2 m arm, and the outer mass becomes the payload m_p at L = l1 + l2 = 2 m from the joint. The link obeys

$$ (J + m_p L^2)\,\ddot{q} = \tau_t - b\,\dot{q} - F_f(\dot{q}) - (m_1 l_1 + m_p L)\,g\cos q \qquad (1) $$

where J = m1 l1² is the arm inertia, b is viscous friction and τ_t is the torque that reaches the link through the gear. Friction follows a smoothed Stribeck curve [4]:

$$ F_f(v) = \left[F_c + (F_s - F_c)\,e^{-(v/v_s)^2}\right]\tanh\left(\frac{v}{\epsilon}\right) \qquad (2) $$

The motor drives the link through a stiff spring and damper with a dead zone of half-width δ [5]:

$$ J_m\ddot{\theta} = \tau - \tau_t,\qquad \tau_t = k\,\mathrm{dz}(\theta - q,\delta) + c\,(\dot{\theta} - \dot{q}) \qquad (3) $$

$$ \mathrm{dz}(x,\delta) = \max(|x| - \delta,\,0)\,\mathrm{sgn}(x) \qquad (4) $$

The damping term only acts while the gear teeth are in contact. As a hand check, setting q2 = 0 in the RR model gives the terms below. They match Eq. (1), since J + m_p L² = 1 + 4 = 5 kg·m² and (m1 l1 + m_p L) g = 3g.

$$ D_{11} = (m_1 + m_2)l_1^2 + m_2 l_2^2 + 2m_2 l_1 l_2 = 2 + 1 + 2 = 5\ \mathrm{kg\,m^2} \qquad (5) $$

$$ G_1 = \left[(m_1 + m_2)l_1 + m_2 l_2\right] g\cos q_1 = 3g\cos q_1 = 29.43\cos q_1\ \mathrm{N\,m} \qquad (6) $$

### 2.2 PID and its limits

The baseline is a PID controller with a filtered derivative [6]:

$$ u(s) = \left(K_p + \frac{K_i}{s} + \frac{K_d\,s}{T_f s + 1}\right)E(s) \qquad (7) $$

It has three weak spots on this plant. First, accelerating a 5 kg·m² arm takes torque that PID only produces after an error has built up. Second, gravity needs up to 29 N·m, which only the integrator can supply, so every start has a transient. Third, stiction can stop the joint short of its target while the integrator slowly creeps it in, and a saturated motor winds the integrator up. Clamping the integrator during saturation removes the last problem. The classical fix for the first two is model-based feedforward [4], which is what M2 learns from data.

### 2.3 Neural networks as function approximators

A feedforward network (multilayer perceptron, MLP) maps an input vector to an output vector through layers of weighted sums and nonlinear activations. Training adjusts the weights by gradient descent to minimise the mean squared error on recorded data. This report uses networks in two ways: an inverse model maps a desired motion to the torque that produces it (M2), and a forward model maps the current state and torque to the next state (M3).

$$ \min_{\phi}\ \frac{1}{N}\sum_{k=1}^{N}\left(f_\phi(q_k,\dot q_k,\ddot q_k) - \tau_k\right)^2 \qquad (8) $$

### 2.4 Model predictive control with a learned model

At every step the controller simulates many candidate torque sequences through the learned model, keeps the cheapest one, applies only its first torque and then repeats. This is called receding-horizon control. The cost over a horizon of H steps is

$$ C = \sum_{j=1}^{H}\left[(q_j - q_j^d)^2 + w_v(\dot q_j - \dot q_j^d)^2\right] + \lambda\sum_{j=1}^{H}(\tau_j - \tau_{j-1})^2 \qquad (9) $$

The optimiser is the cross-entropy method (CEM). It samples sequences from a Gaussian, keeps the best few (the elites) and moves the Gaussian towards them:

$$ \mu \leftarrow \alpha\,\mu + (1-\alpha)\,\bar{\tau}_{\mathrm{elite}},\qquad \sigma \leftarrow \alpha\,\sigma + (1-\alpha)\,\mathrm{std}(\tau_{\mathrm{elite}}) \qquad (10) $$

Instead of one network, PETS [2] uses an ensemble. Where the members disagree, the model is uncertain, and each simulated trajectory (particle) follows one member so the uncertainty carries into the plan.

## 3. Literature review

### 3.1 Model learning for robot control

Nguyen-Tuong and Peters [7] survey learned forward and inverse models for robots. Learning a model is attractive because friction, payload and wear are hard to model by hand. The main risk is that a learned model can be badly wrong away from its training data. For this study, that makes the payload test (T3) the critical one.

### 3.2 M2: learned feedforward and residual learning

Lewis et al. [8] develop neural network friction and dynamics compensation for manipulators and back it with Lyapunov stability proofs. Residual learning follows the same spirit: a learned term is added to an existing controller, as in Johannink et al. [9] on a real assembly task and Silver et al. [10] in simulation. The classical controller keeps the system safe and the network only fixes what the model misses. M2 follows this pattern.

### 3.3 M3: MPC with learned dynamics models

Nagabandi et al. [1] pair a deterministic network with random-shooting MPC and learn locomotion from under four hours of random-action data. Model bias limits their final performance, so they add model-free fine-tuning to reach the best results. Chua et al. [2] (PETS) add probabilistic ensembles and CEM, and match model-free results with 8 to 125 times fewer samples. Williams et al. [11] give a related sampling-based MPC, and Hewing et al. [12] review learning-based MPC with safety guarantees. For comparing classical and learned controllers on one plant, safe-control-gym [13] is the closest benchmark; it also randomises inertial properties, much like T3 changes the payload. The simulator interface here follows Gymnasium Pendulum [14], and [15] shows a similar single-joint arm with network identification and MPC.

### 3.4 Summary table

**Table 1.** The three mechanisms side by side. Data and compute values were measured in this study.

| Mechanism | Representative work | Data needed | Compute per step | Stability guarantee | Weakness |
|---|---|---|---|---|---|
| M1 PID | Textbook [6] | None | 0.007 ms | Classical gain and phase margins | Reactive only |
| M2 PID + NN feedforward | Lewis et al. [8]; Johannink et al. [9] | About 5k samples | 0.031 ms | PID loop unchanged; Lyapunov results exist [8] | Only as good as its training range |
| M3 Learned MPC | Nagabandi et al. [1]; Chua et al. [2] | About 5k samples | 85.8 ms | None for a neural model | Model bias, compute, unseen payload |

## 4. Experimental setup

### 4.1 Simulator

The plant, Eqs. (1) to (4), is written in Python and integrated with fourth-order Runge-Kutta (RK4) at 1 kHz. The controllers run at 100 Hz with a zero-order hold. The gear mode has a natural frequency of about √(k/J_m) = 316 rad/s, so ω·dt = 0.32, far inside the RK4 stability limit of about 2.8. Halving the step changes the joint angle by only 3e-7 rad. The Python model was checked against the course Simulink model: with zero torque they agree to 1e-11 rad over the first 5 s and stay within 1 mrad for 25.4 s, after which the chaotic double pendulum makes them drift apart (Figure 6). The controllers only see the link encoder (q and q̇ with Gaussian noise); the motor states are hidden.

**Table 2.** Plant parameters (generated from config.yaml).

| Parameter | Symbol | Value | Unit |
|---|---|---|---|
| Arm mass, length | m_1, l_1 | 1, 1 | kg, m |
| Arm inertia | J = m_1 l_1² | 1 | kg·m² |
| Nominal payload (at L = 2 m) | m_p | 1.0 | kg |
| T3 payload | m_p | 1.5 | kg |
| Total inertia, nominal / T3 | J + m_p L² | 5 / 7 | kg·m² |
| Viscous friction | b | 0.5 | N·m·s/rad |
| Coulomb / static friction | F_c / F_s | 2.0 / 3.0 | N·m |
| Stribeck velocity | v_s | 0.05 | rad/s |
| Backlash half-width | δ | 0.01 | rad |
| Motor inertia | J_m | 0.05 | kg·m² |
| Gear stiffness / damping | k / c | 5000 / 20 | N·m/rad, N·m·s/rad |
| Torque limit | τ_max | 100 | N·m |
| Sensor noise (q / q̇) |  | 1e-04 / 1e-03 | rad, rad/s |
| Plant step / control period |  | 1 / 10 | ms |

The torque limit is 100 N·m because T3 needs about 69 N·m at its peak (7 kg·m² times 4.9 rad/s², plus 34 N·m of gravity). A 50 N·m limit would saturate.

### 4.2 Controllers

M1 (PID). The gains come from placing a triple closed-loop pole at p = 8 rad/s on the rigid plant:

$$ K_p = 3p^2 J = 960,\qquad K_i = p^3 J = 2560,\qquad K_d = 3pJ - b = 119.5 \qquad (11) $$

The derivative filter is T_f = (K_d/K_p)/10. Allowing 1.5 sample periods of delay, the loop has a 8.2 dB gain margin and a 33.8° phase margin at a crossover of 25 rad/s. A 0.1 rad step overshoots by 4.9% and settles in 1.38 s. A gain sweep on T1 preferred p = 20, but that leaves only 0.1 dB of gain margin, so p = 8 was kept. Only T1 was used for tuning. Clamping anti-windup works as intended: a 1.2 rad step with a 60 N·m limit overshoots by 2.61 rad without it and 0.06 rad with it (Figure 10).

M2 (PID + NN feedforward). A network with two hidden layers of 64 tanh units maps (q_d, q̇_d, q̈_d) to a feedforward torque, and the PID from M1 is kept unchanged:

$$ \tau_k = f_\phi\left(q^d_k,\dot q^d_k,\ddot q^d_k\right) + u^{\mathrm{PID}}_k \qquad (12) $$

It is trained with Eq. (8). Each target is the applied torque, paired with the average motion it produced over that 10 ms step, taken from the simulator states.

M3 (learned MPC). The model takes [q, q̇, τ] and outputs a Gaussian over the one-step change in [q, q̇]. The ensemble has 5 members with three hidden layers of 64 SiLU units. Each member gets its own initial weights and its own random minibatches, and all are trained on the Gaussian negative log-likelihood

$$ \mathcal{L} = \frac{1}{N}\sum_k \left[(\Delta s_k - \mu_\theta)^{\top}\Sigma_\theta^{-1}(\Delta s_k - \mu_\theta) + \ln\det\Sigma_\theta\right] \qquad (13) $$

The planner is CEM with a horizon of H = 20 steps (0.2 s), 200 candidate sequences, 20 elites, 4 iterations, α = 0.1 and 5 particles (one per member, as in PETS). The cost is Eq. (9) with w_v = 0.05 and λ = 2e-8. There is no penalty on torque size, because holding the arm up already takes about 30 N·m. Only the first torque is applied and the plan is shifted forward for the next step. The networks and the sample budget are smaller than in [2] so that the planner fits on one CPU core.

### 4.3 Data collection and training

All data were recorded at the nominal payload: 62 runs of 10 s at 100 Hz (62,000 samples). There are 21 runs of random torque pulses with soft joint stops at ±1 rad, 21 runs of PID tracking random sine references and 20 runs of PID tracking random point-to-point moves; the PID runs add 4 N·m of random torque noise. Twelve runs are held out for validation and the other 50 form the training pool. For each seed the pool is shuffled and the first 1, 5, 20 or 50 runs are used (1k, 5k, 20k and 50k samples), so the subsets are nested. Data are split by run rather than by sample, because neighbouring samples are nearly identical. Both networks use Adam [16] with early stopping on the validation runs: M2 with a learning rate of 2e-3, M3 with 1e-3 for at most 6,000 steps. Every seed trains its own models, so the spread over seeds includes the choice of data and the initial weights. Figure 8 shows that the data cover the range the tasks need.

### 4.4 Tasks and metrics

- **T1, smooth tracking:** q_d = 0.5 sin(2π · 0.5 t) rad for 10 s at the nominal payload.
- **T2, velocity reversals:** a 10 s trapezoid between 0, +0.5 and −0.5 rad. Each move takes 1 s and is followed by a 0.5 s hold. Quintic blends keep q̈_d finite. There are five reversals.
- **T3, payload change:** T1 again with m_p = 1.5 kg, which the networks never saw.

$$ e_k = q_k - q^d_k,\qquad \mathrm{RMS} = \sqrt{\frac{1}{N}\sum_{k} e_k^2} \qquad (14) $$

The metrics are RMS error, maximum error, median controller time per step and the number of training samples. The first second of each run is ignored, because the integrator starts at zero while gravity already pulls with 29 N·m. Every condition is run with seeds 0 to 4, which change the sensor noise, the training subset, the initial weights and the CEM samples; results are mean ± standard deviation. Compute time was measured on one core of an AMD laptop CPU (family 23, model 96) with PyTorch, one thread, no GPU and nothing else running. Two reference controllers mark the best each learned method could do: M2 with the exact analytic inverse dynamics, and M3 planning with the exact rigid-link model (oracle MPC). Both references use the nominal payload, like the learned models. A third reference, PID with nominal gravity compensation, checks how much of the PID error is due to gravity alone.

## 5. Results

### 5.1 Main results table

Both learned controllers cut the error by more than an order of magnitude on the nominal tasks (Table 3). On T1, M2 and M3 reach 0.38 and 0.44 mrad, against 17.6 mrad for PID. On T2, M3 reaches 0.47 mrad and M2 1.16 mrad, against 16.1 mrad. On T3, M2 gives 7.02 mrad, M3 12.1 mrad and PID 24.8 mrad. M3 needs 85.8 ms per step (95th percentile 127.0 ms), which is 8.6 times the 10 ms control period. The M1 spread is below 0.01 mrad because sensor noise barely affects it.

**Table 3.** Main results with 20k training samples (mean ± std over 5 seeds). Compute is the median per control step.

| Task | Metric | M1 PID | M2 PID + NN FF | M3 Learned MPC |
|---|---|---|---|---|
| T1 smooth | RMS error (mrad) | 17.55 ± 0.00 | 0.38 ± 0.10 | 0.44 ± 0.06 |
| T2 reversals | RMS error (mrad) | 16.06 ± 0.00 | 1.16 ± 0.19 | 0.47 ± 0.05 |
| T2 reversals | Max error (mrad) | 33.80 ± 0.06 | 2.61 ± 0.54 | 1.18 ± 0.16 |
| T3 new payload | RMS error (mrad) | 24.85 ± 0.00 | 7.02 ± 0.09 | 12.12 ± 0.16 |
| All | Compute per step (ms) | 0.01 | 0.03 | 85.78 |
| All | Training samples used | 0 | 20,000 | 20,000 |

**Table 4.** RMS error (mrad) of the learned controllers next to their exact-model references, and of PID with gravity compensation.

| Task | M2 learned | M2 exact FF | M3 learned | M3 oracle MPC | PID + gravity comp. |
|---|---|---|---|---|---|
| T1 | 0.38 ± 0.10 | 0.35 ± 0.01 | 0.44 ± 0.06 | 0.32 ± 0.02 | 17.51 ± 0.00 |
| T2 | 1.16 ± 0.19 | 0.63 ± 0.01 | 0.47 ± 0.05 | 0.30 ± 0.07 | 15.92 ± 0.00 |
| T3 | 7.02 ± 0.09 | 7.23 ± 0.00 | 12.12 ± 0.16 | 12.34 ± 0.08 | 24.77 ± 0.00 |

Table 4 shows that the learned controllers come close to their exact-model references. On T1 and T3 the learned and exact versions are within the seed spread. On T2 the exact versions are better (0.63 and 0.30 mrad), so learning costs some accuracy at the reversals. Gravity compensation alone hardly helps PID (17.51 against 17.55 mrad on T1).

### 5.2 Figures

Figure 1 shows T1. The PID error is a large sinusoid with a peak of 25.4 mrad, while the peaks for M2 and M3 are 0.82 and 1.25 mrad. Figure 2 zooms in on one reversal in T2. After the move, PID stops about 8 mrad short of the target and only creeps back slowly. M2 and M3 stay on the reference. Their torques are almost the same, but M3's is noisier because its planner works by random sampling.

![Figure 1](../figures/fig1_T1_tracking.png)

**Figure 1.** T1 tracking for seed 0. Top: reference and joint angle for the three controllers. Bottom: tracking error.

![Figure 2](../figures/fig2_T2_reversal.png)

**Figure 2.** One velocity reversal in T2 (seed 0). The move runs from 2.0 to 3.0 s. Top: angle. Middle: error. Bottom: applied torque.

Figure 3 shows how the error falls with more training data. With 1k samples (a single 10 s run) both methods are unreliable, with seed spreads of 2.7 and 5.9 mrad on T1. With 5k samples M2 reaches 0.65 mrad and M3 0.50 mrad on T1, and M3 stays flat at about 0.53 mrad on T2. Figure 4 compares the nominal and the new payload.

![Figure 3](../figures/fig3_rms_vs_samples.png)

**Figure 3.** RMS error against the number of training samples (log axes). Dashed line: M1. Error bars: std over 5 seeds.

![Figure 4](../figures/fig4_payload.png)

**Figure 4.** RMS error with the nominal payload (T1) and the new payload (T3), on a log axis.

Figure 5 plots the ensemble spread, which is the standard deviation across members of the predicted one-step change in q̇. It averages 0.68 mrad/s on T1 and 0.78 mrad/s on T3, so it rises by only 15%, well inside its normal swing during each cycle.

![Figure 5](../figures/fig5_ensemble_disagreement.png)

**Figure 5.** Ensemble spread of M3 on T1 and T3 (seed 0, 20k samples).

## 6. Discussion

### 6.1 RQ1: When do learned methods beat PID?

**The learned methods beat PID on every task.**  M2 and M3 remove 98% and 97% of the PID error on T1, and 93% and 97% on T2.

The reason is anticipation. Most of the PID error comes from the torque needed to accelerate the arm, which PID can only produce once an error exists. Gravity is not the issue: adding gravity compensation leaves the PID error almost unchanged (17.51 against 17.55 mrad). The learned methods supply the inertial, gravity and friction torque straight from the reference, so the feedback has little left to correct. PID does about as well on T2 as on T1, so the reversals did not hurt it more than smooth motion. Stiction shows up as an offset of about 8 mrad after each stop rather than as hunting, and M3 handles it best (0.47 against 1.16 mrad for M2). PID is still good enough when the specification is loose: its worst error on T1 is 25.4 mrad, about 1.5°, and it needs no data, no training and only 0.007 ms per step.

### 6.2 RQ2: Data needs and out-of-distribution behaviour

**About 5,000 samples (50 s of motion) are enough.**  On the unseen payload both learned methods lose most of their advantage, and M3 loses more.

Even 1k samples beat PID on average, but the spread is large and the worst M3 seed reaches 14.5 mrad on T1. At 5k samples the T1 errors are 0.65 mrad for M2 and 0.50 mrad for M3, and more data adds little (0.38 and 0.44 mrad at 20k). M2 on T2 keeps improving (1.35, 1.16 and 0.78 mrad at 5k, 20k and 50k), because the friction jump at zero velocity is hard for a smooth network to fit. The model's own prediction error tells the same story: after 20 steps it is 22.4 mrad with 1k samples and 3.5 mrad with 5k (Figure 9).

Relative to T1, the T3 error grows 1.4 times for PID, 18 times for M2 and 27 times for M3. Both learned methods still beat PID (72% and 51% lower). As expected, M2 falls back towards PID, because the PID part corrects the missing torque. The exact-model references explain the rest: with the nominal payload the exact feedforward gives 7.23 mrad and oracle MPC 12.34 mrad, the same as the learned versions (7.02 and 12.12 mrad). So the loss comes from the payload mismatch, not from poor learning. M3 has no integral action, so when its model thinks the arm is lighter than it is, it under-supplies torque at every step and the arm sags.

The ensemble did not warn about the new payload. A heavier payload changes how torque turns into acceleration, but the model inputs (q, q̇, τ) stay inside the training range, so the members keep agreeing. Ensemble disagreement detects gaps in the input data, not a changed hidden parameter. Catching a payload change would need a payload estimate or an integral term in the MPC.

### 6.3 RQ3: Compute cost and stability

**M3 costs about 2,700 times more compute than M2 and is not real time here.**  M1 and M2 keep the PID stability margins; M3 has no guarantee.

The median time per step is 0.007 ms for M1, 0.031 ms for M2 and 85.8 ms for M3 (oracle MPC: 92.1 ms), against a 10 ms control period. M2 is a network of about 4,400 multiply-adds and would run on a small microcontroller. M3 runs 80 small network passes in sequence every step (4 CEM iterations × 20 horizon steps), which is slow in PyTorch on one CPU core. It would need a shorter horizon, fewer candidates, compiled code or a faster processor.

On stability, M1 has classical margins (8.2 dB and 34°). In M2 the feedforward depends only on the reference, so it sits outside the feedback loop and leaves those margins unchanged; a poor feedforward only acts as a bounded disturbance. Neural compensators with Lyapunov proofs exist [8], though not for this exact scheme. M3 with a neural model has no formal guarantee. None of the runs saturated the motor or went unstable, but that is evidence, not proof. Safe learning-based MPC [12] is the research answer to this gap.

### 6.4 Hybrid vs. full replacement

**The hybrid M2 gives the best return for its cost.**  M2 and M3 tie on T1 (0.38 and 0.44 mrad, within about two standard deviations). M3 wins on T2 (0.47 against 1.16 mrad) and M2 wins on T3 (7.0 against 12.1 mrad). Both need about the same data, but M2 runs in 0.03 ms with a safe PID underneath, while M3 needs a forward model, an online optimiser and 85.8 ms. Replacing PID entirely is only worth considering when reversals with strong friction dominate, compute is plentiful and the plant does not change.

### 6.5 Limitations

- Simulation only, with one joint. Real friction, backlash and sensors may behave differently from the model.
- Only the link encoder is used and the noise is Gaussian. There are no sensor delays or quantisation.
- Backlash had little effect. Gravity keeps the gear loaded on one side, so the gap is in the dead zone only about 4% of the time and gear compliance dominates. A horizontal arm or a larger gap would test backlash properly.
- PID was tuned on T1 only, with the stability margins as the limit, and no method got extra tuning. Gravity compensation alone does not close the gap, but a PID with inertia feedforward would.
- The M2 training targets use the simulator's noise-free states. On hardware they would come from filtered sensor data.
- Five seeds per condition, so small differences such as M2 against M3 on T1 are not conclusive. The M3 networks and CEM budget were reduced to fit one CPU core.
- Compute times depend on the implementation and the CPU.

## 7. Conclusion

This report asked how much a learned dynamics model improves joint tracking over PID, and at what cost in data and compute. On a simulated joint with friction and a compliant gear, M2 and M3 cut the RMS error from 17.6 mrad to 0.38 and 0.44 mrad on smooth tracking, and about 5,000 samples were enough. With an unseen payload, M2 held 7.0 mrad against 12.1 mrad for M3, and M3 needed 85.8 ms per step. Use PID when about a degree of error is acceptable. Add a learned feedforward when accurate tracking is needed and the plant stays close to the training data. Use learned-model MPC only when reversals and friction dominate, there is compute for a 100 Hz planner, and the payload is known or estimated. Natural next steps are a multi-joint arm, a hardware test, a payload estimator or integral action in the MPC, and safe MPC.

## References

[1] A. Nagabandi, G. Kahn, R. S. Fearing, and S. Levine, "Neural network dynamics for model-based deep reinforcement learning with model-free fine-tuning," in Proc. IEEE Int. Conf. Robot. Autom. (ICRA), 2018.  
[2] K. Chua, R. Calandra, R. McAllister, and S. Levine, "Deep reinforcement learning in a handful of trials using probabilistic dynamics models," in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2018.  
[3] B. Siciliano, L. Sciavicco, L. Villani, and G. Oriolo, Robotics: Modelling, Planning and Control. London, U.K.: Springer, 2009.  
[4] B. Armstrong-Hélouvry, P. Dupont, and C. Canudas de Wit, "A survey of models, analysis tools and compensation methods for the control of machines with friction," Automatica, vol. 30, no. 7, pp. 1083-1138, 1994.  
[5] M. Nordin and P.-O. Gutman, "Controlling mechanical systems with backlash: a survey," Automatica, vol. 38, no. 10, pp. 1633-1649, 2002.  
[6] K. J. Åström and T. Hägglund, Advanced PID Control. Research Triangle Park, NC, USA: ISA, 2006.  
[7] D. Nguyen-Tuong and J. Peters, "Model learning for robot control: a survey," Cogn. Process., vol. 12, no. 4, pp. 319-340, 2011.  
[8] F. L. Lewis, S. Jagannathan, and A. Yesildirek, Neural Network Control of Robot Manipulators and Nonlinear Systems. London, U.K.: Taylor & Francis, 1999.  
[9] T. Johannink et al., "Residual reinforcement learning for robot control," in Proc. IEEE Int. Conf. Robot. Autom. (ICRA), 2019, pp. 6023-6029.  
[10] T. Silver, K. Allen, J. Tenenbaum, and L. Kaelbling, "Residual policy learning," arXiv:1812.06298, 2018.  
[11] G. Williams et al., "Information theoretic MPC for model-based reinforcement learning," in Proc. IEEE Int. Conf. Robot. Autom. (ICRA), 2017, pp. 1714-1721.  
[12] L. Hewing, K. P. Wabersich, M. Menner, and M. N. Zeilinger, "Learning-based model predictive control: toward safe learning in control," Annu. Rev. Control Robot. Auton. Syst., 2020.  
[13] Z. Yuan et al., "safe-control-gym: a unified benchmark suite for safe learning-based control and reinforcement learning in robotics," arXiv:2109.06325, 2022.  
[14] Farama Foundation, "Gymnasium: Pendulum-v1 environment." [Online]. Available: https://gymnasium.farama.org/environments/classic_control/pendulum/  
[15] "ann_elucubrations: robot arm," GitHub repository. [Online]. Available: https://github.com/poine/ann_elucubrations  
[16] D. P. Kingma and J. Ba, "Adam: a method for stochastic optimization," in Proc. Int. Conf. Learn. Represent. (ICLR), 2015.  

## Appendix A: Verification and extra figures

**Table 5.** Plant verification tests (all automated in tests/test_plant.py).

| Check | Result | Status |
|---|---|---|
| P1 Simulink match | error 1e-11 rad at 5 s; within 1 mrad for 25.4 s | Pass |
| P2 Energy | relative drift 2.1e-13 over 10 s (no friction) | Pass |
| P3 Holding torque | 3g cos q holds the arm still | Pass |
| P4 Stiction | moves 1.1 mrad in 1 s at 0.8 F_s, 0.26 rad at 1.5 F_s | Pass |
| P5 Backlash | gap swings over 24.0 mrad (2δ = 20 mrad) | Pass |
| P6 Step size | 1 ms against 0.5 ms: 3.1e-07 rad | Pass |
| P7 Payload | holding torque 4g cos q and J = 7 kg·m² | Pass |

Network sizes: the M2 inverse model is 3-64-64-1 (tanh); the M3 ensemble is 5 members of 3-64-64-64-4 (SiLU, mean and log-variance outputs). All code, data and logs are in the project folder, and every table and figure is generated from results/results.csv.

![Figure 6](../figures/figA1_simulink_match.png)

**Figure 6.** Course Simulink model against the Python version, zero torque, first 10 s.

![Figure 7](../figures/figA2_backlash_loop.png)

**Figure 7.** Gear gap θ_m − q under a slow torque sine without gravity. The gap crosses the dead zone (dashed lines at ±δ) every time the torque changes sign.

![Figure 8](../figures/figA3_data_coverage.png)

**Figure 8.** Training data coverage. The shaded bands are the ranges used by T1 and T2.

![Figure 9](../figures/figA4_multistep.png)

**Figure 9.** Open-loop prediction error of the ensemble (mean of members) on the held-out runs.

![Figure 10](../figures/figA5_pid_checks.png)

**Figure 10.** Left: anti-windup test with a 60 N·m limit. Right: 0.1 rad step response of M1.
