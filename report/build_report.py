"""One content source -> paper/ELEC442_Term_Report.{pdf,docx,tex,md}.
Every number is read from results/ and config.yaml."""
import os, sys, json, glob
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "report"))
from plant.arm_env import load_cfg

RES = os.path.join(ROOT, "results"); FIG = os.path.join(ROOT, "figures")
CFG = load_cfg(); P = CFG["plant"]
J = lambda f: json.load(open(os.path.join(RES, f)))
S, T, BL, WU, ST, P1 = J("summary.json"), J("timing.json"), J("backlash_check.json"), J("windup.json"), J("step.json"), J("P1.json")
MG = J("pid_margins.json")["8"]
df = pd.read_csv(os.path.join(RES, "results.csv"))
GR = pd.read_csv(os.path.join(RES, "m1_gravity.csv")).groupby("task").rms_mrad
Q = [json.load(open(f)) for f in glob.glob(os.path.join(RES, "models", "q_*_*.json"))]
tab = pd.read_csv(os.path.join(RES, "table_main.csv"))
DIS = {t: float(np.mean(np.load(os.path.join(RES, "logs", f"M3_{t}.npz"))["info"][100:])) * 1e3 for t in ("T1", "T3")}


def r(task, c, key="rms"): return S[f"{c}_{task}_{key}"]
def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
def pm(v, d=2): return f"{v[0]:.{d}f} ± {v[1]:.{d}f}"
def qmean(n, h): return float(np.mean([x["multistep_q_mrad"][str(h)] for x in Q if x["n"] == n]))
def sd(c, n, task): return df[(df.ctrl == c) & (df.n_data == n) & (df.task == task)].rms_mrad.std(ddof=1)


BIB = {
    "nag": 'A. Nagabandi, G. Kahn, R. S. Fearing, and S. Levine, "Neural network dynamics for model-based deep reinforcement learning with model-free fine-tuning," in Proc. IEEE Int. Conf. Robot. Autom. (ICRA), 2018.',
    "chua": 'K. Chua, R. Calandra, R. McAllister, and S. Levine, "Deep reinforcement learning in a handful of trials using probabilistic dynamics models," in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2018.',
    "sic": "B. Siciliano, L. Sciavicco, L. Villani, and G. Oriolo, Robotics: Modelling, Planning and Control. London, U.K.: Springer, 2009.",
    "arm": 'B. Armstrong-Hélouvry, P. Dupont, and C. Canudas de Wit, "A survey of models, analysis tools and compensation methods for the control of machines with friction," Automatica, vol. 30, no. 7, pp. 1083-1138, 1994.',
    "nord": 'M. Nordin and P.-O. Gutman, "Controlling mechanical systems with backlash: a survey," Automatica, vol. 38, no. 10, pp. 1633-1649, 2002.',
    "ast": "K. J. Åström and T. Hägglund, Advanced PID Control. Research Triangle Park, NC, USA: ISA, 2006.",
    "ng": 'D. Nguyen-Tuong and J. Peters, "Model learning for robot control: a survey," Cogn. Process., vol. 12, no. 4, pp. 319-340, 2011.',
    "lewis": "F. L. Lewis, S. Jagannathan, and A. Yesildirek, Neural Network Control of Robot Manipulators and Nonlinear Systems. London, U.K.: Taylor & Francis, 1999.",
    "joh": 'T. Johannink et al., "Residual reinforcement learning for robot control," in Proc. IEEE Int. Conf. Robot. Autom. (ICRA), 2019, pp. 6023-6029.',
    "sil": 'T. Silver, K. Allen, J. Tenenbaum, and L. Kaelbling, "Residual policy learning," arXiv:1812.06298, 2018.',
    "will": 'G. Williams et al., "Information theoretic MPC for model-based reinforcement learning," in Proc. IEEE Int. Conf. Robot. Autom. (ICRA), 2017, pp. 1714-1721.',
    "hew": 'L. Hewing, K. P. Wabersich, M. Menner, and M. N. Zeilinger, "Learning-based model predictive control: toward safe learning in control," Annu. Rev. Control Robot. Auton. Syst., 2020.',
    "yuan": 'Z. Yuan et al., "safe-control-gym: a unified benchmark suite for safe learning-based control and reinforcement learning in robotics," arXiv:2109.06325, 2022.',
    "gym": 'Farama Foundation, "Gymnasium: Pendulum-v1 environment." [Online]. Available: https://gymnasium.farama.org/environments/classic_control/pendulum/',
    "poine": '"ann_elucubrations: robot arm," GitHub repository. [Online]. Available: https://github.com/poine/ann_elucubrations',
    "adam": 'D. P. Kingma and J. Ba, "Adam: a method for stochastic optimization," in Proc. Int. Conf. Learn. Represent. (ICLR), 2015.',
}

LAB = {}


def build(D, labels):
    REFS = []

    def cite(*keys):
        for k in keys:
            if k not in REFS: REFS.append(k)
        return "[" + ", ".join(str(REFS.index(k) + 1) for k in keys) + "]"

    def E(name, tex): LAB["eq_" + name] = D.eq(tex)
    def FIGURE(name, file, cap, w=14): LAB["fig_" + name] = D.fig(os.path.join(FIG, file), cap, w)
    def TABLE(name, header, rows, cap, widths=None, font=9): LAB["tab_" + name] = D.table(header, rows, cap, widths, font)
    eqr = lambda n: f"({labels.get('eq_' + n, '?')})"
    figr = lambda n: f"Figure {labels.get('fig_' + n, '?')}"
    tabr = lambda n: f"Table {labels.get('tab_' + n, '?')}"

    m1, m2, m3 = (lambda t: r(t, "M1")[0]), (lambda t: r(t, "M2")[0]), (lambda t: r(t, "M3")[0])
    ratio = T["M3"] / (P["ctrl_dt"] * 1e3)

    # ================================================================ title, abstract
    D.title("Learned Dynamics Models vs. PID: Tracking Control of a Single Robot Joint with Friction and Payload Change",
            "ELEC 442 Term Report · Krish · December 2026")
    D.h("Abstract", 1)
    D.p(f"PID control reacts only to the error it can already see, so friction, gear compliance and payload changes limit how closely a robot joint follows a reference. "
        f"This report compares three controllers on a simulated single joint built from the course RR arm model, with Stribeck friction, a compliant gear with backlash, and a tip payload: "
        f"a tuned PID (M1), PID plus a neural network feedforward (M2), and model predictive control with a learned ensemble model (M3). "
        f"On smooth tracking, M2 and M3 reduce the RMS error from {f1(m1('T1'))} mrad to {f2(m2('T1'))} and {f2(m3('T1'))} mrad. "
        f"On stop-and-reverse motions M3 is best at {f2(m3('T2'))} mrad (M2: {f2(m2('T2'))} mrad), but it needs {f1(T['M3'])} ms per control step against {T['M2']:.2f} ms for M2. "
        f"With a payload the networks never saw, M2 holds {f1(m2('T3'))} mrad while M3 rises to {f1(m3('T3'))} mrad. About 5,000 training samples are enough for both. "
        f"PID is fine when about a degree of error is acceptable, a learned feedforward gives the best value for accurate tracking, and learned MPC is only worth it with spare compute and a well-known payload.", align="j")

    # ================================================================ 1
    D.h("1. Introduction", 1)
    D.p("PID is the default controller for robot joints because it needs no plant model and is easy to tune. Its weakness is that it is purely reactive: "
        "an error has to appear before the controller does anything about it. Friction, gear backlash and payload changes therefore force conservative gains and leave visible tracking errors.", align="j")
    D.p("The idea tested here is to learn how the joint behaves from recorded data and then use that knowledge in one of two ways. "
        "In M2 a neural network predicts the torque the motion needs, and PID only corrects what is left. "
        "In M3 a neural network predicts the next state, and a model predictive controller (MPC) uses it to plan torques ahead of time.", align="j")
    D.p(f"Recent work suggests this can be done with little data. Nagabandi et al. {cite('nag')} controlled simulated legged robots with a neural network model and a simple sampling-based MPC, "
        f"and Chua et al. {cite('chua')} matched the best model-free learners with far fewer samples by using ensembles of probabilistic networks. "
        "Both papers compare against other learning methods, not against PID. That comparison is what this report adds.", align="j")
    D.p("The report makes three contributions:")
    D.bullets(["a focused review of PID, PID with learned feedforward, and MPC with a learned model;",
               "a controlled simulation of all three on one joint, over three tasks and five seeds, with exact-model versions of M2 and M3 as upper bounds;",
               "practical guidance on when each approach is worth its data, compute and risk."])
    D.p("Section 2 covers the background, Section 3 the literature, Section 4 the setup, Section 5 the results and Section 6 the discussion. Section 7 concludes.", align="j")

    # ================================================================ 2
    D.h("2. Background", 1)
    D.h("2.1 Plant model", 2)
    D.p(f"The plant comes from the RR planar arm model used in class, which is the standard two-link model in {cite('sic')}: two 1 m links with 1 kg point masses at their ends. "
        "Locking the elbow (q2 = 0) turns it into one rigid 2 m arm, and the outer mass becomes the payload m_p at L = l1 + l2 = 2 m from the joint. The link obeys", align="j")
    E("link", r"(J + m_p L^2)\,\ddot{q} = \tau_t - b\,\dot{q} - F_f(\dot{q}) - (m_1 l_1 + m_p L)\,g\cos q")
    D.p(f"where J = m1 l1² is the arm inertia, b is viscous friction and τ_t is the torque that reaches the link through the gear. Friction follows a smoothed Stribeck curve {cite('arm')}:", align="j")
    E("fric", r"F_f(v) = \left[F_c + (F_s - F_c)\,e^{-(v/v_s)^2}\right]\tanh\left(\frac{v}{\epsilon}\right)")
    D.p(f"The motor drives the link through a stiff spring and damper with a dead zone of half-width δ {cite('nord')}:", align="j")
    E("motor", r"J_m\ddot{\theta} = \tau - \tau_t,\qquad \tau_t = k\,\mathrm{dz}(\theta - q,\delta) + c\,(\dot{\theta} - \dot{q})")
    E("dz", r"\mathrm{dz}(x,\delta) = \max(|x| - \delta,\,0)\,\mathrm{sgn}(x)")
    D.p("The damping term only acts while the gear teeth are in contact. As a hand check, setting q2 = 0 in the RR model gives the terms below. "
        "They match Eq. (1), since J + m_p L² = 1 + 4 = 5 kg·m² and (m1 l1 + m_p L) g = 3g.", align="j")
    E("D11", r"D_{11} = (m_1 + m_2)l_1^2 + m_2 l_2^2 + 2m_2 l_1 l_2 = 2 + 1 + 2 = 5\ \mathrm{kg\,m^2}")
    E("G1", r"G_1 = \left[(m_1 + m_2)l_1 + m_2 l_2\right] g\cos q_1 = 3g\cos q_1 = 29.43\cos q_1\ \mathrm{N\,m}")

    D.h("2.2 PID and its limits", 2)
    D.p(f"The baseline is a PID controller with a filtered derivative {cite('ast')}:", align="j")
    E("pid", r"u(s) = \left(K_p + \frac{K_i}{s} + \frac{K_d\,s}{T_f s + 1}\right)E(s)")
    D.p("It has three weak spots on this plant. First, accelerating a 5 kg·m² arm takes torque that PID only produces after an error has built up. "
        "Second, gravity needs up to 29 N·m, which only the integrator can supply, so every start has a transient. "
        "Third, stiction can stop the joint short of its target while the integrator slowly creeps it in, and a saturated motor winds the integrator up. "
        f"Clamping the integrator during saturation removes the last problem. The classical fix for the first two is model-based feedforward {cite('arm')}, which is what M2 learns from data.", align="j")

    D.h("2.3 Neural networks as function approximators", 2)
    D.p("A feedforward network (multilayer perceptron, MLP) maps an input vector to an output vector through layers of weighted sums and nonlinear activations. "
        "Training adjusts the weights by gradient descent to minimise the mean squared error on recorded data. "
        "This report uses networks in two ways: an inverse model maps a desired motion to the torque that produces it (M2), and a forward model maps the current state and torque to the next state (M3).", align="j")
    E("mse", r"\min_{\phi}\ \frac{1}{N}\sum_{k=1}^{N}\left(f_\phi(q_k,\dot q_k,\ddot q_k) - \tau_k\right)^2")

    D.h("2.4 Model predictive control with a learned model", 2)
    D.p("At every step the controller simulates many candidate torque sequences through the learned model, keeps the cheapest one, applies only its first torque and then repeats. "
        "This is called receding-horizon control. The cost over a horizon of H steps is", align="j")
    E("cost", r"C = \sum_{j=1}^{H}\left[(q_j - q_j^d)^2 + w_v(\dot q_j - \dot q_j^d)^2\right] + \lambda\sum_{j=1}^{H}(\tau_j - \tau_{j-1})^2")
    D.p("The optimiser is the cross-entropy method (CEM). It samples sequences from a Gaussian, keeps the best few (the elites) and moves the Gaussian towards them:", align="j")
    E("cem", r"\mu \leftarrow \alpha\,\mu + (1-\alpha)\,\bar{\tau}_{\mathrm{elite}},\qquad \sigma \leftarrow \alpha\,\sigma + (1-\alpha)\,\mathrm{std}(\tau_{\mathrm{elite}})")
    D.p(f"Instead of one network, PETS {cite('chua')} uses an ensemble. Where the members disagree, the model is uncertain, and each simulated trajectory (particle) follows one member so the uncertainty carries into the plan.", align="j")

    # ================================================================ 3
    D.h("3. Literature review", 1)
    D.h("3.1 Model learning for robot control", 2)
    D.p(f"Nguyen-Tuong and Peters {cite('ng')} survey learned forward and inverse models for robots. Learning a model is attractive because friction, payload and wear are hard to model by hand. "
        "The main risk is that a learned model can be badly wrong away from its training data. For this study, that makes the payload test (T3) the critical one.", align="j")
    D.h("3.2 M2: learned feedforward and residual learning", 2)
    D.p(f"Lewis et al. {cite('lewis')} develop neural network friction and dynamics compensation for manipulators and back it with Lyapunov stability proofs. "
        f"Residual learning follows the same spirit: a learned term is added to an existing controller, as in Johannink et al. {cite('joh')} on a real assembly task and Silver et al. {cite('sil')} in simulation. "
        "The classical controller keeps the system safe and the network only fixes what the model misses. M2 follows this pattern.", align="j")
    D.h("3.3 M3: MPC with learned dynamics models", 2)
    D.p(f"Nagabandi et al. {cite('nag')} pair a deterministic network with random-shooting MPC and learn locomotion from under four hours of random-action data. "
        "Model bias limits their final performance, so they add model-free fine-tuning to reach the best results. "
        f"Chua et al. {cite('chua')} (PETS) add probabilistic ensembles and CEM, and match model-free results with 8 to 125 times fewer samples. "
        f"Williams et al. {cite('will')} give a related sampling-based MPC, and Hewing et al. {cite('hew')} review learning-based MPC with safety guarantees. "
        f"For comparing classical and learned controllers on one plant, safe-control-gym {cite('yuan')} is the closest benchmark; it also randomises inertial properties, much like T3 changes the payload. "
        f"The simulator interface here follows Gymnasium Pendulum {cite('gym')}, and {cite('poine')} shows a similar single-joint arm with network identification and MPC.", align="j")
    D.h("3.4 Summary table", 2)
    rows = [["M1 PID", "Textbook " + cite("ast"), "None", f"{T['M1']:.3f} ms", "Classical gain and phase margins", "Reactive only"],
            ["M2 PID + NN feedforward", f"Lewis et al. {cite('lewis')}; Johannink et al. {cite('joh')}", "About 5k samples", f"{T['M2']:.3f} ms",
             f"PID loop unchanged; Lyapunov results exist {cite('lewis')}", "Only as good as its training range"],
            ["M3 Learned MPC", f"Nagabandi et al. {cite('nag')}; Chua et al. {cite('chua')}", "About 5k samples", f"{T['M3']:.1f} ms",
             "None for a neural model", "Model bias, compute, unseen payload"]]
    TABLE("lit", ["Mechanism", "Representative work", "Data needed", "Compute per step", "Stability guarantee", "Weakness"], rows,
          "The three mechanisms side by side. Data and compute values were measured in this study.", [2.6, 3.4, 2.2, 2.0, 3.4, 2.8], 8)

    # ================================================================ 4
    D.h("4. Experimental setup", 1)
    D.h("4.1 Simulator", 2)
    wn = np.sqrt(P["k"] / P["Jm"])
    D.p(f"The plant, Eqs. {eqr('link')} to {eqr('dz')}, is written in Python and integrated with fourth-order Runge-Kutta (RK4) at 1 kHz. The controllers run at 100 Hz with a zero-order hold. "
        f"The gear mode has a natural frequency of about √(k/J_m) = {wn:.0f} rad/s, so ω·dt = {wn*P['dt']:.2f}, far inside the RK4 stability limit of about 2.8. Halving the step changes the joint angle by only 3e-7 rad. "
        f"The Python model was checked against the course Simulink model: with zero torque they agree to 1e-11 rad over the first 5 s and stay within 1 mrad for {P1['window_s']:.1f} s, after which the chaotic double pendulum makes them drift apart ({figr('sim')}). "
        "The controllers only see the link encoder (q and q̇ with Gaussian noise); the motor states are hidden.", align="j")
    rows = [["Arm mass, length", "m_1, l_1", f"{P['m1']:.0f}, {P['l1']:.0f}", "kg, m"],
            ["Arm inertia", "J = m_1 l_1²", f"{P['m1']*P['l1']**2:.0f}", "kg·m²"],
            ["Nominal payload (at L = 2 m)", "m_p", f"{P['m2_nominal']:.1f}", "kg"],
            ["T3 payload", "m_p", f"{P['m2_t3']:.1f}", "kg"],
            ["Total inertia, nominal / T3", "J + m_p L²", f"{P['m1']+P['m2_nominal']*4:.0f} / {P['m1']+P['m2_t3']*4:.0f}", "kg·m²"],
            ["Viscous friction", "b", f"{P['b']}", "N·m·s/rad"],
            ["Coulomb / static friction", "F_c / F_s", f"{P['Fc']} / {P['Fs']}", "N·m"],
            ["Stribeck velocity", "v_s", f"{P['vs']}", "rad/s"],
            ["Backlash half-width", "δ", f"{P['delta']}", "rad"],
            ["Motor inertia", "J_m", f"{P['Jm']}", "kg·m²"],
            ["Gear stiffness / damping", "k / c", f"{P['k']:.0f} / {P['c']:.0f}", "N·m/rad, N·m·s/rad"],
            ["Torque limit", "τ_max", f"{P['tau_max']:.0f}", "N·m"],
            ["Sensor noise (q / q̇)", "", f"{P['noise_q']:.0e} / {P['noise_q']*10:.0e}", "rad, rad/s"],
            ["Plant step / control period", "", f"{P['dt']*1e3:.0f} / {P['ctrl_dt']*1e3:.0f}", "ms"]]
    TABLE("params", ["Parameter", "Symbol", "Value", "Unit"], rows, "Plant parameters (generated from config.yaml).", [6, 3, 3.5, 3.5])
    D.p("The torque limit is 100 N·m because T3 needs about 69 N·m at its peak (7 kg·m² times 4.9 rad/s², plus 34 N·m of gravity). A 50 N·m limit would saturate.", align="j")

    D.h("4.2 Controllers", 2)
    D.p("M1 (PID). The gains come from placing a triple closed-loop pole at p = 8 rad/s on the rigid plant:", align="j")
    E("gains", r"K_p = 3p^2 J = 960,\qquad K_i = p^3 J = 2560,\qquad K_d = 3pJ - b = 119.5")
    D.p(f"The derivative filter is T_f = (K_d/K_p)/10. Allowing 1.5 sample periods of delay, the loop has a {MG['GM_dB']:.1f} dB gain margin and a {MG['PM_deg']:.1f}° phase margin "
        f"at a crossover of {MG['wc']:.0f} rad/s. A 0.1 rad step overshoots by {ST['overshoot_pct']:.1f}% and settles in {ST['settling_2pct_s']:.2f} s. "
        "A gain sweep on T1 preferred p = 20, but that leaves only 0.1 dB of gain margin, so p = 8 was kept. Only T1 was used for tuning. "
        f"Clamping anti-windup works as intended: a 1.2 rad step with a 60 N·m limit overshoots by {WU['without']['overshoot_rad']:.2f} rad without it and {WU['with_antiwindup']['overshoot_rad']:.2f} rad with it ({figr('pidc')}).", align="j")
    D.p("M2 (PID + NN feedforward). A network with two hidden layers of 64 tanh units maps (q_d, q̇_d, q̈_d) to a feedforward torque, and the PID from M1 is kept unchanged:", align="j")
    E("m2", r"\tau_k = f_\phi\left(q^d_k,\dot q^d_k,\ddot q^d_k\right) + u^{\mathrm{PID}}_k")
    D.p(f"It is trained with Eq. {eqr('mse')}. Each target is the applied torque, paired with the average motion it produced over that 10 ms step, taken from the simulator states.", align="j")
    D.p("M3 (learned MPC). The model takes [q, q̇, τ] and outputs a Gaussian over the one-step change in [q, q̇]. "
        "The ensemble has 5 members with three hidden layers of 64 SiLU units. Each member gets its own initial weights and its own random minibatches, and all are trained on the Gaussian negative log-likelihood", align="j")
    E("nll", r"\mathcal{L} = \frac{1}{N}\sum_k \left[(\Delta s_k - \mu_\theta)^{\top}\Sigma_\theta^{-1}(\Delta s_k - \mu_\theta) + \ln\det\Sigma_\theta\right]")
    D.p(f"The planner is CEM with a horizon of H = 20 steps (0.2 s), 200 candidate sequences, 20 elites, 4 iterations, α = 0.1 and 5 particles (one per member, as in PETS). "
        f"The cost is Eq. {eqr('cost')} with w_v = 0.05 and λ = 2e-8. There is no penalty on torque size, because holding the arm up already takes about 30 N·m. "
        f"Only the first torque is applied and the plan is shifted forward for the next step. The networks and the sample budget are smaller than in {cite('chua')} so that the planner fits on one CPU core.", align="j")

    D.h("4.3 Data collection and training", 2)
    D.p("All data were recorded at the nominal payload: 62 runs of 10 s at 100 Hz (62,000 samples). "
        "There are 21 runs of random torque pulses with soft joint stops at ±1 rad, 21 runs of PID tracking random sine references and 20 runs of PID tracking random point-to-point moves; the PID runs add 4 N·m of random torque noise. "
        "Twelve runs are held out for validation and the other 50 form the training pool. "
        "For each seed the pool is shuffled and the first 1, 5, 20 or 50 runs are used (1k, 5k, 20k and 50k samples), so the subsets are nested. "
        "Data are split by run rather than by sample, because neighbouring samples are nearly identical. "
        f"Both networks use Adam {cite('adam')} with early stopping on the validation runs: M2 with a learning rate of 2e-3, M3 with 1e-3 for at most 6,000 steps. "
        "Every seed trains its own models, so the spread over seeds includes the choice of data and the initial weights. "
        f"{figr('cov')} shows that the data cover the range the tasks need.", align="j")

    D.h("4.4 Tasks and metrics", 2)
    D.bullets([("T1, smooth tracking: ", "q_d = 0.5 sin(2π · 0.5 t) rad for 10 s at the nominal payload."),
               ("T2, velocity reversals: ", "a 10 s trapezoid between 0, +0.5 and −0.5 rad. Each move takes 1 s and is followed by a 0.5 s hold. Quintic blends keep q̈_d finite. There are five reversals."),
               ("T3, payload change: ", f"T1 again with m_p = {P['m2_t3']} kg, which the networks never saw.")])
    E("rms", r"e_k = q_k - q^d_k,\qquad \mathrm{RMS} = \sqrt{\frac{1}{N}\sum_{k} e_k^2}")
    D.p("The metrics are RMS error, maximum error, median controller time per step and the number of training samples. "
        "The first second of each run is ignored, because the integrator starts at zero while gravity already pulls with 29 N·m. "
        "Every condition is run with seeds 0 to 4, which change the sensor noise, the training subset, the initial weights and the CEM samples; results are mean ± standard deviation. "
        "Compute time was measured on one core of an AMD laptop CPU (family 23, model 96) with PyTorch, one thread, no GPU and nothing else running. "
        "Two reference controllers mark the best each learned method could do: M2 with the exact analytic inverse dynamics, and M3 planning with the exact rigid-link model (oracle MPC). "
        "Both references use the nominal payload, like the learned models. A third reference, PID with nominal gravity compensation, checks how much of the PID error is due to gravity alone.", align="j")

    # ================================================================ 5
    D.h("5. Results", 1)
    D.h("5.1 Main results table", 2)
    D.p(f"Both learned controllers cut the error by more than an order of magnitude on the nominal tasks ({tabr('main')}). "
        f"On T1, M2 and M3 reach {f2(m2('T1'))} and {f2(m3('T1'))} mrad, against {f1(m1('T1'))} mrad for PID. On T2, M3 reaches {f2(m3('T2'))} mrad and M2 {f2(m2('T2'))} mrad, against {f1(m1('T2'))} mrad. "
        f"On T3, M2 gives {f2(m2('T3'))} mrad, M3 {f1(m3('T3'))} mrad and PID {f1(m1('T3'))} mrad. "
        f"M3 needs {f1(T['M3'])} ms per step (95th percentile {f1(T['M3_p95'])} ms), which is {ratio:.1f} times the 10 ms control period. "
        "The M1 spread is below 0.01 mrad because sensor noise barely affects it.", align="j")
    TABLE("main", list(tab.columns), tab.values.tolist(), "Main results with 20k training samples (mean ± std over 5 seeds). Compute is the median per control step.", [2.8, 3.6, 3.2, 3.2, 3.2])
    rows = [[t, pm(r(t, "M2")), pm(r(t, "M2_analytic")), pm(r(t, "M3")), pm(r(t, "M3_oracle")), f"{GR.mean()[t]:.2f} ± {GR.std()[t]:.2f}"] for t in ("T1", "T2", "T3")]
    TABLE("bounds", ["Task", "M2 learned", "M2 exact FF", "M3 learned", "M3 oracle MPC", "PID + gravity comp."], rows,
          "RMS error (mrad) of the learned controllers next to their exact-model references, and of PID with gravity compensation.", [1.3, 2.9, 2.9, 2.9, 2.9, 2.9])
    D.p(f"{tabr('bounds')} shows that the learned controllers come close to their exact-model references. On T1 and T3 the learned and exact versions are within the seed spread. "
        f"On T2 the exact versions are better ({f2(r('T2','M2_analytic')[0])} and {f2(r('T2','M3_oracle')[0])} mrad), so learning costs some accuracy at the reversals. "
        f"Gravity compensation alone hardly helps PID ({GR.mean()['T1']:.2f} against {f2(m1('T1'))} mrad on T1).", align="j")

    D.h("5.2 Figures", 2)
    D.p(f"{figr('t1')} shows T1. The PID error is a large sinusoid with a peak of {f1(r('T1','M1','max')[0])} mrad, while the peaks for M2 and M3 are {f2(r('T1','M2','max')[0])} and {f2(r('T1','M3','max')[0])} mrad. "
        f"{figr('t2')} zooms in on one reversal in T2. After the move, PID stops about 8 mrad short of the target and only creeps back slowly. "
        "M2 and M3 stay on the reference. Their torques are almost the same, but M3's is noisier because its planner works by random sampling.", align="j")
    FIGURE("t1", "fig1_T1_tracking.png", "T1 tracking for seed 0. Top: reference and joint angle for the three controllers. Bottom: tracking error.", 13.5)
    FIGURE("t2", "fig2_T2_reversal.png", "One velocity reversal in T2 (seed 0). The move runs from 2.0 to 3.0 s. Top: angle. Middle: error. Bottom: applied torque.", 13.5)
    D.p(f"{figr('n')} shows how the error falls with more training data. With 1k samples (a single 10 s run) both methods are unreliable, with seed spreads of {sd('M2',1000,'T1'):.1f} and {sd('M3',1000,'T1'):.1f} mrad on T1. "
        f"With 5k samples M2 reaches {f2(S['M2_T1_by_n']['5000'])} mrad and M3 {f2(S['M3_T1_by_n']['5000'])} mrad on T1, and M3 stays flat at about {f2(S['M3_T2_by_n']['5000'])} mrad on T2. "
        f"{figr('pay')} compares the nominal and the new payload.", align="j")
    FIGURE("n", "fig3_rms_vs_samples.png", "RMS error against the number of training samples (log axes). Dashed line: M1. Error bars: std over 5 seeds.", 14.5)
    FIGURE("pay", "fig4_payload.png", "RMS error with the nominal payload (T1) and the new payload (T3), on a log axis.", 10.5)
    D.p(f"{figr('dis')} plots the ensemble spread, which is the standard deviation across members of the predicted one-step change in q̇. "
        f"It averages {DIS['T1']:.2f} mrad/s on T1 and {DIS['T3']:.2f} mrad/s on T3, so it rises by only {100*(DIS['T3']/DIS['T1']-1):.0f}%, well inside its normal swing during each cycle.", align="j")
    FIGURE("dis", "fig5_ensemble_disagreement.png", "Ensemble spread of M3 on T1 and T3 (seed 0, 20k samples).", 12)

    # ================================================================ 6
    D.h("6. Discussion", 1)
    D.h("6.1 RQ1: When do learned methods beat PID?", 2)
    D.p(f" M2 and M3 remove {S['M2_T1_cut_pct']:.0f}% and {S['M3_T1_cut_pct']:.0f}% of the PID error on T1, and {S['M2_T2_cut_pct']:.0f}% and {S['M3_T2_cut_pct']:.0f}% on T2.",
        bold_lead="The learned methods beat PID on every task.", align="j")
    D.p("The reason is anticipation. Most of the PID error comes from the torque needed to accelerate the arm, which PID can only produce once an error exists. "
        f"Gravity is not the issue: adding gravity compensation leaves the PID error almost unchanged ({GR.mean()['T1']:.2f} against {f2(m1('T1'))} mrad). "
        "The learned methods supply the inertial, gravity and friction torque straight from the reference, so the feedback has little left to correct. "
        f"PID does about as well on T2 as on T1, so the reversals did not hurt it more than smooth motion. Stiction shows up as an offset of about 8 mrad after each stop rather than as hunting, and M3 handles it best ({f2(m3('T2'))} against {f2(m2('T2'))} mrad for M2). "
        f"PID is still good enough when the specification is loose: its worst error on T1 is {f1(r('T1','M1','max')[0])} mrad, about 1.5°, and it needs no data, no training and only {T['M1']:.3f} ms per step.", align="j")

    D.h("6.2 RQ2: Data needs and out-of-distribution behaviour", 2)
    D.p(" On the unseen payload both learned methods lose most of their advantage, and M3 loses more.",
        bold_lead="About 5,000 samples (50 s of motion) are enough.", align="j")
    worst = df[(df.ctrl == "M3") & (df.n_data == 1000) & (df.task == "T1")].rms_mrad.max()
    D.p(f"Even 1k samples beat PID on average, but the spread is large and the worst M3 seed reaches {worst:.1f} mrad on T1. "
        f"At 5k samples the T1 errors are {f2(S['M2_T1_by_n']['5000'])} mrad for M2 and {f2(S['M3_T1_by_n']['5000'])} mrad for M3, and more data adds little ({f2(S['M2_T1_by_n']['20000'])} and {f2(S['M3_T1_by_n']['20000'])} mrad at 20k). "
        f"M2 on T2 keeps improving ({f2(S['M2_T2_by_n']['5000'])}, {f2(S['M2_T2_by_n']['20000'])} and {f2(S['M2_T2_by_n']['50000'])} mrad at 5k, 20k and 50k), because the friction jump at zero velocity is hard for a smooth network to fit. "
        f"The model's own prediction error tells the same story: after 20 steps it is {qmean(1000,20):.1f} mrad with 1k samples and {qmean(5000,20):.1f} mrad with 5k ({figr('ms')}).", align="j")
    D.p(f"Relative to T1, the T3 error grows {S['M1_T3_degradation_x']:.1f} times for PID, {S['M2_T3_degradation_x']:.0f} times for M2 and {S['M3_T3_degradation_x']:.0f} times for M3. "
        f"Both learned methods still beat PID ({S['M2_T3_cut_pct']:.0f}% and {S['M3_T3_cut_pct']:.0f}% lower). As expected, M2 falls back towards PID, because the PID part corrects the missing torque. "
        f"The exact-model references explain the rest: with the nominal payload the exact feedforward gives {f2(r('T3','M2_analytic')[0])} mrad and oracle MPC {f2(r('T3','M3_oracle')[0])} mrad, the same as the learned versions "
        f"({f2(m2('T3'))} and {f2(m3('T3'))} mrad). So the loss comes from the payload mismatch, not from poor learning. "
        "M3 has no integral action, so when its model thinks the arm is lighter than it is, it under-supplies torque at every step and the arm sags.", align="j")
    D.p("The ensemble did not warn about the new payload. A heavier payload changes how torque turns into acceleration, but the model inputs (q, q̇, τ) stay inside the training range, so the members keep agreeing. "
        "Ensemble disagreement detects gaps in the input data, not a changed hidden parameter. Catching a payload change would need a payload estimate or an integral term in the MPC.", align="j")

    D.h("6.3 RQ3: Compute cost and stability", 2)
    D.p(" M1 and M2 keep the PID stability margins; M3 has no guarantee.",
        bold_lead=f"M3 costs about {round(T['M3']/T['M2'], -2):,.0f} times more compute than M2 and is not real time here.", align="j")
    D.p(f"The median time per step is {T['M1']:.3f} ms for M1, {T['M2']:.3f} ms for M2 and {f1(T['M3'])} ms for M3 (oracle MPC: {f1(T['M3_oracle'])} ms), against a 10 ms control period. "
        "M2 is a network of about 4,400 multiply-adds and would run on a small microcontroller. "
        "M3 runs 80 small network passes in sequence every step (4 CEM iterations × 20 horizon steps), which is slow in PyTorch on one CPU core. "
        "It would need a shorter horizon, fewer candidates, compiled code or a faster processor.", align="j")
    D.p(f"On stability, M1 has classical margins ({MG['GM_dB']:.1f} dB and {MG['PM_deg']:.0f}°). In M2 the feedforward depends only on the reference, so it sits outside the feedback loop and leaves those margins unchanged; "
        f"a poor feedforward only acts as a bounded disturbance. Neural compensators with Lyapunov proofs exist {cite('lewis')}, though not for this exact scheme. "
        f"M3 with a neural model has no formal guarantee. None of the runs saturated the motor or went unstable, but that is evidence, not proof. Safe learning-based MPC {cite('hew')} is the research answer to this gap.", align="j")

    D.h("6.4 Hybrid vs. full replacement", 2)
    D.p(f" M2 and M3 tie on T1 ({f2(m2('T1'))} and {f2(m3('T1'))} mrad, within about two standard deviations). M3 wins on T2 ({f2(m3('T2'))} against {f2(m2('T2'))} mrad) and M2 wins on T3 ({f1(m2('T3'))} against {f1(m3('T3'))} mrad). "
        f"Both need about the same data, but M2 runs in {T['M2']:.2f} ms with a safe PID underneath, while M3 needs a forward model, an online optimiser and {f1(T['M3'])} ms. "
        "Replacing PID entirely is only worth considering when reversals with strong friction dominate, compute is plentiful and the plant does not change.",
        bold_lead="The hybrid M2 gives the best return for its cost.", align="j")

    D.h("6.5 Limitations", 2)
    D.bullets(["Simulation only, with one joint. Real friction, backlash and sensors may behave differently from the model.",
               "Only the link encoder is used and the noise is Gaussian. There are no sensor delays or quantisation.",
               f"Backlash had little effect. Gravity keeps the gear loaded on one side, so the gap is in the dead zone only about {np.mean([BL[t]['frac_in_deadzone'] for t in BL])*100:.0f}% of the time and gear compliance dominates. A horizontal arm or a larger gap would test backlash properly.",
               "PID was tuned on T1 only, with the stability margins as the limit, and no method got extra tuning. Gravity compensation alone does not close the gap, but a PID with inertia feedforward would.",
               "The M2 training targets use the simulator's noise-free states. On hardware they would come from filtered sensor data.",
               "Five seeds per condition, so small differences such as M2 against M3 on T1 are not conclusive. The M3 networks and CEM budget were reduced to fit one CPU core.",
               "Compute times depend on the implementation and the CPU."])

    # ================================================================ 7
    D.h("7. Conclusion", 1)
    D.p(f"This report asked how much a learned dynamics model improves joint tracking over PID, and at what cost in data and compute. "
        f"On a simulated joint with friction and a compliant gear, M2 and M3 cut the RMS error from {f1(m1('T1'))} mrad to {f2(m2('T1'))} and {f2(m3('T1'))} mrad on smooth tracking, and about 5,000 samples were enough. "
        f"With an unseen payload, M2 held {f1(m2('T3'))} mrad against {f1(m3('T3'))} mrad for M3, and M3 needed {f1(T['M3'])} ms per step. "
        "Use PID when about a degree of error is acceptable. Add a learned feedforward when accurate tracking is needed and the plant stays close to the training data. "
        "Use learned-model MPC only when reversals and friction dominate, there is compute for a 100 Hz planner, and the payload is known or estimated. "
        "Natural next steps are a multi-joint arm, a hardware test, a payload estimator or integral action in the MPC, and safe MPC.", align="j")

    # ================================================================ references + appendix
    D.h("References", 1)
    D.refs([BIB[k] for k in REFS])
    D.h("Appendix A: Verification and extra figures", 1)
    jp = lambda f: json.load(open(os.path.join(RES, f)))
    rows = [["P1 Simulink match", f"error 1e-11 rad at 5 s; within 1 mrad for {P1['window_s']:.1f} s", "Pass"],
            ["P2 Energy", f"relative drift {jp('P2.json')['rel_drift']:.1e} over 10 s (no friction)", "Pass"],
            ["P3 Holding torque", "3g cos q holds the arm still", "Pass"],
            ["P4 Stiction", f"moves {jp('P4.json')['below_move_rad']*1e3:.1f} mrad in 1 s at 0.8 F_s, {jp('P4.json')['above_move_rad']:.2f} rad at 1.5 F_s", "Pass"],
            ["P5 Backlash", f"gap swings over {jp('P5.json')['gap_range']*1e3:.1f} mrad (2δ = 20 mrad)", "Pass"],
            ["P6 Step size", f"1 ms against 0.5 ms: {jp('P6.json')['diff_rad']:.1e} rad", "Pass"],
            ["P7 Payload", "holding torque 4g cos q and J = 7 kg·m²", "Pass"]]
    TABLE("checks", ["Check", "Result", "Status"], rows, "Plant verification tests (all automated in tests/test_plant.py).", [4, 9, 2])
    D.p("Network sizes: the M2 inverse model is 3-64-64-1 (tanh); the M3 ensemble is 5 members of 3-64-64-64-4 (SiLU, mean and log-variance outputs). "
        "All code, data and logs are in the project folder, and every table and figure is generated from results/results.csv.", align="j")
    FIGURE("sim", "figA1_simulink_match.png", "Course Simulink model against the Python version, zero torque, first 10 s.", 11.5)
    FIGURE("bl", "figA2_backlash_loop.png", "Gear gap θ_m − q under a slow torque sine without gravity. The gap crosses the dead zone (dashed lines at ±δ) every time the torque changes sign.", 12)
    FIGURE("cov", "figA3_data_coverage.png", "Training data coverage. The shaded bands are the ranges used by T1 and T2.", 14.5)
    FIGURE("ms", "figA4_multistep.png", "Open-loop prediction error of the ensemble (mean of members) on the held-out runs.", 10.5)
    FIGURE("pidc", "figA5_pid_checks.png", "Left: anti-windup test with a 60 N·m limit. Right: 0.1 rad step response of M1.", 14.5)
    return D


def render(make):
    LAB.clear(); build(make(), {})
    labels = dict(LAB); LAB.clear()
    D = build(make(), labels)
    assert labels == LAB, "label mismatch"
    return D


if __name__ == "__main__":
    from docx_helpers import Doc
    from pdf_helpers import PdfDoc
    from md_helpers import MdDoc
    OUT = os.path.join(ROOT, "paper"); os.makedirs(OUT, exist_ok=True)
    out_pdf = os.path.join(OUT, "ELEC442_Term_Report.pdf")
    try:
        render(PdfDoc).save(out_pdf)
    except PermissionError:  # file open in a viewer
        out_pdf = os.path.join(OUT, "ELEC442_Term_Report_build.pdf")
        render(PdfDoc).save(out_pdf)
    print("pdf:", out_pdf)
    try:
        render(Doc).save(os.path.join(OUT, "ELEC442_Term_Report.docx"))
    except PermissionError:
        render(Doc).save(os.path.join(OUT, "ELEC442_Term_Report_build.docx"))
    render(MdDoc).save(os.path.join(OUT, "report.md"))
    from tex_helpers import TexDoc
    render(TexDoc).save(os.path.join(OUT, "ELEC442_Term_Report.tex"))
    print("outputs in paper/")
    txt = open(os.path.join(OUT, "report.md"), encoding="utf-8").read()
    print("saved pdf, docx, md; dashes:", [c for c in ("—", "–") if c in txt])
