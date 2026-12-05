"""Phase 10 checks. Writes CHECKS.md."""
import os, sys, re, json, zipfile, pickle
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from docx import Document
RES = os.path.join(ROOT, "results")
out = []
ok = lambda c: "PASS" if c else "FAIL"
df = pd.read_csv(os.path.join(RES, "results.csv"))

# 1 recompute RMS from raw logs
for ctrl, task, n in (("M2", "T1", 20000), ("M1", "T2", 0), ("M3", "T3", 20000)):
    L = np.load(os.path.join(RES, "logs", f"{ctrl}_{task}.npz"))
    m = L["t"] >= 1.0
    rms = np.sqrt(np.mean((L["q"][m] - L["r"][m]) ** 2)) * 1e3
    row = df[(df.ctrl == ctrl) & (df.task == task) & (df.seed == 0) & (df.n_data == n)].rms_mrad.iloc[0]
    out.append(f"- RMS recomputed from raw log {ctrl} {task} seed 0: {rms:.4f} vs results.csv {row:.4f}: {ok(abs(rms-row)<1e-6)}")

# 2 numbers in abstract/conclusion appear in tables
PAPER = os.path.join(ROOT, "paper")
doc = Document(os.path.join(PAPER, "ELEC442_Term_Report.docx"))
paras = [p.text for p in doc.paragraphs]
def section(start, end):
    i = paras.index(start); j = paras.index(end, i + 1) if end else len(paras)
    return " ".join(paras[i + 1:j])
abstract = section("Abstract", "1. Introduction")
concl = section("7. Conclusion", "References")
tab = pd.read_csv(os.path.join(RES, "table_main.csv"))
vals = []
for c in tab.columns[2:]:
    for v in tab[c]:
        vals += [float(x) for x in re.findall(r"\d+\.?\d*", str(v).replace(",", ""))]
S = json.load(open(os.path.join(RES, "summary.json")))
T = json.load(open(os.path.join(RES, "timing.json")))
vals += [T["M1"], T["M2"], T["M3"], S["M2_T1_by_n"]["5000"], 5000]
bad = []
for name, txt in (("Abstract", abstract), ("Conclusion", concl)):
    txt = re.sub(r"(\d),(\d{3})", r"", txt)
    for m_ in re.finditer(r"(?<![\w.])\d+\.\d+|(?<![\w.])\d+(?![\w.])", txt):
        x = m_.group(0); v = float(x); d = len(x.split(".")[1]) if "." in x else 0
        tol = 0.5 * 10 ** (-d) + 1e-9
        if x in ("2", "5", "100", "10", "1") and "." not in x:
            continue  # small counts and units in prose
        if not any(abs(v - w) <= tol for w in vals) and not (v == 5 and "k" in txt):
            bad.append((name, x))
out.append(f"- Abstract and Conclusion numbers found in Table 5.1 or timing: {ok(not bad)} {bad if bad else ''}")

# 3 parameter table matches config
import yaml
cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))["plant"]
pt = [t for t in doc.tables if t.rows[0].cells[0].text == "Parameter"][0]
txt = " ".join(c.text for r in pt.rows for c in r.cells)
need = [str(cfg["b"]), str(cfg["Fc"]), str(cfg["Fs"]), str(cfg["vs"]), str(cfg["delta"]), str(cfg["Jm"]), f"{cfg['k']:.0f}", f"{cfg['tau_max']:.0f}", str(cfg["m2_t3"])]
out.append(f"- Parameter table contains config values: {ok(all(n in txt for n in need))}")

# 4 holding torques
out.append(f"- Holding torques 29.43 and 39.24 N m below tau_max {cfg['tau_max']:.0f}: {ok(39.24 < cfg['tau_max'])}")

# 5 dashes anywhere in the docx xml
z = zipfile.ZipFile(os.path.join(PAPER, "ELEC442_Term_Report.docx")).read("word/document.xml").decode("utf8")
out.append(f"- No em or en dashes in document.xml: {ok(chr(0x2014) not in z and chr(0x2013) not in z)}")

# 6 structure
heads = [p.text for p in doc.paragraphs if p.style.name.startswith("Heading")]
need_h = ["Abstract", "1. Introduction", "2. Background", "2.1 Plant model", "2.2 PID and its limits", "2.3 Neural networks as function approximators",
          "2.4 Model predictive control with a learned model", "3. Literature review", "3.1 Model learning for robot control",
          "3.2 M2: learned feedforward and residual learning", "3.3 M3: MPC with learned dynamics models", "3.4 Summary table", "4. Experimental setup",
          "4.1 Simulator", "4.2 Controllers", "4.3 Data collection and training", "4.4 Tasks and metrics", "5. Results", "5.1 Main results table", "5.2 Figures",
          "6. Discussion", "6.1 RQ1: When do learned methods beat PID?", "6.2 RQ2: Data needs and out-of-distribution behaviour", "6.3 RQ3: Compute cost and stability",
          "6.4 Hybrid vs. full replacement", "6.5 Limitations", "7. Conclusion", "References"]
out.append(f"- All skeleton headings present: {ok(all(h in heads for h in need_h))} {[h for h in need_h if h not in heads]}")
n_eq = z.count("<m:oMath>") + z.count("<m:oMath ")
n_img = len(doc.inline_shapes)
out.append(f"- Equations (OMML) {n_eq}, figures {n_img}, tables {len(doc.tables)}: {ok(n_eq >= 14 and n_img == 10 and len(doc.tables) == 5)}")
rq_ok = []
for hname in ("6.1 RQ1: When do learned methods beat PID?", "6.2 RQ2: Data needs and out-of-distribution behaviour", "6.3 RQ3: Compute cost and stability"):
    i = paras.index(hname); nxt = doc.paragraphs[i + 1]
    rq_ok.append(bool(nxt.runs) and bool(nxt.runs[0].bold))
out.append(f"- Each RQ opens with a bold one-sentence answer: {ok(all(rq_ok))}")
import pymupdf
pdf = pymupdf.open(os.path.join(PAPER, "ELEC442_Term_Report.pdf"))
ptxt = "".join(pg.get_text() for pg in pdf)
out.append(f"- PDF built: {len(pdf)} pages, no em or en dashes in PDF text: {ok(chr(0x2014) not in ptxt and chr(0x2013) not in ptxt)}")
md = open(os.path.join(PAPER, "report.md"), encoding="utf-8").read()
out.append(f"- report.md has equations, tables and figures ({md.count('$$')//2} eq, {md.count('**Table ')} tables, {md.count('![Figure')} figures), no dashes: {ok(md.count('$$')//2 == 14 and chr(0x2014) not in md and chr(0x2013) not in md)}")

# 7 spot reproducibility: rerun a few jobs from saved models
from experiments.run_all import eval_job
for job in (("M1", "T1", 2, 0), ("M2", "T2", 1, 20000), ("M3", "T1", 2, 20000)):
    r = eval_job(job)
    ref = df[(df.ctrl == job[0]) & (df.task == job[1]) & (df.seed == job[2]) & (df.n_data == job[3])].rms_mrad.iloc[0]
    out.append(f"- Rerun {job}: {r['rms_mrad']:.4f} vs stored {ref:.4f}: {ok(abs(r['rms_mrad']-ref) < 1e-6)}")

# 8 retrain one model and compare
import torch
from models.inverse import load_split, InverseModel
from models.ensemble import train_ensemble, multistep_error
d, tr, va = load_split(os.path.join(ROOT, "data", "dataset.npz"), 5000, 0)
inv = InverseModel().fit(d, tr, va, seed=0)
ens = train_ensemble(d, tr, va, seed=0)
ms = multistep_error(ens, d, va)
q = json.load(open(os.path.join(RES, "models", "q_5000_0.json")))
out.append(f"- Retrained models n=5000 seed 0: inverse val RMS {inv.val_rms:.4f} vs {q['inv_val_rms_Nm']:.4f}; ensemble 20 step q error {ms[20][0]:.4f} vs {q['multistep_q_mrad']['20']:.4f}: "
           f"{ok(abs(inv.val_rms-q['inv_val_rms_Nm'])<1e-3 and abs(ms[20][0]-q['multistep_q_mrad']['20'])<1e-3)}")
open(os.path.join(ROOT, "docs", "CHECKS.md"), "w", encoding="utf-8").write("# Final checks\n\n" + "\n".join(out) + "\n")
print("\n".join(out))
