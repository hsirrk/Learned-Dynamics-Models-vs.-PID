"""LaTeX renderer with the same interface as docx_helpers.Doc.
The .tex reads its figures from ../figures (see graphicspath). For Overleaf, upload the .tex and the figures/ folder."""
import os, re

FENCE = "\x01"
GREEK = {"τ": r"\tau", "θ": r"\theta", "δ": r"\delta", "ω": r"\omega", "α": r"\alpha", "π": r"\pi",
         "σ": r"\sigma", "μ": r"\mu", "ε": r"\varepsilon", "φ": r"\phi", "λ": r"\lambda", "Δ": r"\Delta"}
MSYM = {"±": r"\pm", "·": r"\cdot", "×": r"\times", "−": "-", "∞": r"\infty", "°": r"^{\circ}",
        "²": "^{2}", "³": "^{3}", "≈": r"\approx", "≤": r"\leq", "≥": r"\geq"}
TSYM = {"Å": r"\AA{}", "å": r"\aa{}", "ä": r"\"a", "ö": r"\"o", "ü": r"\"u", "é": r"\'e", "è": r"\`e",
        "“": "``", "”": "''", "’": "'", "‘": "`", "…": r"\ldots{}", " ": "~"}
SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "$": r"\$", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
SUB = re.compile(r"(?<![A-Za-z0-9])([A-Za-zτθσμαδωλ])_(\{[^}]+\}|[A-Za-z0-9]+)")
DOT = re.compile("([qθ])([̇̈])(?:_([A-Za-z0-9]+))?")


def _math_inner(s):
    s = SUB.sub(lambda m: m.group(1) + "_{" + m.group(2).strip("{}") + "}", s)
    for k, v in {**GREEK, **MSYM}.items():
        s = s.replace(k, v + (" " if v[-1].isalpha() else ""))
    return s


def tex(text):
    """Plain text with light math -> LaTeX. Output is pure ASCII."""
    keep = []

    def hold(s):
        keep.append(s)
        return FENCE + str(len(keep) - 1) + FENCE

    t = re.sub(r"https?://\S+", lambda m: hold(r"\url{" + m.group(0) + "}"), text)
    t = re.sub(r'"([^"]*)"', lambda m: "``" + m.group(1) + "''", t)
    t = re.sub(r"√\(([^)]*)\)", lambda m: hold(r"\(\sqrt{" + _math_inner(m.group(1)) + r"}\)"), t)

    def dot(m):
        base = r"\theta" if m.group(1) == "θ" else m.group(1)
        acc = r"\dot" if m.group(2) == "̇" else r"\ddot"
        return hold(r"\(" + acc + "{" + base + "}" + ("_{" + m.group(3) + "}" if m.group(3) else "") + r"\)")
    t = DOT.sub(dot, t)
    t = SUB.sub(lambda m: hold(r"\(" + _math_inner(m.group(0)) + r"\)"), t)
    for k, v in {**GREEK, **MSYM}.items():
        if k == "−":
            t = t.replace(k, hold(r"\(-\)"))
        else:
            t = t.replace(k, hold(r"\(" + v + r"\)"))
    # escape LaTeX specials (``/'' quotes are plain characters and stay as they are)
    t = "".join(SPECIAL.get(c, c) for c in t)
    for k, v in TSYM.items():
        t = t.replace(k, v)
    t = re.sub(FENCE + r"(\d+)" + FENCE, lambda m: keep[int(m.group(1))], t)
    t = t.replace(r"\)\(", "")  # merge touching inline math
    bad = sorted({c for c in t if ord(c) > 127})
    assert not bad, f"non-ASCII left in LaTeX output: {bad} in {text[:60]}"
    return t


PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb}
\usepackage{newtxtext,newtxmath}
\usepackage[margin=2.5cm,headheight=14pt]{geometry}
\usepackage{graphicx}
\usepackage{booktabs,array,tabularx}
\usepackage[font=small,labelfont=bf,skip=4pt]{caption}
\usepackage{fancyhdr}
\usepackage{url}
\usepackage[hidelinks]{hyperref}

\renewcommand{\figurename}{Figure}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\pagestyle{fancy}
\fancyhf{}
\lhead{\small ELEC 442 Term Report}
\rhead{\small Learned Dynamics Models vs.\ PID}
\cfoot{\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\graphicspath{{../figures/}{figures/}}
"""


class TexDoc:
    def __init__(self):
        self.body = []; self.eq_n = self.fig_n = self.tab_n = 0
        self.in_abstract = False; self.figs = []; self.title_block = ""

    def title(self, text, sub):
        parts = sub.split(" · ")
        self.title_block = (r"\title{\vspace{-1.2cm}{\normalsize ELEC 442 \textperiodcentered{} Term Report}\\[8pt]" "\n"
                            r"\textbf{" + tex(text) + "}}\n"
                            r"\author{" + tex(parts[1] if len(parts) > 1 else "") + "}\n"
                            r"\date{" + tex(parts[2] if len(parts) > 2 else "") + "}\n")

    def h(self, text, level=1):
        if text == "Abstract":
            self.in_abstract = True; return
        if text == "References":
            return  # thebibliography prints its own heading
        m = re.match(r"Appendix\s+[A-Z]:\s*(.*)", text)
        if m:
            self.body += ["", r"\appendix", r"\section{" + tex(m.group(1)) + "}"]; return
        m = re.match(r"^\d+(?:\.\d+)?\.?\s+(.*)", text)
        name = m.group(1) if m else text
        self.body += ["", (r"\section{" if level == 1 else r"\subsection{") + tex(name) + "}"]

    def p(self, text, bold_lead=None, italic=False, align=None):
        s = tex(text.strip())
        if italic: s = r"\textit{" + s + "}"
        if bold_lead: s = r"\textbf{" + tex(bold_lead.strip()) + "} " + s
        if self.in_abstract:
            self.body += [r"\begin{abstract}", s, r"\end{abstract}"]; self.in_abstract = False
        else:
            self.body += ["", s]

    def bullets(self, items):
        self.body += ["", r"\begin{itemize}\setlength{\itemsep}{1pt}"]
        for it in items:
            self.body.append(r"  \item " + (r"\textbf{" + tex(it[0].strip()) + "} " + tex(it[1]) if isinstance(it, tuple) else tex(it)))
        self.body.append(r"\end{itemize}")

    def eq(self, texsrc, number=True):
        self.eq_n += 1
        self.body += [r"\begin{equation}", "  " + texsrc, r"\end{equation}"]
        return self.eq_n

    def table(self, header, rows, caption, widths=None, font=9):
        self.tab_n += 1
        n = len(header); widths = widths or [1] * n; tot = sum(widths)
        cols = "".join(r"L{\dimexpr " + f"{w / tot:.3f}" + r"\linewidth-2\tabcolsep\relax}" for w in widths)
        lines = [r"\begin{table}[htbp]", r"\centering", r"\caption{" + tex(caption) + "}", r"\small",
                 r"\begin{tabular}{" + cols + "}", r"\toprule",
                 " & ".join(r"\textbf{" + tex(str(h)) + "}" for h in header) + r" \\", r"\midrule"]
        lines += [" & ".join(tex(str(v)) for v in r) + r" \\" for r in rows]
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        self.body += [""] + lines
        return self.tab_n

    def fig(self, path, caption, width_cm=14):
        self.fig_n += 1
        name = os.path.basename(path); self.figs.append(path)
        w = min(width_cm / 16.0, 1.0)
        self.body += ["", r"\begin{figure}[htbp]", r"\centering",
                      r"\includegraphics[width=" + f"{w:.2f}" + r"\linewidth]{" + name + "}",
                      r"\caption{" + tex(caption) + "}", r"\end{figure}"]
        return self.fig_n

    def refs(self, lines):
        self.body += ["", r"\begin{thebibliography}{99}", r"\small"]
        self.body += [r"\bibitem{r" + str(i + 1) + "} " + tex(l) for i, l in enumerate(lines)]
        self.body.append(r"\end{thebibliography}")

    def save(self, path):
        doc = PREAMBLE + "\n" + self.title_block + "\n\\begin{document}\n\\maketitle\n\\thispagestyle{fancy}\n" + \
            "\n".join(self.body) + "\n\n\\end{document}\n"
        open(path, "w", encoding="ascii", newline="\n").write(doc)
