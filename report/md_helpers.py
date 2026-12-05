"""Markdown renderer with the same interface as docx_helpers.Doc."""
import os


class MdDoc:
    def __init__(self, fig_rel="../figures"):
        self.lines = []; self.eq_n = self.fig_n = self.tab_n = 0; self.fig_rel = fig_rel

    def title(self, text, sub):
        self.lines += [f"# {text}", "", f"*{sub}*", ""]

    def h(self, text, level=1):
        self.lines += [("## " if level == 1 else "### ") + text, ""]

    def p(self, text, bold_lead=None, italic=False, align=None):
        t = f"*{text}*" if italic else text
        self.lines += [(f"**{bold_lead.strip()}** " if bold_lead else "") + t, ""]

    def bullets(self, items):
        for it in items:
            self.lines.append(f"- **{it[0].strip()}** {it[1]}" if isinstance(it, tuple) else f"- {it}")
        self.lines.append("")

    def eq(self, tex, number=True):
        self.eq_n += 1
        self.lines += [f"$$ {tex} \\qquad ({self.eq_n}) $$", ""]
        return self.eq_n

    def table(self, header, rows, caption, widths=None, font=9):
        self.tab_n += 1
        self.lines += [f"**Table {self.tab_n}.** {caption}", "", "| " + " | ".join(map(str, header)) + " |",
                       "|" + "---|" * len(header)]
        self.lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]
        self.lines.append("")
        return self.tab_n

    def fig(self, path, caption, width_cm=14):
        self.fig_n += 1
        self.lines += [f"![Figure {self.fig_n}]({self.fig_rel}/{os.path.basename(path)})", "",
                       f"**Figure {self.fig_n}.** {caption}", ""]
        return self.fig_n

    def refs(self, lines):
        self.lines += [f"[{i+1}] {l}  " for i, l in enumerate(lines)] + [""]

    def save(self, path):
        open(path, "w", encoding="utf-8").write("\n".join(self.lines))
