"""PDF renderer (reportlab) with the same interface as docx_helpers.Doc."""
import os, re, io, tempfile
from xml.sax.saxutils import escape
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether, CondPageBreak)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping

FD = r"C:\Windows\Fonts"
for name, f in (("TNR", "times.ttf"), ("TNR-B", "timesbd.ttf"), ("TNR-I", "timesi.ttf"), ("TNR-BI", "timesbi.ttf")):
    pdfmetrics.registerFont(TTFont(name, os.path.join(FD, f)))
addMapping("TNR", 0, 0, "TNR"); addMapping("TNR", 1, 0, "TNR-B"); addMapping("TNR", 0, 1, "TNR-I"); addMapping("TNR", 1, 1, "TNR-BI")

matplotlib.rcParams["mathtext.fontset"] = "stix"
SUB = re.compile(r"(?<![A-Za-z0-9])([A-Za-zτθσμαδω])_(\{[^}]+\}|[A-Za-z0-9]+)")


DOT = re.compile("([qθ])([̇̈])(?:_([A-Za-z0-9]+))?")
_INL = {}
_TMP = tempfile.mkdtemp()
MARK = "⁣"  # invisible separator used as a placeholder fence


def _inline(tex, size):
    """Render a small math token to PNG; return an <img> tag aligned on the text baseline."""
    key = (tex, size)
    if key not in _INL:
        from matplotlib.mathtext import MathTextParser
        from matplotlib.font_manager import FontProperties
        prop = FontProperties(size=size)
        w, h, d, *_ = MathTextParser("path").parse(tex, dpi=72, prop=prop)
        path = os.path.join(_TMP, f"inl{len(_INL)}.png")
        fig = plt.figure(figsize=(w / 72, h / 72), dpi=600)
        fig.text(0, d / h, tex, fontsize=size, va="baseline")
        fig.savefig(path, dpi=600, transparent=True); plt.close(fig)
        _INL[key] = f'<img src="{path}" width="{w:.2f}" height="{h:.2f}" valign="{-d:.2f}"/>'
    return _INL[key]


def markup(text, size=10.5):
    """Escape for reportlab, render q-dot tokens as inline math, and turn X_y into subscripts."""
    toks = []

    def keep(m):
        base = "\\theta" if m.group(1) == "θ" else m.group(1)
        acc = "\\dot" if m.group(2) == "̇" else "\\ddot"
        tex = "$" + acc + "{" + base + "}" + ("_{" + m.group(3) + "}" if m.group(3) else "") + "$"
        toks.append(_inline(tex, size))
        return MARK + str(len(toks) - 1) + MARK

    t = DOT.sub(keep, text)
    t = escape(t)
    t = SUB.sub(lambda m: f"{m.group(1)}<sub>{m.group(2).strip('{}')}</sub>", t)
    return re.sub(MARK + "(\\d+)" + MARK, lambda m: toks[int(m.group(1))], t)


BODY = ParagraphStyle("body", fontName="TNR", fontSize=10.5, leading=14.2, alignment=TA_JUSTIFY, spaceAfter=6)
H1 = ParagraphStyle("h1", fontName="TNR-B", fontSize=13, leading=16, spaceBefore=12, spaceAfter=6, keepWithNext=True)
H2 = ParagraphStyle("h2", fontName="TNR-B", fontSize=11, leading=14, spaceBefore=8, spaceAfter=4, keepWithNext=True)
CAP = ParagraphStyle("cap", fontName="TNR", fontSize=9, leading=11.5, alignment=TA_CENTER, spaceBefore=3, spaceAfter=10)
TCAP = ParagraphStyle("tcap", parent=CAP, spaceBefore=6, spaceAfter=4, keepWithNext=True)
CELL = ParagraphStyle("cell", fontName="TNR", fontSize=8.6, leading=10.5, alignment=TA_LEFT)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="TNR-B")
REF = ParagraphStyle("ref", fontName="TNR", fontSize=9.4, leading=12, leftIndent=18, firstLineIndent=-18, spaceAfter=3)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=16, bulletIndent=4, spaceAfter=3)
TITLE = ParagraphStyle("title", fontName="TNR-B", fontSize=17, leading=21, alignment=TA_CENTER, spaceAfter=8)
SUBT = ParagraphStyle("subt", fontName="TNR", fontSize=11, leading=15, alignment=TA_CENTER, spaceAfter=2)
FW = A4[0] - 5.0 * cm  # frame width


class PdfDoc:
    def __init__(self):
        self.story = []
        self.eq_n = self.fig_n = self.tab_n = 0
        self.tmp = tempfile.mkdtemp()
        self.short_title = ""

    def title(self, text, sub):
        self.short_title = "ELEC 442 Term Report"
        s = self.story
        s.append(Spacer(1, 0.6 * cm))
        s.append(Paragraph("ELEC 442 · Term Report", SUBT))
        s.append(Spacer(1, 0.3 * cm))
        s.append(Paragraph(escape(text), TITLE))
        for line in sub.split(" · ")[1:]:
            s.append(Paragraph(escape(line), SUBT))
        s.append(Spacer(1, 0.4 * cm))
        t = Table([[""]], colWidths=[FW], rowHeights=[2])
        t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black)]))
        s.append(t)

    def h(self, text, level=1):
        self.story.append(Paragraph(escape(text), H1 if level == 1 else H2))

    def p(self, text, bold_lead=None, italic=False, align=None):
        m = markup(text)
        if italic: m = f"<i>{m}</i>"
        if bold_lead: m = f"<b>{markup(bold_lead)}</b>{m}"
        self.story.append(Paragraph(m, BODY))

    def bullets(self, items):
        for it in items:
            m = f"<b>{markup(it[0])}</b>{markup(it[1])}" if isinstance(it, tuple) else markup(it)
            self.story.append(Paragraph(m, BUL, bulletText="•"))
        self.story.append(Spacer(1, 3))

    def eq(self, tex, number=True):
        self.eq_n += 1
        path = os.path.join(self.tmp, f"eq{self.eq_n}.png")
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, f"${tex}$", fontsize=13)
        fig.savefig(path, dpi=400, bbox_inches="tight", pad_inches=0.02, transparent=True)
        plt.close(fig)
        w, h = PILImage.open(path).size
        wpt, hpt = w / 400 * 72, h / 400 * 72
        if wpt > 0.82 * FW:  # keep long equations inside the column
            sc = 0.82 * FW / wpt; wpt *= sc; hpt *= sc
        img = Image(path, width=wpt, height=hpt)
        t = Table([["", img, Paragraph(f"({self.eq_n})", ParagraphStyle("n", parent=BODY, alignment=2, spaceAfter=0))]],
                  colWidths=[0.08 * FW, 0.84 * FW, 0.08 * FW])
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (1, 0), (1, 0), "CENTER"),
                               ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        self.story.append(t)
        return self.eq_n

    def table(self, header, rows, caption, widths=None, font=9):
        self.tab_n += 1
        cap = Paragraph(f"<b>Table {self.tab_n}.</b> {markup(caption)}", TCAP)
        data = [[Paragraph(markup(str(h), 8.6), CELLB) for h in header]] + [[Paragraph(markup(str(v), 8.6), CELL) for v in r] for r in rows]
        if widths:
            tot = sum(widths); cw = [w / tot * FW for w in widths]
        else:
            cw = [FW / len(header)] * len(header)
        t = Table(data, colWidths=cw, repeatRows=1)
        t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black),
                               ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
                               ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f0f0f0")),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
        block = [cap, t, Spacer(1, 8)]
        if self.story and isinstance(self.story[-1], Paragraph) and self.story[-1].style.name in ("h1", "h2"):
            block.insert(0, self.story.pop())  # keep a heading on the same page as its table
        need = sum(f.wrap(FW, 1e6)[1] for f in block) + 30
        self.story.append(CondPageBreak(need))
        self.story.extend(block)
        return self.tab_n

    def fig(self, path, caption, width_cm=14):
        self.fig_n += 1
        w, h = PILImage.open(path).size
        wpt = min(width_cm * cm * 0.95, FW); hpt = wpt * h / w
        cap = Paragraph(f"<b>Figure {self.fig_n}.</b> {markup(caption)}", CAP)
        self.story.append(KeepTogether([Spacer(1, 4), Image(path, width=wpt, height=hpt), cap]))
        return self.fig_n

    def refs(self, lines):
        for i, l in enumerate(lines):
            self.story.append(Paragraph(f"[{i+1}] {escape(l)}", REF))

    def _page(self, c, d):
        c.saveState()
        c.setFont("TNR", 9)
        c.drawCentredString(A4[0] / 2, 1.3 * cm, str(d.page))
        if d.page > 1:
            c.drawString(2.5 * cm, A4[1] - 1.5 * cm, "ELEC 442 Term Report")
            c.drawRightString(A4[0] - 2.5 * cm, A4[1] - 1.5 * cm, "Learned Dynamics Models vs. PID")
            c.setLineWidth(0.4); c.line(2.5 * cm, A4[1] - 1.65 * cm, A4[0] - 2.5 * cm, A4[1] - 1.65 * cm)
        c.restoreState()

    def save(self, path):
        doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=2.5 * cm, rightMargin=2.5 * cm, topMargin=2.3 * cm, bottomMargin=2.2 * cm,
                                title="Learned Dynamics Models vs. PID", author="Krish")
        doc.build(self.story, onFirstPage=self._page, onLaterPages=self._page)
