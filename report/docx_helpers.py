import copy, re
from docx import Document
from docx.shared import Pt, Cm, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import parse_xml
from lxml import etree
import latex2mathml.converter

SUB = re.compile(r"(?<![A-Za-z0-9])([A-Za-zτθσμαδω])_(\{[^}]+\}|[A-Za-z0-9]+)")


def add_runs(para, text, bold=False, italic=False):
    """Add text, turning X_y into X with subscript y."""
    pos = 0
    for m in SUB.finditer(text):
        r = para.add_run(text[pos:m.start()] + m.group(1)); r.bold = bold; r.italic = italic
        r = para.add_run(m.group(2).strip("{}")); r.font.subscript = True; r.bold = bold; r.italic = italic
        pos = m.end()
    r = para.add_run(text[pos:]); r.bold = bold; r.italic = italic


XSL = r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL"
try:
    _xslt = etree.XSLT(etree.parse(XSL))
except Exception:
    _xslt = None
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def latex_to_omml(tex):
    mml = latex2mathml.converter.convert(tex)
    if _xslt is None:
        return None
    root = etree.fromstring(mml.encode())
    out = _xslt(root).getroot()
    return out


class Doc:
    def __init__(self):
        self.d = Document()
        st = self.d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(11)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        for s in self.d.sections:
            s.left_margin = s.right_margin = Cm(2.2); s.top_margin = s.bottom_margin = Cm(2.2)
        for name, sz in (("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 11)):
            h = self.d.styles[name]; h.font.name = "Times New Roman"; h.font.size = Pt(sz); h.font.bold = True
            h.font.color.rgb = None
            h.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        self.eq_n = 0; self.fig_n = 0; self.tab_n = 0

    def title(self, text, sub):
        p = self.d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text); r.bold = True; r.font.size = Pt(17)
        p = self.d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run(sub).italic = True

    def h(self, text, level=1):
        return self.d.add_heading(text, level)

    def p(self, text, bold_lead=None, italic=False, align=None):
        para = self.d.add_paragraph()
        para.paragraph_format.space_after = Pt(6)
        if bold_lead:
            add_runs(para, bold_lead, bold=True)
        add_runs(para, text, italic=italic)
        if align == "j": para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        return para

    def bullets(self, items):
        for it in items:
            para = self.d.add_paragraph(style="List Bullet")
            para.paragraph_format.space_after = Pt(2)
            if isinstance(it, tuple):
                add_runs(para, it[0], bold=True); add_runs(para, it[1])
            else:
                add_runs(para, it)

    def eq(self, tex, number=True):
        self.eq_n += 1
        para = self.d.add_paragraph()
        pf = para.paragraph_format; pf.space_before = Pt(4); pf.space_after = Pt(6)
        pf.tab_stops.add_tab_stop(Cm(8.3), WD_TAB_ALIGNMENT.CENTER)
        pf.tab_stops.add_tab_stop(Cm(16.6), WD_TAB_ALIGNMENT.RIGHT)
        para.add_run("\t")
        om = latex_to_omml(tex)
        if om is not None:
            para._p.append(om)
        else:
            r = para.add_run(tex); r.font.name = "Cambria Math"
        if number:
            para.add_run(f"\t({self.eq_n})")
        return self.eq_n

    def table(self, header, rows, caption, widths=None, font=9):
        self.tab_n += 1
        cp = self.d.add_paragraph(); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cp.add_run(f"Table {self.tab_n}. "); r.bold = True; cp.add_run(caption)
        cp.paragraph_format.keep_with_next = True
        t = self.d.add_table(rows=1, cols=len(header)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, h in enumerate(header):
            c = t.rows[0].cells[i]; c.text = ""; run = c.paragraphs[0].add_run(str(h)); run.bold = True; run.font.size = Pt(font)
        for row in rows:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""; run = cells[i].paragraphs[0].add_run(str(v)); run.font.size = Pt(font)
        if widths:
            for row in t.rows:
                for i, w in enumerate(widths):
                    row.cells[i].width = Cm(w)
        self.d.add_paragraph().paragraph_format.space_after = Pt(2)
        return self.tab_n

    def fig(self, path, caption, width_cm=14):
        self.fig_n += 1
        para = self.d.add_paragraph(); para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.add_run().add_picture(path, width=Cm(width_cm))
        para.paragraph_format.keep_with_next = True
        cp = self.d.add_paragraph(); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cp.add_run(f"Figure {self.fig_n}. "); r.bold = True; add_runs(cp, caption)
        return self.fig_n

    def refs(self, lines):
        for i, l in enumerate(lines):
            para = self.d.add_paragraph(f"[{i+1}] {l}")
            para.paragraph_format.space_after = Pt(2)
            para.paragraph_format.left_indent = Cm(0.7); para.paragraph_format.first_line_indent = Cm(-0.7)

    def save(self, path):
        self.d.save(path)
