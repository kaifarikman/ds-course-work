"""Assemble delivery/report.pdf from delivery/report/*.md.

Numbers come from results/ through fill_tokens(); the table of contents gets page numbers in a second
pass, read from the first PDF. Requires pandoc and LibreOffice (soffice).
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from report_tokens import fill_tokens  # noqa: E402

SRC = ROOT / "delivery/report"
OUT = ROOT / "delivery"
BREAK = '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```\n'


def toc_block(entries):
    rows = []
    for level, title, page in entries:
        indent = 0 if level == 1 else 400
        title = title.replace("&", "&amp;").replace("<", "&lt;")
        rows.append(f'<w:p><w:pPr><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="9355"/></w:tabs>'
                    f'<w:spacing w:line="360" w:lineRule="auto"/><w:ind w:left="{indent}" w:firstLine="0"/></w:pPr>'
                    f'<w:r><w:t xml:space="preserve">{title}</w:t></w:r><w:r><w:tab/><w:t>{page}</w:t></w:r></w:p>')
    return "```{=openxml}\n" + "\n".join(rows) + "\n```\n"


def headings(text):
    out = []
    for m in re.finditer(r"^(#{1,2}) (.+)$", text, re.M):
        title = m.group(2).strip()
        if title in ("РЕФЕРАТ", "СОДЕРЖАНИЕ"):
            continue
        out.append((len(m.group(1)), title))
    return out


def widen_tables(text):
    """Pipe-table column widths follow the dash counts of the separator line: make them follow content."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if re.fullmatch(r"\|(\s*:?-+:?\s*\|)+", line.strip()) and i > 0 and lines[i - 1].startswith("|"):
            j = i + 1
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            rows = [lines[i - 1]] + lines[i + 1:j]
            cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
            seps = [c.strip() for c in line.strip().strip("|").split("|")]
            width = [max(len(r[k]) if k < len(r) else 0 for r in cells) for k in range(len(seps))]
            width = [min(max(w, 6), 60) for w in width]
            lines[i] = "|" + "|".join((":" if s.startswith(":") else "") + "-" * w + (":" if s.endswith(":") else "")
                                      for s, w in zip(seps, width)) + "|"
    return "\n".join(lines)


def polish(path):
    """Tables: 10 pt, column widths by content. Code blocks: left aligned, no first-line indent."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Mm, Pt, Twips
    doc = Document(path)
    for section in doc.sections:  # A4, as GOST 7.32 requires
        section.page_width, section.page_height = Mm(210), Mm(297)
    total = 9355  # text width in twips: A4 minus 30 mm and 15 mm margins
    for t in doc.tables:
        rows = [[c.text for c in r.cells] for r in t.rows]
        n = len(rows[0])
        longest = [max(max((len(w) for w in r[i].split()), default=1) for r in rows) for i in range(n)]
        typical = [sum(len(r[i]) for r in rows) / len(rows) for i in range(n)]
        floor = [min(l, 28) * 105 + 220 for l in longest]  # longest word must fit in 10 pt
        want = [max(fl, min(ty, 60) * 95 + 220) for fl, ty in zip(floor, typical)]
        if sum(want) > total:
            spare, extra = max(total - sum(floor), 0), [w - fl for w, fl in zip(want, floor)]
            scale = min(1.0, total / sum(floor))
            want = [fl * scale + spare * e / (sum(extra) or 1) for fl, e in zip(floor, extra)]
        t.autofit = False
        grid = t._tbl.tblGrid.findall(qn("w:gridCol"))
        for i, g in enumerate(grid[:n]):
            g.set(qn("w:w"), str(int(want[i])))
        for r in t.rows:
            for i, c in enumerate(r.cells):
                c.width = Twips(int(want[i]))
                for par in c.paragraphs:
                    par.paragraph_format.first_line_indent = Pt(0)
                    par.paragraph_format.line_spacing = 1.0
                    for run in par.runs:
                        run.font.size = Pt(10)
    for par in doc.paragraphs:
        if par.style.name == "Source Code":
            par.alignment = WD_ALIGN_PARAGRAPH.LEFT
            par.paragraph_format.first_line_indent = Pt(0)
            par.paragraph_format.line_spacing = 1.0
            for run in par.runs:
                run.font.size = Pt(9)
    doc.save(path)


def build(text, name):
    text = widen_tables(text)
    # report.md is the source of the current LaTeX report. Feed this edition to pandoc on stdin.
    docx = OUT / f"{name}.docx"
    subprocess.run(["pandoc", "-o", str(docx), "--reference-doc", str(OUT / "reference.docx"),
                    "--resource-path", str(SRC), "-f", "markdown+pipe_tables+raw_attribute+implicit_figures"],
                   input=text, text=True, check=True)
    polish(docx)
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(OUT), str(docx)],
                   check=True, capture_output=True)
    return docx, OUT / f"{name}.pdf"


def pages_of(pdf, entries, start_page):
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout).group(1))
    texts = [subprocess.run(["pdftotext", "-f", str(p), "-l", str(p), "-layout", str(pdf), "-"],
                            capture_output=True, text=True).stdout for p in range(1, n + 1)]
    # drop table-of-contents lines (dot leaders) so a heading is found in the body, not in the contents
    texts = ["\n".join(l for l in t.splitlines() if "....." not in l) for t in texts]
    norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()
    found, page = [], start_page
    for level, title, _ in entries:
        key = norm(title)[:40]
        for p in range(page, n + 1):
            if key in norm(texts[p - 1]):
                page = p
                break
        found.append((level, title, page))
    return found, n


def main(draft=False):
    parts = sorted(SRC.glob("[0-9][0-9]-*.md"))
    body = "\n\n".join(p.read_text(encoding="utf-8") for p in parts)
    tokens = fill_tokens(draft)
    entries = [(lvl, t, "…") for lvl, t in headings(body)]
    figures = len(re.findall(r"!\[Рисунок", body))
    sources = len(re.findall(r"^\d+\. ", body.split("# СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ")[-1], re.M))
    pages = "XX"
    for _ in range(2):
        text = body.replace("{{TOC}}", toc_block(entries))
        numbers = tokens["_N"]
        values = {k: v for k, v in tokens.items() if k != "_N" and isinstance(v, str)}
        for _ in range(2):  # generated blocks may contain tokens themselves
            for k, v in values.items():
                text = text.replace("{{" + k + "}}", v)
        text = re.sub(r"\{\{N:([\w.]+)\}\}", lambda m: numbers[m.group(1)] if m.group(1) in numbers or not draft
                      else m.group(0), text)
        text = text.replace("p = < 0,001", "p < 0,001").replace("(p = < ", "(p < ").replace(" и < 0,001)", " и p < 0,001)")
        tables = len(re.findall(r"^Таблица \d+", text, re.M))
        text = text.replace("{{FIGURES}}", str(figures)).replace("{{TABLES}}", str(tables))
        text = text.replace("{{SOURCES}}", str(sources)).replace("{{PAGES}}", pages)
        left = re.findall(r"\{\{[A-Z_]+\}\}", text)
        if left and not draft:
            raise ValueError(f"unfilled tokens: {sorted(set(left))}")
        text = re.sub(r"^# ", BREAK + "# ", text, flags=re.M)
        title = (SRC / "title.md").read_text(encoding="utf-8")
        docx, pdf = build(title + "\n" + text, "report")
        toc_page = 3
        entries, n = pages_of(pdf, entries, toc_page + 1)
        pages = str(n)
    print(pdf, n, "pages")


if __name__ == "__main__":
    main(draft="--draft" in sys.argv)
