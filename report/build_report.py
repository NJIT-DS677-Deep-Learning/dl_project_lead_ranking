"""Build report/report.pdf from report/sections/A.md ... E.md with headless Chrome.

    py -3.12 report/build_report.py            (from the repository root)

Only the standard library is needed, plus Chrome. If `pymupdf` is installed, pages get numbers and
each section a PDF bookmark. The Markdown converter below covers what our sections use: headings,
paragraphs, nested bullet and numbered lists, pipe tables, block quotes, images, bold, italic, inline
code and links. Each section's "References" block is moved to one list at the end.
"""
from __future__ import annotations

import html
import re
import subprocess
from pathlib import Path

REPORT = Path(__file__).resolve().parent
SECTIONS = [REPORT / "sections" / f"{s}.md" for s in "ABCDE"]
BUILT = REPORT / "_report.html"
PDF = REPORT / "report.pdf"
CHROMES = [Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
           Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")]

TITLE = "Ranking quote leads with little labelled data: TabPFN vs. XGBoost"
BYLINE = ("Irteza Alif and Nikunj Nileshkumar Kantaria · DS 677 Deep Learning, course project "
          "(Industry Application) · New Jersey Institute of Technology · December 13, 2026")
# Canvas: the first page must link the repository and the video presentation.
REPO_URL = "https://github.com/NJIT-DS677-Deep-Learning/dl_project_lead_ranking"
VIDEO_URL = "https://drive.google.com/file/d/1GEQSBN-fVj0ubHej6OqC_RUcyRAGLhvE/view"

LIST_ITEM = re.compile(r"^( *)([-*]|\d+\.) +(.*)$")
HEADING = re.compile(r"^(#{1,6}) +(.*)$")
IMAGE = re.compile(r"^!\[(.*?)\]\((.*?)\)\s*$")
TABLE_RULE = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


# ---------- inline ----------

def inline(text: str) -> str:
    codes: list[str] = []

    def keep_code(m: re.Match) -> str:
        codes.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00{len(codes) - 1}\x00"

    text = re.sub(r"`([^`]+)`", keep_code, text)
    text = html.escape(text, quote=False)
    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r'<a href="\2">\1</a>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", text)
    return re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], text)


# ---------- blocks ----------

def indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def dedent(lines: list[str], n: int) -> list[str]:
    return [ln[n:] if ln[:n].strip() == "" else ln.lstrip(" ") for ln in lines]


class Doc:
    def __init__(self, base: Path):
        self.base = base
        self.figures = 0

    def blocks(self, lines: list[str]) -> str:
        out, i = [], 0
        while i < len(lines):
            line = lines[i]
            if not line.strip():
                i += 1
                continue
            if m := HEADING.match(line):
                level = len(m.group(1))
                out.append(f"<h{level}>{inline(m.group(2))}</h{level}>")
                i += 1
            elif line.lstrip().startswith(">"):
                j = i
                while j < len(lines) and lines[j].lstrip().startswith(">"):
                    j += 1
                inner = [re.sub(r"^\s*> ?", "", ln) for ln in lines[i:j]]
                out.append(f"<blockquote>{self.blocks(inner)}</blockquote>")
                i = j
            elif line.lstrip().startswith("|") and i + 1 < len(lines) and TABLE_RULE.match(lines[i + 1].strip()):
                j = i + 2
                while j < len(lines) and lines[j].lstrip().startswith("|"):
                    j += 1
                out.append(self.table(lines[i], lines[i + 1], lines[i + 2:j]))
                i = j
            elif m := IMAGE.match(line.strip()):
                out.append(self.figure(m.group(1), m.group(2)))
                i += 1
            elif LIST_ITEM.match(line):
                i = self.list(lines, i, out)
            else:
                j = i
                while j < len(lines) and lines[j].strip() and not (
                        HEADING.match(lines[j]) or LIST_ITEM.match(lines[j]) or lines[j].lstrip().startswith(("|", ">"))):
                    j += 1
                out.append(f"<p>{inline(' '.join(ln.strip() for ln in lines[i:j]))}</p>")
                i = j
        return "\n".join(out)

    def list(self, lines: list[str], i: int, out: list[str]) -> int:
        first = LIST_ITEM.match(lines[i])
        base = len(first.group(1))
        ordered = first.group(2)[0].isdigit()
        items = []
        while i < len(lines):
            m = LIST_ITEM.match(lines[i])
            if not m or len(m.group(1)) != base or m.group(2)[0].isdigit() != ordered:
                break
            content_col = len(m.group(1)) + len(m.group(2)) + 1
            body = [m.group(3)]
            j = i + 1
            while j < len(lines):
                ln = lines[j]
                if not ln.strip():
                    nxt = next((k for k in range(j, len(lines)) if lines[k].strip()), None)
                    if nxt is None or indent_of(lines[nxt]) < content_col:
                        break
                    body.append("")
                elif indent_of(ln) >= content_col or (indent_of(ln) > base and not LIST_ITEM.match(ln)):
                    body.append(ln)
                else:
                    break
                j += 1
            inner = [body[0]] + dedent(body[1:], content_col)
            rendered = self.blocks(inner)
            if rendered.count("<p>") == 1 and rendered.startswith("<p>"):
                rendered = rendered[3:].replace("</p>", "", 1)  # tight item: no paragraph margin
            items.append(f"<li>{rendered}</li>")
            i = j
            while i < len(lines) and not lines[i].strip():
                nxt = LIST_ITEM.match(lines[i + 1]) if i + 1 < len(lines) else None
                if nxt and len(nxt.group(1)) == base:
                    i += 1
                else:
                    break
        tag = "ol" if ordered else "ul"
        out.append(f"<{tag}>{''.join(items)}</{tag}>")
        return i

    def table(self, head: str, rule: str, body: list[str]) -> str:
        def cells(row: str) -> list[str]:
            return [c.strip() for c in row.strip().strip("|").split("|")]

        right = [c.endswith(":") for c in cells(rule)]
        th = "".join(f'<th{" class=num" if right[k] else ""}>{inline(c)}</th>' for k, c in enumerate(cells(head)))
        rows = "".join(
            "<tr>" + "".join(f'<td{" class=num" if k < len(right) and right[k] else ""}>{inline(c)}</td>'
                             for k, c in enumerate(cells(r))) + "</tr>"
            for r in body)
        return f"<table><thead><tr>{th}</tr></thead><tbody>{rows}</tbody></table>"

    def figure(self, alt: str, src: str) -> str:
        self.figures += 1
        path = (self.base / src).resolve()
        return (f'<figure><img src="{path.as_uri()}" alt="{html.escape(alt)}">'
                f"<figcaption><b>Figure {self.figures}.</b> {inline(alt)}.</figcaption></figure>")


def split_references(text: str) -> tuple[str, list[str]]:
    """Remove a '### References' block; return the text and its bullet lines."""
    m = re.search(r"^#{2,3} References\s*\n(.*?)(?=^#{1,3} |\Z)", text, flags=re.M | re.S)
    if not m:
        return text, []
    refs = [ln for ln in m.group(1).splitlines() if ln.strip()]
    return text[:m.start()] + text[m.end():], refs


CSS = """
@page { size: Letter; margin: 0.6in 0.7in 0.65in 0.7in; }
html { font-family: Cambria, Georgia, "Times New Roman", serif; font-size: 10pt; line-height: 1.32; color: #111; }
body { margin: 0; }
h1 { font-size: 15pt; margin: 0 0 2pt; line-height: 1.2; }
.byline { font-size: 9.3pt; color: #333; margin-bottom: 3pt; }
.links { font-size: 9.3pt; color: #333; margin-bottom: 8pt; padding-bottom: 5pt; border-bottom: 0.6pt solid #888; }
h2 { font-size: 12.5pt; margin: 14pt 0 4pt; break-after: avoid; border-bottom: 0.4pt solid #bbb; padding-bottom: 2pt; }
h3 { font-size: 10.6pt; margin: 9pt 0 3pt; break-after: avoid; }
p { margin: 0 0 5pt; text-align: justify; hyphens: auto; }
ul, ol { margin: 0 0 5pt; padding-left: 15pt; }
li { margin-bottom: 2pt; text-align: justify; }
li > ul, li > ol { margin-top: 2pt; margin-bottom: 2pt; }
blockquote { margin: 4pt 0 7pt; padding: 3pt 9pt; border-left: 2pt solid #777; background: #f6f6f6; }
blockquote p { margin: 0; }
code { font-family: Consolas, "Courier New", monospace; font-size: 8.8pt; background: #f2f2f2; padding: 0 1.5pt; }
table { border-collapse: collapse; margin: 5pt auto 7pt; font-size: 8.9pt; break-inside: avoid; }
th, td { padding: 1.8pt 7pt; text-align: left; vertical-align: top; }
th { border-top: 0.8pt solid #222; border-bottom: 0.5pt solid #222; font-weight: 700; }
tbody tr:last-child td { border-bottom: 0.8pt solid #222; }
.num { text-align: right; }
figure { margin: 7pt auto 8pt; break-inside: avoid; text-align: center; width: 88%; }
figure img { width: 100%; display: block; margin: 0 auto; }
figcaption { font-size: 8.8pt; margin-top: 3pt; color: #222; }
a { color: #1a4f9c; text-decoration: none; }
"""


def build() -> Path:
    bodies, refs = [], []
    for path in SECTIONS:
        text, found = split_references(path.read_text(encoding="utf-8"))
        refs += [r for r in found if r not in refs]
        bodies.append(text)
    doc = Doc(SECTIONS[0].parent)
    body = "\n".join(doc.blocks(t.splitlines()) for t in bodies)
    if refs:
        body += "\n" + doc.blocks(["## References", ""] + refs)
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(TITLE)}</title>'
            f"<style>{CSS}</style></head><body><h1>{html.escape(TITLE)}</h1>"
            f'<div class="byline">{html.escape(BYLINE)}</div>'
            f'<div class="links">Repository: <a href="{REPO_URL}">{html.escape(REPO_URL)}</a> · '
            f'Video presentation: <a href="{VIDEO_URL}">{html.escape(VIDEO_URL)}</a></div>'
            f'{body}</body></html>')
    BUILT.write_text(page, encoding="utf-8")

    chrome = next((c for c in CHROMES if c.exists()), None)
    if chrome is None:
        raise SystemExit(f"Chrome or Edge not found; open {BUILT} in a browser and print to PDF")
    subprocess.run([str(chrome), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={PDF}", BUILT.as_uri()], check=True, capture_output=True)
    number_pages(PDF, re.findall(r"<h2>(.*?)</h2>", body))
    return PDF


def number_pages(pdf: Path, sections: list[str]) -> None:
    """Page numbers and one bookmark per section, if pymupdf is available."""
    try:
        import pymupdf
    except ImportError:
        print("pymupdf not installed: no page numbers or bookmarks")
        return
    doc = pymupdf.open(pdf)
    texts = [p.get_text() for p in doc]
    toc = []
    for title in (html.unescape(re.sub("<[^>]+>", "", s)) for s in sections):
        page = next((i + 1 for i, t in enumerate(texts) if title in t.replace("\n", " ")), None)
        if page:
            toc.append([1, title, page])
    for i, p in enumerate(doc):
        label = str(i + 1)
        w = pymupdf.get_text_length(label, fontname="tiro", fontsize=9)
        p.insert_text(((p.rect.width - w) / 2, p.rect.height - 0.4 * 72), label, fontname="tiro", fontsize=9,
                      color=(0.3, 0.3, 0.3))
    doc.set_toc(toc)
    tmp = pdf.with_suffix(".tmp.pdf")
    doc.save(tmp)
    doc.close()
    tmp.replace(pdf)


if __name__ == "__main__":
    out = build()
    try:
        import pymupdf
        with pymupdf.open(out) as d:
            print(f"wrote {out} ({d.page_count} pages)")
    except ImportError:
        print(f"wrote {out}")
