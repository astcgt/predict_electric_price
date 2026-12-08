"""Render the one-page team brief (report/TEAM_BRIEF.md and report/TEAM_BRIEF.en.md) to PDF.

usage: python scripts/team_brief_pdf.py --font-dir <dir with NotoSansTC-Regular.otf and NotoSansTC-Bold.otf>
needs: fpdf2, markdown-it-py. Noto Sans TC (SIL Open Font License) is used for both languages.
Relative links become GitHub links so they work outside the repository.
"""
import argparse, re
from pathlib import Path
from fpdf import FPDF, TextStyle, FontFace
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
GH = "https://github.com/astcgt/predict_electric_price/blob/master/"
DOCS = [("report/TEAM_BRIEF.md", "report/TEAM_BRIEF.pdf", "zh"),
        ("report/TEAM_BRIEF.en.md", "report/TEAM_BRIEF.en.pdf", "en")]
DATE = "2026-12-08"
AUTHOR = "Yi Liu"


def to_html(md_text, src):
    lines = md_text.splitlines()
    # drop the language switch line; put a date/author line under the title
    lines = [l for l in lines if not re.match(r"^(\*\*中文\*\* \| \[English\]|\[中文\]\(.*\) \| \*\*English\*\*)", l)]
    lines.insert(1, "")
    lines.insert(2, f"{DATE} · {AUTHOR}")
    md_text = "\n".join(lines)

    def link(m):
        text, target = m.group(1), m.group(2)
        if re.match(r"^[a-z]+://", target):
            return m.group(0)
        path = (Path(src).parent / target).as_posix()
        return f"[{text}]({GH}{path})"
    md_text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", link, md_text)
    html = MarkdownIt("commonmark").enable("table").render(md_text)
    # fpdf2 tables need an explicit width
    html = html.replace("<table>", '<table width="100%" border="1">')
    # first column (row names) gets a third of the width, the rest share the remainder
    def widths(m):
        heads = re.findall(r"<th>", m.group(0))
        rest = round(66 / max(1, len(heads) - 1))
        out = m.group(0).replace("<th>", '<th width="34%">', 1)
        return out.replace("<th>", f'<th width="{rest}%">')
    html = re.sub(r"<thead>.*?</thead>", widths, html, flags=re.S)
    # table cells ignore inline bold: shade the cells that were bold instead
    html = re.sub(r"<td><strong>(.*?)</strong></td>", r'<td bgcolor="#e6eef8">\1</td>', html)
    # left-align cells (the default justifies and stretches the spaces)
    html = html.replace("<td>", '<td align="left">').replace('<td bgcolor', '<td align="left" bgcolor')
    # more room between lines than the default
    for t in ("ul", "ol", "p"):
        html = html.replace(f"<{t}>", f'<{t} style="line-height: 1.45">')
    return html


class PDF(FPDF):
    def footer(self):
        self.set_y(-12)
        self.set_font("noto", size=8)
        self.set_text_color(120)
        self.cell(0, 8, f"{self.page_no()}/{{nb}}", align="C")


def render(src, dst, font_dir):
    pdf = PDF(format="letter")
    pdf.add_font("noto", "", str(Path(font_dir) / "NotoSansTC-Regular.otf"))
    pdf.add_font("noto", "B", str(Path(font_dir) / "NotoSansTC-Bold.otf"))
    pdf.set_margins(18, 16, 18)
    pdf.set_auto_page_break(True, 16)
    pdf.set_title(Path(src).stem)
    pdf.set_author(AUTHOR)
    pdf.set_creator("scripts/team_brief_pdf.py")
    pdf.add_page()
    pdf.set_font("noto", size=10.5)
    html = to_html((ROOT / src).read_text(encoding="utf-8"), src)
    styles = {"h1": TextStyle(color="#1f2937", font_size_pt=20, b_margin=2, t_margin=0),
              "h2": TextStyle(color="#1f4e8c", font_size_pt=14, b_margin=1, t_margin=6),
              "a": FontFace(color="#1f4e8c", emphasis="UNDERLINE")}
    # write section by section so a heading never sits alone at the bottom of a page
    for part in re.split(r"(?=<h2>)", html):
        if part.startswith("<h2>") and pdf.get_y() > pdf.h - 55:
            pdf.add_page()
        pdf.write_html(part, font_family="noto", tag_styles=styles,
                       li_prefix_color=(0, 0, 0), table_line_separators=True)
    pdf.output(str(ROOT / dst))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font-dir", required=True)
    a = ap.parse_args()
    for src, dst, _ in DOCS:
        render(src, dst, a.font_dir)
        print("wrote", dst)


if __name__ == "__main__":
    main()
