"""Build formatted Word (.docx) report matching the DUT IT Faculty reference PDF style.

Reads `docs/BAO_CAO_HOC_PHAN_HOAN_CHINH.md`, renders:
- Styled Cover Page (Times New Roman, centered university header, student table)
- Running header "Báo cáo Học máy và ứng dụng"
- Headings, justified body paragraphs, bullet lists
- Styled tables with warm orange header fill (#F4B084) matching the reference PDF
- Automatically embedded 300 DPI figures with italic blue captions
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor


def _set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="595959"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="595959"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="595959"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="595959"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="808080"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="808080"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_formatted_runs(paragraph, text: str, font_size: int = 12, color: RGBColor | None = None) -> None:
    """Render inline **bold**, *italic*, and `code` markdown tokens cleanly in Times New Roman."""
    # Strip LaTeX $$ or $ delimiters gently for clean Word readability
    clean = text.replace("$$", "").replace("$", "")
    tokens = re.split(r"(\*\*.*?\*\*|`.*?`|\*[^*]+\*)", clean)
    for tok in tokens:
        if not tok:
            continue
        bold = False
        italic = False
        content = tok
        if tok.startswith("**") and tok.endswith("**"):
            bold = True
            content = tok[2:-2]
        elif tok.startswith("`") and tok.endswith("`"):
            content = tok[1:-1]
        elif tok.startswith("*") and tok.endswith("*"):
            italic = True
            content = tok[1:-1]
        run = paragraph.add_run(content)
        run.font.name = "Times New Roman"
        run.font.size = Pt(font_size)
        run.bold = bold
        run.italic = italic
        if color is not None:
            run.font.color.rgb = color


def _add_cover_page(doc: Document) -> None:
    """Create DUT IT Faculty style cover page."""
    lines = [
        ("TRƯỜNG ĐẠI HỌC BÁCH KHOA", 15, True, 6),
        ("KHOA CÔNG NGHỆ THÔNG TIN", 15, True, 36),
        ("BÁO CÁO HỌC PHẦN", 22, True, 12),
        ("HỌC MÁY VÀ ỨNG DỤNG", 16, False, 24),
        ("HỆ THỐNG NHẬN DIỆN VÀ PHÂN LOẠI 8 LOẠI BỆNH VỀ DA\nCHUẨN ISIC BẰNG HÌNH ẢNH", 17, True, 36),
    ]
    for txt, sz, bold, space_after in lines:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(space_after)
        run = p.add_run(txt)
        run.font.name = "Times New Roman"
        run.font.size = Pt(sz)
        run.bold = bold

    p_gv = doc.add_paragraph()
    p_gv.paragraph_format.left_indent = Cm(1.5)
    p_gv.paragraph_format.space_after = Pt(8)
    _add_formatted_runs(p_gv, "**Giảng viên hướng dẫn:** PGS.TS. Phạm Công Thắng *(hoặc điền GVHD của bạn)*", font_size=13)

    p_sv = doc.add_paragraph()
    p_sv.paragraph_format.left_indent = Cm(1.5)
    p_sv.paragraph_format.space_after = Pt(6)
    _add_formatted_runs(p_sv, "**Sinh viên thực hiện:**", font_size=13)

    tbl = doc.add_table(rows=2, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl)
    headers = ["HỌ VÀ TÊN SINH VIÊN", "MÃ SỐ SINH VIÊN", "LỚP SINH HOẠT"]
    vals = ["*(Điền Họ và tên của bạn)*", "*(Điền MSSV)*", "*(Điền Lớp)*"]
    for idx, h in enumerate(headers):
        cell = tbl.rows[0].cells[idx]
        _set_cell_shading(cell, "F4B084")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _add_formatted_runs(p, f"**{h}**", font_size=12)
    for idx, v in enumerate(vals):
        cell = tbl.rows[1].cells[idx]
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _add_formatted_runs(p, v, font_size=12)

    p_date = doc.add_paragraph()
    p_date.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_date.paragraph_format.space_before = Pt(90)
    _add_formatted_runs(p_date, "*Đà Nẵng, 12/2026*", font_size=13)
    doc.add_page_break()


def _add_markdown_table(doc: Document, table_lines: List[str]) -> None:
    rows_data: List[List[str]] = []
    for line in table_lines:
        parts = [c.strip() for c in line.strip().strip("|").split("|")]
        # Skip separator row like :--- | :-:
        if all(re.match(r"^:?-{2,}:?$", p) for p in parts if p):
            continue
        rows_data.append(parts)

    if not rows_data:
        return

    ncols = max(len(r) for r in rows_data)
    tbl = doc.add_table(rows=len(rows_data), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl)

    for r_idx, row in enumerate(rows_data):
        for c_idx in range(ncols):
            val = row[c_idx] if c_idx < len(row) else ""
            cell = tbl.rows[r_idx].cells[c_idx]
            if r_idx == 0:
                _set_cell_shading(cell, "F4B084")
            elif r_idx % 2 == 0:
                _set_cell_shading(cell, "FDF2EA")
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            if r_idx == 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                _add_formatted_runs(p, f"**{val.replace('**', '')}**", font_size=10)
            else:
                _add_formatted_runs(p, val, font_size=10)

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_after = Pt(4)


def build_docx(md_path: Path, out_docx: Path) -> None:
    doc = Document()

    # Page margins (standard Vietnamese academic report: left 3cm, right/top/bottom 2cm)
    for sec in doc.sections:
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(3.0)
        sec.right_margin = Cm(2.0)
        sec.different_first_page_header_footer = True
        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r = hdr.add_run("Báo cáo Học máy và ứng dụng")
        r.font.name = "Times New Roman"
        r.font.size = Pt(10)
        r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    # Set default Normal style to Times New Roman 12.5pt
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12.5)
    normal.paragraph_format.line_spacing = 1.3
    normal.paragraph_format.space_after = Pt(5)

    _add_cover_page(doc)

    raw_lines = md_path.read_text(encoding="utf-8").splitlines()
    # Skip manual HTML cover block at top of markdown until first `## TÓM TẮT`
    start_idx = 0
    for idx, ln in enumerate(raw_lines):
        if ln.strip().startswith("## TÓM TẮT"):
            start_idx = idx
            break

    lines = raw_lines[start_idx:]
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()

        if not stripped or stripped == "---":
            i += 1
            continue

        # Markdown Table block
        if stripped.startswith("|") and stripped.endswith("|"):
            tbl_block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_block.append(lines[i])
                i += 1
            _add_markdown_table(doc, tbl_block)
            continue

        # Embedded Image: ![Caption](../outputs/figures/...)
        img_match = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
        if img_match:
            caption, rel_path = img_match.group(1), img_match.group(2)
            img_file = (md_path.parent / rel_path).resolve()
            if img_file.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(6)
                p_img.paragraph_format.space_after = Pt(2)
                p_img.add_run().add_picture(str(img_file), width=Inches(5.6))

                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_cap.paragraph_format.space_after = Pt(8)
                _add_formatted_runs(
                    p_cap, f"*{caption}*", font_size=11, color=RGBColor(0x1F, 0x4E, 0x79)
                )
            i += 1
            continue

        # Headings (# Chapter -> page break before new chapter)
        if stripped.startswith("# "):
            doc.add_page_break()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(12)
            _add_formatted_runs(p, f"**{stripped[2:].strip()}**", font_size=16)
            i += 1
            continue

        if stripped.startswith("## "):
            title = stripped[3:].strip()
            p = doc.add_paragraph()
            if title in ("TÓM TẮT", "DANH MỤC HÌNH ẢNH", "DANH MỤC BẢNG"):
                if title != "TÓM TẮT":
                    doc.add_page_break()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                _add_formatted_runs(p, f"**{title}**", font_size=15)
            else:
                p.paragraph_format.space_before = Pt(10)
                p.paragraph_format.space_after = Pt(4)
                _add_formatted_runs(p, f"**{title}**", font_size=14)
            i += 1
            continue

        if stripped.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            _add_formatted_runs(p, f"**{stripped[4:].strip()}**", font_size=13)
            i += 1
            continue

        if stripped.startswith("#### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            _add_formatted_runs(p, f"**{stripped[5:].strip()}**", font_size=12.5)
            i += 1
            continue

        # Table captions like **Bảng 2.1.** ...
        if stripped.startswith("**Bảng "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(3)
            _add_formatted_runs(p, f"*{stripped.replace('**', '')}*", font_size=11, color=RGBColor(0x1F, 0x4E, 0x79))
            i += 1
            continue

        # Bullet or numbered list
        if stripped.startswith("- ") or re.match(r"^\d+\.\s+", stripped):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(0.8)
            p.paragraph_format.space_after = Pt(3)
            bullet_txt = "• " + stripped[2:] if stripped.startswith("- ") else stripped
            _add_formatted_runs(p, bullet_txt, font_size=12.5)
            i += 1
            continue

        # Standard paragraph
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Cm(0.8)
        _add_formatted_runs(p, stripped, font_size=12.5)
        i += 1

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    print(f"[DONE] Word report saved to: {out_docx} ({out_docx.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    build_docx(
        md_path=root / "docs" / "BAO_CAO_HOC_PHAN_HOAN_CHINH.md",
        out_docx=root / "docs" / "Bao_Cao_Hoc_Phan_Benh_Ve_Da.docx",
    )

