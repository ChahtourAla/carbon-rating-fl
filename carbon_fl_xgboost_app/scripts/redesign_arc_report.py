"""Restyle the edited ARC report without changing its content."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_ROW_HEIGHT_RULE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "presentations" / "arc_testnet_deployment_and_run_report.docx"
OUTPUT = ROOT / "presentations" / "arc_testnet_deployment_and_run_report_redesigned.docx"

INK = "1F2933"
SLATE = "334E68"
TEAL = "0F766E"
SKY = "E8F3F5"
MIST = "F6F8FA"
WHITE = "FFFFFF"
LINE = "D7E0E7"
MUTED = "627D98"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    for old in tc_pr.findall(qn("w:shd")):
        tc_pr.remove(old)
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    tc_pr.append(shading)


def set_cell_border(cell, **kwargs: dict[str, str]) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge, attributes in kwargs.items():
        tag = "w:" + edge
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        for key, value in attributes.items():
            element.set(qn("w:" + key), value)


def set_paragraph_bottom_border(paragraph, color: str, size: str = "16") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    borders = p_pr.first_child_found_in("w:pBdr")
    if borders is None:
        borders = OxmlElement("w:pBdr")
        p_pr.append(borders)
    bottom = borders.find(qn("w:bottom"))
    if bottom is None:
        bottom = OxmlElement("w:bottom")
        borders.append(bottom)
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "8")
    bottom.set(qn("w:color"), color)


def add_page_number(paragraph) -> None:
    paragraph.add_run("PAGE ")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    paragraph._p.append(field)


def clear_table_borders(table) -> None:
    table_pr = table._tbl.tblPr
    borders = table_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        table_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = borders.find(qn(f"w:{edge}"))
        if element is None:
            element = OxmlElement(f"w:{edge}")
            borders.append(element)
        element.set(qn("w:val"), "nil")


def style_run(run, *, size: float | None = None, bold: bool | None = None, color: str | None = None) -> None:
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(f"Edited source report not found: {SOURCE}")

    document = Document(SOURCE)
    section = document.sections[0]
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.82)
    section.right_margin = Inches(0.82)

    styles = document.styles
    normal = styles["Normal"]
    normal.font.name = "Aptos"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Aptos")
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor.from_string(INK)
    normal.paragraph_format.space_after = Pt(8)
    normal.paragraph_format.line_spacing = 1.13

    title_style = styles["Title"]
    title_style.font.name = "Georgia"
    title_style._element.rPr.rFonts.set(qn("w:eastAsia"), "Georgia")
    title_style.font.size = Pt(29)
    title_style.font.bold = False
    title_style.font.color.rgb = RGBColor.from_string(INK)
    title_style.paragraph_format.space_after = Pt(8)

    heading = styles["Heading 1"]
    heading.font.name = "Aptos Display"
    heading._element.rPr.rFonts.set(qn("w:eastAsia"), "Aptos Display")
    heading.font.size = Pt(15)
    heading.font.bold = True
    heading.font.color.rgb = RGBColor.from_string(SLATE)
    heading.paragraph_format.space_before = Pt(20)
    heading.paragraph_format.space_after = Pt(7)

    # Cover treatment: title, subtitle, and introductory note stay on a clean first page.
    if document.paragraphs:
        title = document.paragraphs[0]
        title.alignment = WD_ALIGN_PARAGRAPH.LEFT
        title.paragraph_format.space_before = Pt(72)
        set_paragraph_bottom_border(title, TEAL, "20")
    if len(document.paragraphs) > 1:
        subtitle = document.paragraphs[1]
        subtitle.alignment = WD_ALIGN_PARAGRAPH.LEFT
        subtitle.paragraph_format.space_after = Pt(26)
        for run in subtitle.runs:
            style_run(run, size=9, color=MUTED)
    if len(document.paragraphs) > 2:
        lead = document.paragraphs[2]
        lead.paragraph_format.space_after = Pt(22)
        lead.paragraph_format.line_spacing = 1.2
        for run in lead.runs:
            style_run(run, size=11, color=SLATE)
        lead.paragraph_format.page_break_after = True

    for paragraph in document.paragraphs:
        if paragraph.style.name == "Heading 1":
            set_paragraph_bottom_border(paragraph, TEAL, "8")
            paragraph.paragraph_format.keep_with_next = True

    # Summary cards: preserve the original values but remove the generic template appearance.
    for table in document.tables[:3]:
        clear_table_borders(table)
        cell = table.cell(0, 0)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, MIST)
        set_cell_border(
            cell,
            left={"val": "single", "sz": "22", "color": TEAL},
            top={"val": "single", "sz": "4", "color": LINE},
            bottom={"val": "single", "sz": "4", "color": LINE},
        )
        for index, paragraph in enumerate(cell.paragraphs):
            paragraph.paragraph_format.space_after = Pt(1 if index < 2 else 6)
            if index == 0:
                for run in paragraph.runs:
                    style_run(run, size=8, bold=True, color=MUTED)
            elif index == 1:
                for run in paragraph.runs:
                    style_run(run, size=17, bold=True, color=SLATE)
            else:
                for run in paragraph.runs:
                    style_run(run, size=9, color=MUTED)

    # Evidence tables: muted header, generous row spacing, and only horizontal rules.
    for table_index, table in enumerate(document.tables[3:], start=3):
        clear_table_borders(table)
        for row_index, row in enumerate(table.rows):
            row.height_rule = WD_ROW_HEIGHT_RULE.AT_LEAST
            for cell in row.cells:
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_cell_border(cell, bottom={"val": "single", "sz": "4", "color": LINE})
                if row_index == 0:
                    set_cell_shading(cell, SLATE)
                elif row_index % 2 == 0:
                    set_cell_shading(cell, MIST)
                else:
                    set_cell_shading(cell, WHITE)
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_before = Pt(3)
                    paragraph.paragraph_format.space_after = Pt(3)
                    for run in paragraph.runs:
                        if row_index == 0:
                            style_run(run, size=9, bold=True, color=WHITE)
                        else:
                            style_run(run, size=8.7, color=INK)

    # Make the Swarm address visually distinct without changing text or link destinations.
    for paragraph in document.paragraphs:
        if paragraph.text.startswith("Training Swarm address:"):
            paragraph.paragraph_format.space_before = Pt(6)
            paragraph.paragraph_format.space_after = Pt(14)
            set_paragraph_bottom_border(paragraph, LINE, "4")
            for run in paragraph.runs:
                style_run(run, size=9.5, color=TEAL)

    # Header and footer are intentionally conventional so the report reads like a human-prepared brief.
    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.LEFT
    header.text = "RIZEMIND  /  ARC TESTNET"
    header.paragraph_format.space_after = Pt(6)
    for run in header.runs:
        style_run(run, size=8.5, bold=True, color=TEAL)
    set_paragraph_bottom_border(header, LINE, "5")

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.clear()
    footer.add_run("TECHNICAL REPORT   |   ")
    add_page_number(footer)
    for run in footer.runs:
        style_run(run, size=8, color=MUTED)

    # Do not replace the user's file. Save the design revision as a separate document.
    document.save(OUTPUT)
    print(f"Created {OUTPUT}")


if __name__ == "__main__":
    main()
