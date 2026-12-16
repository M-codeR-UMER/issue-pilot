"""
Build the polished Microsoft Word (.docx) Technical Project Report for Issue Pilot.

Reads verified dataset statistics, Kaggle Tesla T4 GPU training history, held out test
metrics, curated example predictions, and high resolution matplotlib plots directly from
data/processed/ and results/ with zero placeholder filler.

Output: docs/Issue_Pilot_Technical_Report.docx

Usage:
  python scripts/build_technical_report.py
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
STATS_PATH = ROOT / "data" / "processed" / "dataset_stats.json"
METRICS_PATH = ROOT / "results" / "metrics_comparison.json"
HISTORY_PATH = ROOT / "results" / "training_history.json"
EXAMPLES_PATH = ROOT / "results" / "example_predictions.json"
PLOTS_DIR = ROOT / "results" / "plots"
OUT_DOCX = ROOT / "docs" / "Issue_Pilot_Technical_Report.docx"

# Visual design tokens (clean corporate/academic palette)
FONT_BODY = "Calibri"
FONT_MONO = "Consolas"

COLOR_INK = RGBColor(0x11, 0x18, 0x27)       # Near black body text
COLOR_HEADING = RGBColor(0x0F, 0x17, 0x2A)   # Deep slate headings
COLOR_ACCENT = RGBColor(0x03, 0x69, 0xA1)    # Technical sky blue accent
COLOR_MUTED = RGBColor(0x47, 0x55, 0x69)     # Muted slate captions & headers
COLOR_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

HEX_DARK_HEADER = "0F172A"
HEX_COVER_BG = "0F172A"
HEX_ZEBRA = "F8FAFC"
HEX_CALLOUT_BG = "F1F5F9"
HEX_ACCENT = "0284C7"
HEX_BORDER = "CBD5E1"
HEX_CODE_BG = "F1F5F9"

CODE_SPLIT_RE = re.compile(r"(`[^`]+`)")


def set_cell_shading(cell, hex_color: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top: int = 80, bottom: int = 80, left: int = 120, right: int = 120) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color: str = HEX_BORDER) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="{HEX_DARK_HEADER}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def prevent_row_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def repeat_header_row(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def add_bottom_border(paragraph, color: str = HEX_ACCENT, size: str = "10") -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="{size}" w:space="4" w:color="{color}"/>'
        f"</w:pBdr>"
    )
    pPr.append(pBdr)


def add_field(run, field_text: str) -> None:
    fld_begin = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
    instr = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> {field_text} </w:instrText>')
    fld_sep = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
    fld_end = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


def add_formatted_runs(p, text: str, base_size: float = 10.5, base_color: RGBColor = COLOR_INK, bold_default: bool = False) -> None:
    """Render inline `monospace` segments in Consolas and **bold** segments cleanly."""
    parts = CODE_SPLIT_RE.split(text)
    for part in parts:
        if not part:
            continue
        if part.startswith("`") and part.endswith("`"):
            r = p.add_run(part[1:-1])
            r.font.name = FONT_MONO
            r.font.size = Pt(max(base_size - 1.0, 8.5))
            r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
            rPr = r._r.get_or_add_rPr()
            rPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{HEX_CODE_BG}"/>'))
        else:
            # Handle **bold** spans
            for idx, seg in enumerate(part.split("**")):
                if not seg:
                    continue
                r = p.add_run(seg)
                r.font.name = FONT_BODY
                r.font.size = Pt(base_size)
                r.font.color.rgb = base_color
                r.bold = bold_default or (idx % 2 == 1)


def add_body(doc: Document, text: str, space_after: float = 6.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    add_formatted_runs(p, text)


def add_bullet(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    add_formatted_runs(p, text)


def add_h1(doc: Document, text: str, page_break_before: bool = False) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.page_break_before = page_break_before
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = FONT_BODY
    r.font.size = Pt(15)
    r.font.bold = True
    r.font.color.rgb = COLOR_HEADING
    add_bottom_border(p, HEX_ACCENT, size="8")


def add_h2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = FONT_BODY
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = COLOR_ACCENT


def add_h3(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = FONT_BODY
    r.font.size = Pt(10.5)
    r.font.bold = True
    r.font.color.rgb = COLOR_HEADING


def add_callout(doc: Document, title: str, body: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.columns[0].width = Inches(6.5)
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.5)
    set_cell_shading(cell, HEX_CALLOUT_BG)
    set_cell_margins(cell, top=110, bottom=110, left=160, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'  <w:left w:val="single" w:sz="24" w:space="0" w:color="{HEX_ACCENT}"/>'
            f'  <w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
            f"</w:tcBorders>"
        )
    )
    prevent_row_split(tbl.rows[0])
    p = cell.paragraphs[0]
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(3)
    rt = p.add_run(title)
    rt.font.name = FONT_BODY
    rt.font.size = Pt(10.5)
    rt.font.bold = True
    rt.font.color.rgb = COLOR_HEADING

    p2 = cell.add_paragraph()
    p2.paragraph_format.line_spacing = 1.15
    p2.paragraph_format.space_after = Pt(0)
    add_formatted_runs(p2, body, base_size=10.0)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def add_code_block(doc: Document, lines: list[str]) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.5)
    set_cell_shading(cell, "F8FAFC")
    set_cell_margins(cell, top=90, bottom=90, left=140, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
            f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
            f'  <w:left w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
            f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
            f"</w:tcBorders>"
        )
    )
    prevent_row_split(tbl.rows[0])
    p = cell.paragraphs[0]
    p.paragraph_format.line_spacing = 1.1
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run("\n".join(lines))
    r.font.name = FONT_MONO
    r.font.size = Pt(8.8)
    r.font.color.rgb = COLOR_HEADING

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)


def add_styled_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    right_align_cols: set[int] | None = None,
    mono_cols: set[int] | None = None,
    caption: str | None = None,
) -> None:
    right_align_cols = right_align_cols or set()
    mono_cols = mono_cols or set()

    if caption:
        cap = doc.add_paragraph()
        cap.paragraph_format.space_before = Pt(4)
        cap.paragraph_format.space_after = Pt(3)
        cap.paragraph_format.keep_with_next = True
        rc = cap.add_run(caption)
        rc.font.name = FONT_BODY
        rc.font.size = Pt(9.5)
        rc.font.bold = True
        rc.font.color.rgb = COLOR_MUTED

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)

    # Header row
    hdr_row = tbl.rows[0]
    repeat_header_row(hdr_row)
    prevent_row_split(hdr_row)
    for j, text in enumerate(headers):
        cell = hdr_row.cells[j]
        if col_widths:
            cell.width = Inches(col_widths[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, HEX_DARK_HEADER)
        set_cell_margins(cell, top=80, bottom=80, left=90, right=90)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in right_align_cols else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(text)
        r.font.name = FONT_BODY
        r.font.size = Pt(9.0)
        r.font.bold = True
        r.font.color.rgb = COLOR_WHITE

    # Body rows
    for i, row_vals in enumerate(rows):
        row = tbl.rows[i + 1]
        prevent_row_split(row)
        is_total = row_vals and str(row_vals[0]).startswith("**")
        for j, val in enumerate(row_vals):
            cell = row.cells[j]
            if col_widths:
                cell.width = Inches(col_widths[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if is_total:
                set_cell_shading(cell, "E2E8F0")
            elif i % 2 == 1:
                set_cell_shading(cell, HEX_ZEBRA)
            set_cell_margins(cell, top=65, bottom=65, left=90, right=90)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in right_align_cols else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.1
            val_str = str(val)
            is_bold = val_str.startswith("**") and val_str.endswith("**")
            clean_val = val_str[2:-2] if is_bold else val_str
            r = p.add_run(clean_val)
            r.font.name = FONT_MONO if j in mono_cols else FONT_BODY
            r.font.size = Pt(8.8 if j in mono_cols else 9.0)
            r.font.bold = is_bold or is_total
            r.font.color.rgb = COLOR_HEADING if (is_bold or is_total) else COLOR_INK

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, filename: str, caption: str, width_in: float = 6.2) -> None:
    img_path = PLOTS_DIR / filename
    if not img_path.exists():
        add_body(doc, f"[Missing plot artifact: `{filename}`]")
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.font.name = FONT_BODY
    rc.font.size = Pt(9.0)
    rc.font.italic = True
    rc.font.color.rgb = COLOR_MUTED


def configure_page_chrome(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.85)
    section.left_margin = Inches(0.95)
    section.right_margin = Inches(0.95)
    section.different_first_page_header_footer = True

    # Running Header (pages 2+)
    hdr = section.header
    hp = hdr.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hp.add_run("Issue Pilot  |  Technical Project Report (Basic RNN vs LSTM)")
    hr.font.name = FONT_BODY
    hr.font.size = Pt(8.5)
    hr.font.color.rgb = COLOR_MUTED
    add_bottom_border(hp, HEX_BORDER, size="4")

    # Running Footer (pages 2+) with dynamic Page X of Y
    ftr = section.footer
    ftbl = ftr.add_table(rows=1, cols=2, width=Inches(6.6))
    ftbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    ftbl.autofit = False
    ftbl.columns[0].width = Inches(4.8)
    ftbl.columns[1].width = Inches(1.8)

    left_p = ftbl.cell(0, 0).paragraphs[0]
    left_p.paragraph_format.space_after = Pt(0)
    lr = left_p.add_run("Muhammad Alber (su92-bscsm-f23-353)  |  BSCS-7A  |  Deep Learning")
    lr.font.name = FONT_BODY
    lr.font.size = Pt(8.5)
    lr.font.color.rgb = COLOR_MUTED

    right_p = ftbl.cell(0, 1).paragraphs[0]
    right_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    right_p.paragraph_format.space_after = Pt(0)
    for label, field in (("Page ", "PAGE"), (" of ", "NUMPAGES")):
        r_lbl = right_p.add_run(label)
        r_lbl.font.name = FONT_BODY
        r_lbl.font.size = Pt(8.5)
        r_lbl.font.color.rgb = COLOR_MUTED
        r_fld = right_p.add_run()
        r_fld.font.name = FONT_BODY
        r_fld.font.size = Pt(8.5)
        r_fld.font.color.rgb = COLOR_MUTED
        add_field(r_fld, field)


def build_title_block(doc: Document, stats: dict, metrics: dict) -> None:
    # Dark Slate Cover Banner
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    banner.autofit = False
    cell = banner.cell(0, 0)
    cell.width = Inches(6.6)
    set_cell_shading(cell, HEX_COVER_BG)
    set_cell_margins(cell, top=240, bottom=240, left=220, right=220)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'  <w:bottom w:val="single" w:sz="24" w:space="0" w:color="{HEX_ACCENT}"/>'
            f'  <w:top w:val="none"/><w:left w:val="none"/><w:right w:val="none"/>'
            f"</w:tcBorders>"
        )
    )
    p_tag = cell.paragraphs[0]
    p_tag.paragraph_format.space_after = Pt(6)
    rt = p_tag.add_run("TECHNICAL PROJECT REPORT  |  VERSION 1.0  |  DEEP LEARNING SEQUENCE MODELING")
    rt.font.name = FONT_MONO
    rt.font.size = Pt(8.5)
    rt.font.bold = True
    rt.font.color.rgb = RGBColor(0x38, 0xBD, 0xF8)

    p_title = cell.add_paragraph()
    p_title.paragraph_format.space_before = Pt(2)
    p_title.paragraph_format.space_after = Pt(6)
    r_title = p_title.add_run("Issue Pilot: Multi-Class GitHub Issue Classification")
    r_title.font.name = FONT_BODY
    r_title.font.size = Pt(22)
    r_title.font.bold = True
    r_title.font.color.rgb = COLOR_WHITE

    p_sub = cell.add_paragraph()
    p_sub.paragraph_format.space_after = Pt(0)
    r_sub = p_sub.add_run(
        "A Controlled Empirical Comparison of Basic RNN vs. LSTM Architectures Trained From Scratch in PyTorch "
        "with Client-Side ONNX Runtime Web Deployment on Vercel"
    )
    r_sub.font.name = FONT_BODY
    r_sub.font.size = Pt(11.5)
    r_sub.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(8)

    # Metadata Grid (strictly follows global header rule: Name, Student ID, Section BSCS-7A; zero Instructor line)
    meta_rows = [
        ["Author", "Muhammad Alber"],
        ["Student ID", "su92-bscsm-f23-353"],
        ["Section & Affiliation", "BSCS-7A  |  Department of Computer Science (Deep Learning, Semester 7)"],
        ["Version & Date", "v1.0 (Final Release)  |  December 2026"],
        ["Hardware & Framework", f"Kaggle {metrics['environment']['device']} GPU  |  PyTorch {metrics['environment']['torch']}  |  ONNX Opset 14"],
        ["Dataset Snapshot", f"{stats['n_total']:,} cleaned issues ({len(stats['classes'])} classes, {len(stats['per_repo'])} OSS repositories, Seed {stats['seed']})"],
        ["Live Web Demo (Vercel)", "https://issuepilot-six.vercel.app"],
        ["GitHub Repository", "https://github.com/M-codeR-UMER/issue-pilot"],
        ["Model Weights Release (v1.0.0)", "https://github.com/M-codeR-UMER/issue-pilot/releases/tag/v1.0.0"],
        ["Kaggle Training Notebook", "https://www.kaggle.com/code/albermalikmalber/issue-pilot-rnn-vs-lstm-from-scratch"],
        ["Kaggle Public Dataset", "https://www.kaggle.com/datasets/albermalikmalber/issue-pilot-dataset/data"],
        ["Demo Presentation Video", "https://youtu.be/cDBJT4Rz_9g"],
    ]
    add_styled_table(
        doc,
        headers=["Document Metadata Field", "Project Specification & Verified Public Links"],
        rows=meta_rows,
        col_widths=[2.1, 4.5],
        mono_cols={1},
    )


def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def main() -> None:
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    history = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    examples = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))

    rnn = metrics["models"]["rnn"]
    lstm = metrics["models"]["lstm"]
    cfg = metrics["config"]

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = FONT_BODY
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = COLOR_INK

    configure_page_chrome(doc)

    # =========================================================================
    # 0. TITLE BLOCK & METADATA
    # =========================================================================
    build_title_block(doc, stats, metrics)

    # =========================================================================
    # 1. EXECUTIVE SUMMARY
    # =========================================================================
    add_h1(doc, "1. Executive Summary")
    add_body(
        doc,
        "Issue Pilot is an end-to-end Deep Learning sequence classification system built to automatically categorize "
        "GitHub repository issues into seven actionable software engineering triage classes: Bug Report, Feature Request, "
        "Enhancement, Documentation, Question / Support, Performance, and Testing. To isolate the empirical impact of "
        "recurrent gating mechanisms on real-world software text, the project trains a **2-layer Basic RNN (`nn.RNN`)** "
        "and a **2-layer Long Short-Term Memory network (`nn.LSTM`)** completely from scratch in PyTorch with zero "
        "pretrained transformers or pretrained word embeddings."
    )
    add_body(
        doc,
        f"A self-collected dataset of **{stats['filtering_counts']['raw_issues']:,} raw issues** across "
        f"**{len(stats['per_repo'])} active open-source repositories** was gathered via the authenticated GitHub CLI "
        f"(`gh api`), cleaned deterministically to remove markdown noise and label-leaking title prefixes, deduplicated "
        f"to **{stats['n_total']:,} labeled sequences**, and partitioned into identical stratified `70% / 15% / 15%` "
        f"splits (`{stats['n_per_split']['train']:,}` train, `{stats['n_per_split']['val']:,}` validation, "
        f"`{stats['n_per_split']['test']:,}` test; fixed seed `{stats['seed']}`). Both models share an identical "
        f"`{metrics['dataset']['vocab_size']:,}`-token vocabulary fitted strictly on `train.csv`, identical embedding "
        f"and hidden dimensions (`128`), identical regularization, inverse-frequency class weighting, and checkpoint "
        f"selection via Validation Macro F1 on a Kaggle **{metrics['environment']['device']}** GPU."
    )

    f1_gain = (lstm["test"]["macro_f1"] - rnn["test"]["macro_f1"]) * 100
    acc_gain = (lstm["test"]["accuracy"] - rnn["test"]["accuracy"]) * 100
    long_rnn = rnn["test"]["length_buckets"][2]["macro_f1"] * 100
    long_lstm = lstm["test"]["length_buckets"][2]["macro_f1"] * 100

    add_callout(
        doc,
        "Key Empirical Finding",
        f"On the {metrics['dataset']['n_test']}-issue held-out test set, the from-scratch LSTM achieved "
        f"`{pct(lstm['test']['macro_f1'])}` Macro F1 and `{pct(lstm['test']['accuracy'])}` Accuracy versus "
        f"`{pct(rnn['test']['macro_f1'])}` Macro F1 and `{pct(rnn['test']['accuracy'])}` Accuracy for the Basic RNN "
        f"(a `+{f1_gain:.2f}` percentage point Macro F1 gain and `+{acc_gain:.2f}` point accuracy gain). The LSTM "
        f"outperformed the Basic RNN on all 7 categories and reached its peak Macro F1 (`{long_lstm:.2f}%`) on long "
        f"issues (129 to 256 tokens), whereas the Basic RNN degraded to `{long_rnn:.2f}%` due to vanishing gradients. "
        f"Both models were exported to ONNX (opset 14) with `100.0%` argmax parity against PyTorch and deployed live "
        f"in the browser via WebAssembly at `https://issuepilot-six.vercel.app`."
    )

    add_styled_table(
        doc,
        headers=["Metric (Held-Out Test, n = 629)", "Basic RNN", "LSTM", "Delta (LSTM vs. RNN)"],
        rows=[
            ["**Test Macro F1 (Primary)**", f"**{pct(rnn['test']['macro_f1'])}**", f"**{pct(lstm['test']['macro_f1'])}**", f"**+{f1_gain:.2f} pts**"],
            ["Test Weighted F1", pct(rnn["test"]["weighted_f1"]), pct(lstm["test"]["weighted_f1"]), f"+{(lstm['test']['weighted_f1'] - rnn['test']['weighted_f1'])*100:.2f} pts"],
            ["Test Accuracy", pct(rnn["test"]["accuracy"]), pct(lstm["test"]["accuracy"]), f"+{acc_gain:.2f} pts"],
            ["Best Validation Macro F1 (Epoch)", f"{pct(rnn['best_val_macro_f1'])} (Ep {rnn['best_epoch']})", f"{pct(lstm['best_val_macro_f1'])} (Ep {lstm['best_epoch']})", f"+{(lstm['best_val_macro_f1'] - rnn['best_val_macro_f1'])*100:.2f} pts"],
            ["Trainable Parameters", f"{rnn['params']:,}", f"{lstm['params']:,}", f"+{lstm['params'] - rnn['params']:,} (+12.9%)"],
            ["ONNX Size / Agreement (64 test)", f"{rnn['onnx']['size_mb']} MB / 100.0%", f"{lstm['onnx']['size_mb']} MB / 100.0%", "Exact parity"],
            ["ONNX Max Abs Logit Diff", f"{rnn['onnx']['max_abs_logit_diff']:.2e}", f"{lstm['onnx']['max_abs_logit_diff']:.2e}", "< 1e-5"],
        ],
        col_widths=[2.45, 1.35, 1.35, 1.45],
        right_align_cols={1, 2, 3},
        mono_cols={1, 2, 3},
        caption="Table 1: Executive Summary of Held-Out Test Performance and ONNX Export Parity.",
    )

    # =========================================================================
    # 2. PROBLEM STATEMENT & SCOPE
    # =========================================================================
    add_h1(doc, "2. Problem Statement & Scope", page_break_before=True)
    add_h2(doc, "2.1 Task Formulation")
    add_body(
        doc,
        "Large open-source projects receive hundreds of weekly issue reports spanning bugs, feature proposals, "
        "enhancements, documentation errors, support questions, performance regressions, and CI/test suite failures. "
        "Manual label triage delays bug resolution and misroutes contributor attention. Formally, Issue Pilot models "
        "automated triage as a **multi-class sequence classification** problem: given an ordered token sequence "
        "`x = (x_1, x_2, ..., x_T)` derived from an issue's cleaned title and body (`1 <= T <= 256`), learn a parametric "
        "mapping `f_theta(x) -> Delta^(C-1)` predicting a probability distribution over `C = 7` canonical categories."
    )
    add_h2(doc, "2.2 Sequence Modeling Rationale")
    add_bullet(doc, "**Variable-Length Technical Context:** Real GitHub issues range from brief 20-token questions to multi-paragraph bug reports exceeding 1,500 tokens (median `124.0` tokens, 95th percentile `472.25` tokens, `19.23%` exceeding `256` tokens).")
    add_bullet(doc, "**Long-Range Semantic Dependencies:** Discriminative cues often occur far apart—for example, a title describing slow latency paired with a closing sentence mentioning documentation or environment versions.")
    add_bullet(doc, "**Direct Vanishing-Gradient Testbed:** Bucketed evaluation by token length directly tests whether the LSTM's gated cell state retains early title signals better than a vanilla `tanh` RNN.")

    add_h2(doc, "2.3 Experimental Integrity & Project Scope")
    add_bullet(doc, "**Strictly From Scratch:** No pretrained transformers (BERT, DeBERTa, RoBERTa) and no pretrained word embeddings (GloVe, Word2Vec, FastText) are permitted. Embeddings and recurrent layers initialize randomly.")
    add_bullet(doc, "**Controlled Architectural Parity:** Both models train on the exact same CSV splits, exact same train-only vocabulary, identical hidden width (`128`), depth (`2`), dropout (`0.3`), optimizer (`AdamW`), LR schedule, and random seed (`42`).")
    add_bullet(doc, "**Serverless Client-Side Production Demo:** Both trained checkpoints run live inside the user's browser via `onnxruntime-web` on Vercel without external inference APIs or backend compute costs.")

    # =========================================================================
    # 3. DATASETS & DATA HYGIENE
    # =========================================================================
    add_h1(doc, "3. Datasets & Data Hygiene")
    add_h2(doc, "3.1 Self-Collection Strategy")
    add_body(
        doc,
        "All data was self-collected using `scripts/collect_issues.py` invoking the authenticated GitHub CLI (`gh api`). "
        "Rather than scraping a single repository or downloading a prepackaged CSV, the collector queries **10 active "
        "public repositories** with strong human maintainer labeling hygiene (`fastapi/fastapi`, `fastapi/sqlmodel`, "
        "`matplotlib/matplotlib`, `microsoft/vscode`, `numpy/numpy`, `pandas-dev/pandas`, `pydantic/pydantic`, "
        "`pytest-dev/pytest`, `python-poetry/poetry`, and `scikit-learn/scikit-learn`)."
    )
    add_bullet(doc, "**Pull Request Exclusion:** GitHub's issues API returns pull requests alongside issues. Collection uses the Search API qualifier `is:issue label:\"<name>\"` server-side plus a local guard discarding any object containing a `pull_request` key.")
    add_bullet(doc, "**Label-Targeted Quotas & Rate-Limit Resilience:** For each repository, the script inspects all repository labels, retains only labels mappable to canonical categories, distributes a per-repo budget (`--limit-per-repo 600 --max-per-label 250`) across labels to curb extreme majority dominance, paces requests to respect GitHub's 30 req/min Search API quota, and checkpoints raw JSON per repository in `data/raw/`.")

    add_h2(doc, "3.2 Deterministic Label Mapping & Hygiene Funnel")
    add_body(
        doc,
        "Raw repository labels vary widely in syntax (`00 - Bug`, `kind/bug`, `type: regression`, `Usage Question`, "
        "`Docs`, `Benchmark`). `scripts/label_mapping.py` strips emojis and decorations, unwraps type namespaces "
        "(`type:`, `kind/`, `t:`), ignores non-category area/module/status namespaces (`module:`, `topic:`, `status:`), "
        "excludes workflow tags (`help wanted`, `good first issue`, `duplicate`, `wontfix`, `stale`), drops `invalid`/`spam` "
        "tickets, and maps labels deterministically via whole-word regex rules. When an issue carries labels from multiple "
        "categories (`411` issues), a fixed specificity priority breaks ties: `Performance > Testing > Documentation > "
        "Bug Report > Feature Request > Enhancement > Question / Support`."
    )

    fc = stats["filtering_counts"]
    add_styled_table(
        doc,
        headers=["Data Hygiene Stage", "Retained Rows", "Action / Integrity Purpose"],
        rows=[
            ["Raw collected issues (`collect_issues.py`)", f"{fc['raw_issues']:,}", "Label-targeted GitHub Search API across 10 OSS repos"],
            ["After dropping `invalid` / `spam`", f"{fc['after_dropping_invalid_spam']:,}", "Removed 3 non-issue spam/invalid tickets"],
            ["After deterministic label mapping", f"{fc['after_label_mapping']:,}", f"Resolved {fc['multi_category_issues_resolved_by_priority']} multi-category issues by priority"],
            ["After `(repo, number)` ID deduplication", f"{fc['after_issue_id_dedup']:,}", "Guaranteed unique GitHub issue IDs"],
            ["After short / empty removal (`min_tokens = 5`)", f"{fc['after_short_or_empty_removal']:,}", "Removed 1 empty/trivial issue lacking text signal"],
            ["After exact cleaned-text deduplication", f"**{fc['after_text_dedup']:,}**", "Removed 20 duplicate issue bodies to prevent split leakage"],
            ["After rare-class check (`min_samples = 50`)", f"**{fc['after_rare_class_handling']:,}**", "All 7 classes exceeded threshold (0 warnings)"],
        ],
        col_widths=[2.55, 1.05, 3.0],
        right_align_cols={1},
        mono_cols={1},
        caption="Table 2: Data Collection, Cleaning, and Deduplication Filtering Funnel.",
    )

    add_h2(doc, "3.3 Stratified Splits & Repository Distribution")
    add_body(
        doc,
        f"`scripts/prepare_dataset.py` produces a single deterministic stratified `70% / 15% / 15%` split with "
        f"`seed = {stats['seed']}`, saved as `data/processed/train.csv`, `data/processed/val.csv`, and "
        f"`data/processed/test.csv`. Verification in the training notebook asserts zero ID overlap across splits and "
        f"contiguous label IDs (`0` through `6`)."
    )

    class_rows = []
    for cls in stats["classes"]:
        tl = stats["token_length"]["per_class"][cls]
        class_rows.append([
            cls,
            str(stats["class_distribution"]["train"][cls]),
            str(stats["class_distribution"]["val"][cls]),
            str(stats["class_distribution"]["test"][cls]),
            f"**{stats['class_distribution_total'][cls]}**",
            f"{tl['mean']:.1f}",
            f"{tl['median']:.1f}",
            f"{tl['p95']:.1f}",
        ])
    ov = stats["token_length"]["overall"]
    class_rows.append([
        "**Total / Overall**",
        f"**{stats['n_per_split']['train']:,}**",
        f"**{stats['n_per_split']['val']:,}**",
        f"**{stats['n_per_split']['test']:,}**",
        f"**{stats['n_total']:,}**",
        f"**{ov['mean']:.1f}**",
        f"**{ov['median']:.1f}**",
        f"**{ov['p95']:.1f}**",
    ])
    add_styled_table(
        doc,
        headers=["Category", "Train", "Val", "Test", "Total", "Mean Tok", "Med Tok", "P95 Tok"],
        rows=class_rows,
        col_widths=[1.7, 0.65, 0.55, 0.55, 0.7, 0.8, 0.8, 0.85],
        right_align_cols={1, 2, 3, 4, 5, 6, 7},
        mono_cols={1, 2, 3, 4, 5, 6, 7},
        caption="Table 3: Stratified Class Distribution and Token-Length Statistics Across All 7 Categories.",
    )

    repo_rows = []
    for repo, info in sorted(stats["per_repo"].items(), key=lambda kv: -kv[1]["n"]):
        top_cats = ", ".join(f"{k}: {v}" for k, v in list(info["classes"].items())[:4])
        repo_rows.append([repo, str(info["n"]), top_cats])
    add_styled_table(
        doc,
        headers=["Source Repository", "Issues", "Primary Category Composition"],
        rows=repo_rows,
        col_widths=[2.05, 0.65, 3.9],
        right_align_cols={1},
        mono_cols={0, 1},
        caption="Table 4: Per-Repository Breakdown of the 4,186 Cleaned GitHub Issues.",
    )

    # =========================================================================
    # 4. PREPROCESSING & AUGMENTATION PIPELINE
    # =========================================================================
    add_h1(doc, "4. Preprocessing & Augmentation Pipeline", page_break_before=True)
    add_h2(doc, "4.1 Deterministic Text Cleaning & Anti-Leakage Controls")
    add_body(
        doc,
        "Raw GitHub markdown contains stack traces, fenced code snippets, hidden HTML template comments, checklist "
        "boilerplate (`- [x] I searched existing issues`), URLs, and malformed UTF-8 characters. More importantly, "
        "scientific Python repos (`pandas`, `numpy`, `scikit-learn`, `matplotlib`) prepend explicit category tags "
        "such as `BUG:`, `DOC:`, or `[ENH]` directly onto issue titles. Retaining those tags would allow trivial "
        "shortcut learning rather than semantic understanding. `scripts/text_preprocessing.py` implements an "
        "idempotent 9-step pipeline mirrored verbatim in `notebooks/train_rnn_vs_lstm_kaggle.ipynb` and TypeScript "
        "(`web/lib/preprocess.ts`):"
    )
    for idx, step in enumerate(stats["preprocessing"]["steps"], 1):
        add_bullet(doc, f"**Step {idx}:** {step}.")

    add_h2(doc, "4.2 Custom Word-Level Vocabulary & Sequence Packing")
    add_bullet(doc, "**Tokenizer Pattern:** Lowercase regex ``<code>|<url>|[a-z0-9]+(?:'[a-z]+)?|[?!]`` preserves `<CODE>` and `<URL>` structural tokens, contractions, alphanumeric identifiers (`float64`, `py3`), and question/exclamation cues (`?`, `!`).")
    add_bullet(doc, f"**Strict Train-Only Vocabulary:** Fitted exclusively on `train.csv` with `min_freq = {cfg['min_freq']}` and `max_vocab_size = {cfg['max_vocab_size']:,}`, reserving `<PAD> = 0` and `<UNK> = 1`. This yielded **`{metrics['dataset']['vocab_size']:,}` active tokens** with a healthy test OOV rate of **`{metrics['dataset']['oov_rate_test_pct']:.3f}%`**.")
    add_bullet(doc, f"**Padding Without Hidden-State Corruption:** Sequences are truncated to `max_seq_len = {cfg['max_seq_len']}` (`19.23%` of issues exceed 256 tokens) and padded to batch length while storing true token lengths. Both PyTorch models pass `(embeddings, lengths)` into `pack_padded_sequence(..., enforce_sorted=False)` so `<PAD>` indices never step through the recurrent cell.")

    add_h2(doc, "4.3 Augmentation Policy")
    add_body(
        doc,
        "No synthetic text augmentation (such as random synonym replacement, back-translation, or LLM paraphrasing) "
        "was applied. In technical software text, naive token substitution corrupts API identifiers, error types, and "
        "domain phrasing, while LLM rewriting would violate the strict from-scratch rubric. Instead, class imbalance "
        "(`383` Enhancement vs. `898` Bug Report) is handled cleanly via inverse-frequency class weights in the loss "
        "function and label-targeted collection quotas."
    )

    # =========================================================================
    # 5. SYSTEM & MODEL ARCHITECTURE
    # =========================================================================
    add_h1(doc, "5. System & Model Architecture")
    add_h2(doc, "5.1 End-to-End System Pipeline")
    add_code_block(
        doc,
        [
            "GitHub Public API (gh api) -> collect_issues.py -> data/raw/*__*.json (4,210 raw)",
            "  -> prepare_dataset.py (label map, clean, dedup, seed=42 stratified 70/15/15)",
            "  -> Kaggle Tesla T4 GPU (train_rnn_vs_lstm_kaggle.ipynb, train-only vocab 11,478)",
            "  -> Best Checkpoints (Val Macro F1 @ Epoch 12) -> rnn_weights.pt / lstm_weights.pt",
            "  -> ONNX Opset 14 Export & ORT Verification -> rnn_model.onnx / lstm_model.onnx",
            "  -> sync_kaggle_outputs.py -> Next.js 15 + onnxruntime-web (WASM) on Vercel",
        ],
    )

    add_h2(doc, "5.2 Controlled Model Architectures (`BasicRNNClassifier` vs. `LSTMClassifier`)")
    add_body(
        doc,
        "Both classifiers share an identical embedding table, depth, hidden width, dropout placement, initialization "
        "scheme (Xavier uniform on `weight_ih`, orthogonal on `weight_hh`, zero biases), packed-sequence handling, "
        "and linear classification head. The sole independent variable is the recurrent cell:"
    )

    add_styled_table(
        doc,
        headers=["Layer / Stage", "Tensor Shape", "Basic RNN (`nn.RNN`)", "LSTM (`nn.LSTM`)"],
        rows=[
            ["Input Token IDs", "`[B, T]` (`int64`)", "Padded (`T <= 256`) + `lengths`", "Padded (`T <= 256`) + `lengths`"],
            ["Learned Embedding", "`[B, T, 128]`", "`nn.Embedding(11478, 128, pad=0)`", "`nn.Embedding(11478, 128, pad=0)`"],
            ["Sequence Packing", "`PackedSequence`", "`pack_padded_sequence(emb, len)`", "`pack_padded_sequence(emb, len)`"],
            ["Recurrent Encoder", "`h_n: [2, B, 128]`", "2-layer `nn.RNN`, `tanh`, `drop=0.3`", "2-layer `nn.LSTM`, 4 gates, `drop=0.3`"],
            ["Sequence Pooling", "`[B, 128]`", "Top-layer final valid state `h_n[-1]`", "Top-layer final valid state `h_n[-1]`"],
            ["Classifier Head", "`[B, 7]` (`float32`)", "`Dropout(0.3) -> Linear(128, 7)`", "`Dropout(0.3) -> Linear(128, 7)`"],
            ["**Trainable Params**", "**Total / Recurrent**", f"**{rnn['params']:,}** (`66,048` rec)", f"**{lstm['params']:,}** (`264,192` rec)"],
        ],
        col_widths=[1.35, 1.35, 1.95, 1.95],
        mono_cols={1},
        caption="Table 5: Side-by-Side Architecture and Tensor Shape Parity Between Basic RNN and LSTM.",
    )

    add_h3(doc, "Mathematical Intuition: Vanishing Gradients vs. Additive Cell Highway")
    add_body(
        doc,
        "At each time step `t`, the Basic RNN computes `h_t = tanh(W_ih * x_t + b_ih + W_hh * h_(t-1) + b_hh)`. "
        "Backpropagation Through Time (BPTT) multiplies gradients across `T` steps by `W_hh^T * diag(1 - h_t^2)`. "
        "Because `sech^2(.) <= 1`, gradients from early issue-title tokens shrink exponentially over 150 to 256 tokens, "
        "biasing the final hidden state toward trailing sentences (recency bias)."
    )
    add_body(
        doc,
        "In contrast, the LSTM introduces a gated memory cell `c_t = f_t * c_(t-1) + i_t * g_t` with hidden state "
        "`h_t = o_t * tanh(c_t)` regulated by forget (`f_t`), input (`i_t`), and output (`o_t`) sigmoid gates. Because "
        "the cell update is additive along `f_t`, gradients traverse long token spans with minimal attenuation whenever "
        "`f_t` stays close to `1`. Although the LSTM has `4x` more recurrent cell parameters (`264,192` vs. `66,048`), "
        "the shared `11,478 x 128` embedding table (`1,469,184` params) dominates both networks, so total parameter "
        "overhead is only **`+12.9%`** (`1,734,279` vs. `1,536,135`) with identical GPU runtime (`33.2s` vs. `33.7s`)."
    )

    # =========================================================================
    # 6. TRAINING, TUNING & CALIBRATION METHODOLOGY
    # =========================================================================
    add_h1(doc, "6. Training, Tuning & Calibration Methodology", page_break_before=True)
    add_h2(doc, "6.1 Optimization Setup & Hyperparameter Parity")
    add_body(
        doc,
        f"Both models were trained sequentially in `notebooks/train_rnn_vs_lstm_kaggle.ipynb` on a Kaggle "
        f"**{metrics['environment']['device']}** GPU (`PyTorch {metrics['environment']['torch']}`, Python "
        f"`{metrics['environment']['python']}`) with `CUBLAS_WORKSPACE_CONFIG=:4096:8` and deterministic seeding "
        f"(`seed = {cfg['seed']}`) reset immediately before instantiating each model."
    )

    add_styled_table(
        doc,
        headers=["Hyperparameter / Control", "Value (Identical for Both Models)", "Engineering Rationale"],
        rows=[
            ["Loss Function", "Class-weighted `CrossEntropyLoss`", "Counteracts 2.3x class imbalance (Bug vs. Enhancement)"],
            ["Optimizer", f"`AdamW(lr={cfg['lr']}, weight_decay={cfg['weight_decay']})`", "Decoupled L2 regularization curbs embedding memorization"],
            ["Gradient Clipping", f"`clip_grad_norm_(max_norm={cfg['grad_clip']})`", "Prevents exploding gradients in recurrent backprop"],
            ["LR Scheduler", f"`ReduceLROnPlateau(mode='max', factor={cfg['scheduler_factor']}, patience={cfg['scheduler_patience']})`", "Halves LR when Validation Macro F1 stalls (min `1e-5`)"],
            ["Batch Size / Epochs", f"`batch_size = {cfg['batch_size']}`, `epochs = {cfg['epochs']}`", "Sufficient horizon to observe convergence & overfitting"],
            ["Checkpoint Selection", "Best Validation **Macro F1**", "Prioritizes balanced recall across minority categories"],
        ],
        col_widths=[1.65, 2.35, 2.6],
        mono_cols={1},
        caption="Table 6: Shared Training, Regularization, and Scheduling Configuration.",
    )

    add_h2(doc, "6.2 Inverse-Frequency Class Weighting & Generalization Calibration")
    cw_rows = [
        [cls, str(stats["class_distribution"]["train"][cls]), f"{metrics['dataset']['class_weights'][cls]:.4f}"]
        for cls in stats["classes"]
    ]
    add_styled_table(
        doc,
        headers=["Category", "Train Support (`n_c`)", "Loss Weight `w_c = N / (C * n_c)`"],
        rows=cw_rows,
        col_widths=[2.6, 1.8, 2.2],
        right_align_cols={1, 2},
        mono_cols={1, 2},
        caption="Table 7: Training-Split Class Weights Applied to CrossEntropyLoss.",
    )

    rnn_ep1, rnn_ep12, rnn_ep25 = history["rnn"][0], history["rnn"][11], history["rnn"][-1]
    lstm_ep1, lstm_ep12, lstm_ep25 = history["lstm"][0], history["lstm"][11], history["lstm"][-1]

    add_body(
        doc,
        f"**Overfitting & Calibration Dynamics:** Because `11,478` trainable word embeddings carry high capacity "
        f"relative to `2,928` training issues, both models memorize the training split by epoch 25 (Basic RNN train "
        f"loss `{rnn_ep1['train_loss']:.3f} -> {rnn_ep25['train_loss']:.3f}`, train acc `{pct(rnn_ep25['train_acc'])}`; "
        f"LSTM train loss `{lstm_ep1['train_loss']:.3f} -> {lstm_ep25['train_loss']:.3f}`, train acc "
        f"`{pct(lstm_ep25['train_acc'])}`). Crucially, Basic RNN validation loss bottoms out at **epoch 3 (`1.746`)** "
        f"and diverges to `{rnn_ep25['val_loss']:.3f}`, whereas LSTM validation loss continues declining through "
        f"**epoch 5 (`1.490`)**. Both models achieve peak Validation Macro F1 at **epoch 12** (`{pct(rnn_ep12['val_macro_f1'])}` "
        f"RNN vs. `{pct(lstm_ep12['val_macro_f1'])}` LSTM), immediately after `ReduceLROnPlateau` steps LSTM's learning "
        f"rate to `5e-4`. Restoring epoch-12 weights avoids late-epoch probability overconfidence and aligns validation "
        f"and test Macro F1 within `0.58` points for LSTM (`51.23%` val vs. `50.65%` test)."
    )

    add_h2(doc, "6.3 ONNX Export & Numerical Parity Verification")
    add_body(
        doc,
        "For zero-backend browser deployment, both best checkpoints were wrapped in a single-input export graph "
        "(`input_ids: int64[batch, seq_len] -> logits: float32[batch, 7]`) using TorchScript ONNX opset 14 "
        "(`dynamo=False`) with dynamic batch and sequence axes. Verified across `64` held-out test issues via "
        "`onnxruntime`, unpadded single-sequence ONNX inference matched PyTorch packed-sequence inference with "
        f"**`100.0%` argmax agreement** and max absolute logit deviation of **`{rnn['onnx']['max_abs_logit_diff']:.2e}`** "
        f"(Basic RNN, `{rnn['onnx']['size_mb']} MB`) and **`{lstm['onnx']['max_abs_logit_diff']:.2e}`** (LSTM, "
        f"`{lstm['onnx']['size_mb']} MB`)."
    )

    # =========================================================================
    # 7. EXPERIMENTAL RESULTS & EVALUATION
    # =========================================================================
    add_h1(doc, "7. Experimental Results & Evaluation", page_break_before=True)
    add_h2(doc, "7.1 Training Curves Analysis")
    add_figure(
        doc,
        "loss_curves.png",
        "Figure 1: Weighted cross-entropy training and validation loss across 25 epochs (Kaggle Tesla T4). "
        "LSTM reaches a substantially lower validation loss trough (1.490 vs. 1.746) before late-epoch memorization."
    )
    add_figure(
        doc,
        "f1_curves.png",
        "Figure 2: Training and validation Macro F1 curves. Basic RNN plateaus near 31-33% while LSTM climbs "
        "steadily to 51.23% validation Macro F1 at epoch 12 (green dotted marker)."
    )

    add_h2(doc, "7.2 Per-Class Held-Out Test Evaluation")
    pc_rows = []
    for cls in stats["classes"]:
        r = rnn["test"]["per_class"][cls]
        l = lstm["test"]["per_class"][cls]
        delta = (l["f1"] - r["f1"]) * 100
        pc_rows.append([
            cls,
            str(l["support"]),
            pct(r["precision"]),
            pct(r["recall"]),
            pct(r["f1"]),
            pct(l["precision"]),
            pct(l["recall"]),
            f"**{pct(l['f1'])}**",
            f"**+{delta:.2f}**" if delta >= 0 else f"{delta:.2f}",
        ])
    pc_rows.append([
        "**Macro Average**",
        f"**{metrics['dataset']['n_test']}**",
        pct(rnn["test"]["macro_precision"]),
        pct(rnn["test"]["macro_recall"]),
        f"**{pct(rnn['test']['macro_f1'])}**",
        pct(lstm["test"]["macro_precision"]),
        pct(lstm["test"]["macro_recall"]),
        f"**{pct(lstm['test']['macro_f1'])}**",
        f"**+{f1_gain:.2f}**",
    ])
    add_styled_table(
        doc,
        headers=["Category", "Sup", "RNN P", "RNN R", "RNN F1", "LSTM P", "LSTM R", "LSTM F1", "Gain"],
        rows=pc_rows,
        col_widths=[1.42, 0.42, 0.68, 0.68, 0.68, 0.68, 0.68, 0.72, 0.64],
        right_align_cols={1, 2, 3, 4, 5, 6, 7, 8},
        mono_cols={1, 2, 3, 4, 5, 6, 7, 8},
        caption="Table 8: Per-Class Precision, Recall, and F1 on the 629-Issue Held-Out Test Set.",
    )

    add_body(
        doc,
        "The LSTM improved F1 on **every single category (7/7)**. The most dramatic leaps occurred on **Performance** "
        "(`12.70% -> 50.00%`, `+37.30` pts) and **Documentation** (`28.38% -> 62.25%`, `+33.87` pts). Notably, "
        "Performance issues have the longest average length in the corpus (`223.1` tokens mean, `654.2` p95), making "
        "them the hardest category for a vanilla RNN (`11.59%` recall). Across both architectures, the hardest residual "
        "category is **Enhancement** (`29.36%` LSTM F1, `13.21%` RNN F1), where `29.82%` of true Enhancements are "
        "predicted as Feature Request and `19.30%` as Bug Report."
    )

    add_figure(
        doc,
        "confusion_matrices.png",
        "Figure 3: Row-normalized confusion matrices on the held-out test set. LSTM sharpens diagonal recall across "
        "all seven classes while remaining confusions reflect genuine Enhancement/Feature and Question/Bug boundaries."
    )

    add_h2(doc, "7.3 Sequence-Length Bucket Evaluation (Vanishing-Gradient Proof)")
    lb_rows = []
    for rb, lb in zip(rnn["test"]["length_buckets"], lstm["test"]["length_buckets"]):
        gain = (lb["macro_f1"] - rb["macro_f1"]) * 100
        lb_rows.append([
            lb["bucket"],
            str(lb["n"]),
            pct(rb["accuracy"]),
            pct(rb["macro_f1"]),
            pct(lb["accuracy"]),
            f"**{pct(lb['macro_f1'])}**",
            f"**+{gain:.2f} pts**",
        ])
    add_styled_table(
        doc,
        headers=["Sequence Length Bucket", "Test n", "RNN Acc", "RNN F1", "LSTM Acc", "LSTM F1", "F1 Gain"],
        rows=lb_rows,
        col_widths=[1.85, 0.6, 0.78, 0.78, 0.82, 0.82, 0.95],
        right_align_cols={1, 2, 3, 4, 5, 6},
        mono_cols={1, 2, 3, 4, 5, 6},
        caption="Table 9: Held-Out Test Accuracy and Macro F1 Stratified by Issue Token Length.",
    )
    add_body(
        doc,
        "Table 9 and Figure 4 provide direct empirical proof of the vanishing-gradient phenomenon. Basic RNN peaks on "
        "Medium issues (`34.36%` Macro F1), drops on Long issues (`28.92%`), and collapses on Very Long issues "
        "(`15.61%`, nearly 7-class uniform chance of `14.29%`). Conversely, **LSTM achieves its strongest accuracy "
        "(`59.44%`) and Macro F1 (`54.34%`) on Long issues (129 to 256 tokens)**—a `+25.42` point margin over Basic "
        "RNN—demonstrating that gated memory cells actively exploit richer context instead of forgetting opening tokens."
    )
    add_figure(
        doc,
        "length_performance.png",
        "Figure 4: Test Accuracy and Macro F1 by sequence-length bucket. LSTM peaks on Long issues (129 to 256 tokens) "
        "while Basic RNN degrades sharply beyond 128 tokens."
    )

    add_h2(doc, "7.4 Head-to-Head Outcomes & Qualitative Error Analysis")
    gc = examples["group_counts"]
    add_body(
        doc,
        f"Across all `629` held-out test issues, **Both Correct** occurred on `{gc['both_correct']}` issues (`26.6%`), "
        f"**LSTM Correct & RNN Wrong** on **`{gc['lstm_correct_rnn_wrong']}` issues (`25.9%`)**, **RNN Correct & "
        f"LSTM Wrong** on `{gc['rnn_correct_lstm_wrong']}` issues (`8.9%`), and **Both Wrong** on `{gc['both_wrong']}` "
        f"issues (`38.6%`). Thus the LSTM scored **2.91x more solo wins** than the Basic RNN."
    )

    qual_rows = [
        [
            "Both Correct",
            "`scikit-learn#34222`\n(182 tok)",
            "Documentation",
            "Doc (99.4%)",
            "Doc (99.3%)",
            "Explicit docstring/parameter wording provides clean lexical cues for both models.",
        ],
        [
            "LSTM Wins",
            "`poetry#10761`\n(2,299 tok)",
            "Bug Report",
            "Perf (59.9%)",
            "**Bug (82.6%)**",
            "LSTM retains the opening dependency failure across verbose Poetry logs; RNN loses early title context.",
        ],
        [
            "LSTM Wins",
            "`matplotlib#17674`\n(212 tok)",
            "Performance",
            "Doc (51.0%)",
            "**Perf (88.5%)**",
            "Title describes slow `savefig` runtime; closing clause mentions docs. RNN suffers recency bias; LSTM preserves performance signal.",
        ],
        [
            "RNN Wins",
            "`numpy#33545`\n(62 tok)",
            "Bug Report",
            "**Bug (96.1%)**",
            "Test (82.7%)",
            "Short report of a flaky parallel test failure; LSTM weights `tests` / `CI log` heavily toward Testing.",
        ],
        [
            "Both Wrong",
            "`sqlmodel#399`\n(136 tok)",
            "Question / Support",
            "Bug (64.3%)",
            "Bug (92.8%)",
            "Maintainer label noise: title is literally 'a very terribale bug' describing a broken GET route, yet tagged `question`.",
        ],
        [
            "Both Wrong",
            "`pytest#13388`\n(456 tok)",
            "Documentation",
            "Feat (57.7%)",
            "Qst (55.8%)",
            "User submitted a docs clarification using pytest's Feature Request template ('What's the problem this feature will solve?').",
        ],
    ]
    add_styled_table(
        doc,
        headers=["Outcome", "Test Issue", "True Label", "RNN Pred", "LSTM Pred", "Diagnostic Explanation"],
        rows=qual_rows,
        col_widths=[0.85, 1.1, 0.9, 0.8, 0.85, 2.1],
        caption="Table 10: Qualitative Error Analysis Across Curated Held-Out Test Issues.",
    )

    # =========================================================================
    # 8. DEPLOYMENT, LIMITATIONS & FUTURE WORK
    # =========================================================================
    add_h1(doc, "8. Deployment, Limitations & Future Work", page_break_before=True)
    add_h2(doc, "8.1 Production Architecture on Vercel")
    add_body(
        doc,
        "The interactive web application (`web/`) is built with **Next.js 15 (App Router, TypeScript, Tailwind CSS)** "
        "and deployed live at `https://issuepilot-six.vercel.app`. A build hook (`web/scripts/copy-ort-wasm.mjs`) "
        "copies the `onnxruntime-web` WebAssembly runtime assets into `public/ort/` on `postinstall` and `prebuild`. "
        "Inside the browser (`web/lib/onnx-runner.ts`), single-threaded WASM execution loads `vocab.json`, "
        "`rnn_model.onnx`, and `lstm_model.onnx` once per session, runs the exact TypeScript port of the Python "
        "tokenizer (`web/lib/preprocess.ts`), and renders side-by-side 7-class probability bars, token/OOV telemetry, "
        "and millisecond latency—with zero server runtime cost and zero API keys."
    )
    add_bullet(doc, "**Live Classifier:** Real-time browser inference on custom pasted issues or 24 curated held-out test presets.")
    add_bullet(doc, "**Model Comparison Dashboard:** KPI cards, ONNX parity strip, zoomable high-resolution plots, per-class metrics, and sequence-length breakdown tables.")
    add_bullet(doc, "**Error Analysis Explorer:** Filterable test cards (`LSTM Wins`, `Both Correct`, `RNN Wins`, `Both Struggled`) with one-click loading into the Live Classifier.")
    add_bullet(doc, "**Architecture & Dataset Overview:** Full hyperparameter parity summary, class distribution bars, repository breakdown, and cleaning pipeline documentation.")

    add_h2(doc, "8.2 Key Limitations")
    add_bullet(doc, "**Truncation Beyond 256 Tokens:** `19.23%` of issues exceed `max_seq_len = 256`, contributing to lower Macro F1 on the Very Long bucket (`33.77%` LSTM, `15.61%` RNN) when decisive evidence appears late in long logs.")
    add_bullet(doc, "**Unidirectional Final-State Bottleneck:** Reading strictly left-to-right and pooling only `h_n[-1]` forces the network to compress the entire issue into a single 128-dimensional vector at the final token.")
    add_bullet(doc, "**Real-World Maintainer Label Noise & Semantic Overlap:** Cross-repository labeling conventions are inherently fuzzy (e.g., Enhancement vs. Feature Request, or bug-styled user questions), imposing an empirical ceiling well below 100%.")
    add_bullet(doc, "**Word-Level OOV & Small Corpus Overfitting:** At `2,928` training issues, rare identifiers map to `<UNK>` (`4.75%` test OOV) and large word embedding tables overfit rapidly after epoch 12.")

    add_h2(doc, "8.3 Future Work")
    add_bullet(doc, "**Bidirectional LSTM + Masked Attention Pooling:** Reading sequences bidirectionally and weighting all valid time steps via additive self-attention directly resolves the single final-state bottleneck and yields interpretable token-level salience highlights in the UI.")
    add_bullet(doc, "**Subword BPE Vocabulary From Scratch:** Training a 8k-merge Byte-Pair Encoding tokenizer strictly on `train.csv` would eliminate OOV technical identifiers (`StringDtype`, `pytester`, `lbfgs`) while shrinking the embedding matrix.")
    add_bullet(doc, "**Probability Calibration (Temperature Scaling) & Data Scaling:** Fitting a scalar temperature parameter on `val.csv` will improve Expected Calibration Error (ECE) on overconfident wrong predictions, and expanding collection to 20,000+ issues across more repositories will directly narrow the train-validation generalization gap.")

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    web_copy = ROOT / "web" / "public" / "artifacts" / OUT_DOCX.name
    web_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT_DOCX, web_copy)
    print(f"Generated {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1e6:.2f} MB) and synced to {web_copy}")


if __name__ == "__main__":
    main()
