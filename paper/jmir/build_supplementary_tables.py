"""Build Multimedia Appendix 2: Supplementary Tables for the JMIR submission.

Moves the 2 overflow reference tables out of the main manuscript so the main
text complies with JMIR's 5-table readability guideline and 10pt portrait table
formatting standard without dropping content:
  - Table S1: Research gap and methodological positioning of PharmaGNN against
    15 peer-reviewed DDI models and benchmarks (2018-2025).
  - Table S2: The 10 author-curated CYP450 structural alert SMARTS patterns,
    parsed verbatim from src/explain.py via build_jmir_docx.cyp_panel().

Follows JMIR Multimedia Appendix guidelines (support.jmir.org/hc/en-us/articles/115001511267):
the document uses a descriptive internal title without embedding the manuscript
title or numbering itself as "Multimedia Appendix N" inside the document body.

Usage: .venv/bin/python paper/jmir/build_supplementary_tables.py
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from build_jmir_docx import (
    ACCENT_HEX,
    ACCENT_RGB,
    BORDER_HEX,
    H2_RGB,
    HERE,
    MUTED_RGB,
    REPO_ROOT,
    _add_formatted_paragraph,
    _append_rich_runs,
    _set_cell_margins,
    cyp_panel,
)

DEFAULT_OUT = HERE / "submission_package" / "Multimedia_Appendix_2_Supplementary_Tables.docx"

LITERATURE_ROWS: List[List[str]] = [
    ["Decagon (Zitnik et al., 2018)", "2018", "PPI + DDI graph", "Random / edge", "No", "Yes", "No", "TwoSides"],
    ["CASTER (Huang et al., 2020)", "2020", "SMILES substruct.", "Random / unseen", "No", "Yes", "Qual.", "No"],
    ["KGNN (Lin et al., 2020)", "2020", "Knowledge graph", "Random", "No", "Yes", "No", "No"],
    ["SSI-DDI (Nyamabo et al., 2021)", "2021", "2D mol. graph", "Inductive S1/S2", "No", "No", "Qual.", "No"],
    ["SumGNN (Yu et al., 2021)", "2021", "Biomedical KG", "Random / inductive", "No", "Yes", "Qual.", "No"],
    ["GMPNN-CS (Nyamabo et al., 2022)", "2022", "2D mol. graph", "Inductive S1/S2", "No", "No", "Qual.", "No"],
    ["SA-DDI (Yang et al., 2022)", "2022", "2D mol. graph", "Inductive S1/S2", "No", "No", "Qual.", "No"],
    ["3DGT-DDI (He et al., 2022)", "2022", "3D graph + text", "Random", "No", "No", "No", "No"],
    ["EmerGNN (Zhang et al., 2023)", "2023", "Biomedical KG", "Emerging S1/S2", "Yes", "Yes", "Qual.", "No"],
    ["MRCGNN (Xiong et al., 2023)", "2023", "2D graph + DDI", "Random / cold", "No", "Yes", "No", "No"],
    ["DMFDDI (Gan et al., 2023)", "2023", "Multimodal drug", "Random / cold", "No", "Yes", "No", "No"],
    ["TIGER (Su et al., 2024)", "2024", "2D graph + KG", "Random / inductive", "No", "Yes", "Qual.", "No"],
    ["DrugDAGT (Chen et al., 2024)", "2024", "2D graph + contr.", "Random / cold", "No", "Yes", "Qual.", "No"],
    ["SAGAN (Zhang et al., 2025)", "2025", "2D mol. graph", "Domain-shift cold", "No", "Yes", "Qual.", "No"],
    ["DDI-Ben (Shen et al., 2025)", "2025", "Benchmark suite", "Structural / temp.", "Yes", "Yes", "No", "No"],
    ["PharmaGNN (this study)", "2026", "Raw SMILES → 2D", "Struct.-keyed cold & scaf.", "5 seeds + H2H", "ECFP4+XGB", "Del. + SMARTS", "4 pre-spec. gates"],
]


def _style_appendix(doc: Document) -> None:
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(0.65)
    sec.bottom_margin = Inches(0.65)
    sec.left_margin = Inches(0.80)
    sec.right_margin = Inches(0.80)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.2
    normal.paragraph_format.space_after = Pt(5)

    for level, size, color in (("Heading 1", 14, ACCENT_RGB), ("Heading 2", 11.5, H2_RGB)):
        st = doc.styles[level]
        st.font.name = "Times New Roman"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = color
        st.paragraph_format.space_before = Pt(10)
        st.paragraph_format.space_after = Pt(4)
        st.paragraph_format.keep_with_next = True


def _add_clean_table(
    doc: Document,
    caption: str,
    headers: List[str],
    rows: List[List[str]],
    col_widths: List[float],
    font_size: float,
    bold_last_row: bool = False,
    footnote: str | None = None,
    page_break_before: bool = False,
) -> None:
    cap = _add_formatted_paragraph(doc, caption, space_after=4, font_size=10.0, keep_with_next=True)
    cap.paragraph_format.space_before = Pt(6)
    if page_break_before:
        cap.paragraph_format.page_break_before = True

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="10" w:space="0" w:color="{ACCENT_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="10" w:space="0" w:color="{ACCENT_HEX}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    table._tbl.tblPr.append(borders)
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))

    for idx, htext in enumerate(headers):
        cell = table.rows[0].cells[idx]
        cell.width = Inches(col_widths[idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_margins(cell, top=50, bottom=50, left=45, right=45)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.06
        _append_rich_runs(p, htext, font_size=font_size, base_bold=True)

    for r_idx, rvals in enumerate(rows):
        row = table.rows[r_idx + 1]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        is_last = bold_last_row and (r_idx == len(rows) - 1)
        for c_idx, val in enumerate(rvals):
            cell = row.cells[c_idx]
            cell.width = Inches(col_widths[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_margins(cell, top=24, bottom=24, left=42, right=42)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.06
            _append_rich_runs(p, val, font_size=font_size, base_bold=is_last)

    if footnote:
        fn = _add_formatted_paragraph(doc, footnote, space_after=8, font_size=9.0, color=MUTED_RGB)
        fn.paragraph_format.space_before = Pt(3)


def build_supplementary_tables(out_path: Path = DEFAULT_OUT) -> Path:
    """Generate the Supplementary Tables DOCX containing Tables S1 and S2."""
    doc = Document()
    _style_appendix(doc)

    # JMIR Multimedia Appendix rule: descriptive title only; omit manuscript title
    # and omit "Multimedia Appendix N" numbering inside the file itself.
    h = doc.add_heading("Supplementary Tables: Literature Positioning and Cytochrome P450 Structural Alert Panel", level=1)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _add_formatted_paragraph(
        doc,
        "This supplementary file accompanies a manuscript submitted to JMIR Bioinformatics and Biotechnology. "
        "It provides (1) the methodological positioning matrix comparing PharmaGNN against peer-reviewed "
        "drug-drug interaction models (Table S1) and (2) the verbatim 10-pattern cytochrome P450 (CYP450) "
        "SMARTS panel parsed directly from the served explainer source (Table S2).",
        space_after=8,
        font_size=10.0,
        color=MUTED_RGB,
    )

    _add_clean_table(
        doc,
        caption="Table S1. Research gap and methodological positioning of PharmaGNN against peer-reviewed drug-drug interaction models and benchmarks (2018–2025).^a^",
        headers=["Method or study", "Year", "Input modality", "Hardest split", "Multi-seed", "Non-GNN ctrl", "XAI eval.", "Ext. EHR/FAERS"],
        rows=LITERATURE_ROWS,
        col_widths=[1.40, 0.42, 0.96, 1.18, 0.70, 0.70, 0.68, 0.76],
        font_size=8.5,
        bold_last_row=True,
        footnote="^a^Direct leaderboard values are not comparable across differing label spaces and splits; columns compare evaluation rigor. Full bibliographic details appear in the main manuscript's References section. Ctrl: control; Del.: deletion fidelity; EHR: electronic health record; Eval.: evaluation; Ext.: external; FAERS: US Food and Drug Administration Adverse Event Reporting System; GNN: graph neural network; H2H: head-to-head; KG: knowledge graph; PPI: protein-protein interaction; Qual.: qualitative only; SMARTS: SMILES Arbitrary Target Specification; SMILES: Simplified Molecular-Input Line-Entry System; XAI: explainable artificial intelligence.",
    )

    cyp_rows = [
        [enzyme, motif, smarts.replace("*", r"\*")]
        for enzyme, motif, smarts in cyp_panel(REPO_ROOT)
    ]
    _add_clean_table(
        doc,
        caption="Table S2. The 10 author-curated cytochrome P450 (CYP450) structural alert patterns scored on the biochemical-alignment explainability axis, parsed verbatim from src/explain.py.^a^",
        headers=["Target isoform", "Structural motif", "SMARTS pattern"],
        rows=cyp_rows,
        col_widths=[1.10, 1.75, 3.95],
        font_size=10.0,
        footnote="^a^Patterns are matched against both molecules of a pair and are read as inhibitor-side metabolic liability motifs rather than substrate-side predictions. The panel is author-curated for this prototype: it encodes textbook reactive or inhibitory motifs for the named isoform, no pattern carries a per-motif literature citation, and no pattern was fitted to training data. Enrichment of top-5 attributed atoms against this panel is reported in Table 4 and stratified by interaction mechanism in Results. CYP450: cytochrome P450; SMARTS: SMILES Arbitrary Target Specification.",
        page_break_before=True,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    return out_path


if __name__ == "__main__":
    p = build_supplementary_tables()
    print(f"Wrote {p}")
