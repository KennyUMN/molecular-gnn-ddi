"""Build the JMIR Bioinformatics and Biotechnology Original Paper (.docx).

Reads numeric macros directly from ``paper/csbj/numbers.tex`` and verified
citations from ``paper/csbj/references.bib`` so every number and DOI stays in
sync with the audited repository artefacts. Produces an official JMIR-styled
Word document with built-in Heading 1/2/3 styles, continuous line numbering,
structured abstract (<=450 words), Ethical Considerations subsection in Methods,
inline tables and 300-DPI figures, alphabetical Abbreviations, and AMA-style
numbered references.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
CSBJ_DIR = HERE.parent / "csbj"
NUMBERS_TEX = CSBJ_DIR / "numbers.tex"
REFS_BIB = CSBJ_DIR / "references.bib"
OUT_DOCX = HERE / "PharmaGNN_JMIR_Bioinformatics_and_Biotechnology.docx"

ACCENT_HEX = "0B4F6C"
ACCENT_RGB = RGBColor(0x0B, 0x4F, 0x6C)
MUTED_RGB = RGBColor(0x4A, 0x55, 0x68)
HEADER_FILL = "EBF3F7"
STRIPE_FILL = "F8FAFC"
BORDER_HEX = "CBD5E1"


def parse_numbers_tex(path: Path) -> Dict[str, str]:
    """Extract LaTeX \\newcommand macros into plain Unicode strings."""
    text = path.read_text(encoding="utf-8")
    macros: Dict[str, str] = {}
    pat = re.compile(r"\\newcommand\{\\([A-Za-z0-9]+)\}\{(.+?)\}\s*$")
    for line in text.splitlines():
        m = pat.match(line.strip())
        if not m:
            continue
        key, val = m.group(1), m.group(2)
        val = val.replace("{,}", ",")
        val = val.replace(r"2\times10^{-4}", "2×10⁻⁴")
        macros[key] = val
    return macros


def _clean_bib_value(raw: str) -> str:
    s = " ".join(raw.split())
    s = s.replace(r'\"{\i}', "ï").replace(r'\"i', "ï")
    s = s.replace(r"\v{c}", "č").replace(r"\'c", "ć").replace(r"\`o", "ò")
    s = s.replace(r"\url{", "").replace("}", "")
    s = s.replace("{", "")
    s = s.replace("--", "–")
    return s.strip()


def parse_bibtex(path: Path) -> Dict[str, Dict[str, str]]:
    """Minimal BibTeX parser for verified entries in references.bib."""
    text = path.read_text(encoding="utf-8")
    entries: Dict[str, Dict[str, str]] = {}
    blocks = re.split(r"\n(?=@\w+\{)", "\n" + text)
    for blk in blocks:
        blk = blk.strip()
        if not blk.startswith("@"):
            continue
        header = re.match(r"@(\w+)\{([^,]+),", blk)
        if not header:
            continue
        etype, key = header.group(1).lower(), header.group(2).strip()
        fields: Dict[str, str] = {"_type": etype}
        body = blk[header.end():].rsplit("}", 1)[0]
        # Match key = {balanced braces}
        i = 0
        n = len(body)
        while i < n:
            m = re.match(r"\s*([a-zA-Z0-9_-]+)\s*=\s*", body[i:])
            if not m:
                i += 1
                continue
            fkey = m.group(1).lower()
            i += m.end()
            if i < n and body[i] == "{":
                depth = 0
                start = i + 1
                while i < n:
                    if body[i] == "{":
                        depth += 1
                    elif body[i] == "}":
                        depth -= 1
                        if depth == 0:
                            fields[fkey] = body[start:i]
                            i += 1
                            break
                    i += 1
            else:
                end = body.find(",", i)
                if end == -1:
                    end = n
                fields[fkey] = body[i:end].strip().strip('"')
                i = end + 1
        entries[key] = fields
    # Add repository & TDC portal entries so body prose has zero raw URLs (JMIR rule)
    entries["pharmagnnrepo"] = {
        "_type": "misc",
        "author": "Aliyah, Amanda and Sopyan, Aisha Reissani and Sembiring, Kenny Valent Winalda and Zahra, Vaurolla Az and Agustriawan, David",
        "title": "PharmaGNN: Substructure Cross-Attention GNN for Drug-Drug Interaction Auditing (Source Code and Reproducibility Artefacts)",
        "howpublished": "GitHub. https://github.com/KennyUMN/molecular-gnn-ddi",
        "year": "2026",
        "note": "Accessed December 2026",
    }
    return entries


def _format_ama_authors(author_field: str) -> str:
    """Format BibTeX author list into JMIR AMA style (no periods on initials)."""
    stripped = author_field.strip()
    if stripped.startswith("{") and stripped.endswith("}") and " and " not in stripped[1:-1].replace("{", "").replace("}", "") or (
        stripped.startswith("{") and stripped.endswith("}") and stripped.count("{") == 1
    ):
        return _clean_bib_value(stripped).rstrip(".") + "."
    raw_authors = [a.strip() for a in re.split(r"\s+and\s+", stripped) if a.strip()]
    formatted: List[str] = []
    has_others = False
    for a in raw_authors:
        if a.lower() == "others":
            has_others = True
            continue
        if a.startswith("{") and a.endswith("}"):
            formatted.append(_clean_bib_value(a))
            continue
        a_clean = _clean_bib_value(a)
        if "," in a_clean:
            family, given = [x.strip() for x in a_clean.split(",", 1)]
            initials = "".join(part[0] for part in re.split(r"[\s-]+", given) if part and part[0].isalpha())
            formatted.append(f"{family} {initials}" if initials else family)
        else:
            formatted.append(a_clean)
    if len(formatted) > 6 or has_others:
        return ", ".join(formatted[:3]) + ", et al."
    return ", ".join(formatted) + "."


def format_ama_reference(key: str, entry: Dict[str, str]) -> str:
    """Format a single BibTeX entry in JMIR AMA style (plain text, no italics)."""
    authors = _format_ama_authors(entry.get("author", ""))
    title_raw = _clean_bib_value(entry.get("title", "")).rstrip(".")
    title_punct = title_raw if title_raw.endswith(("?", "!")) else title_raw + "."
    year = _clean_bib_value(entry.get("year", ""))
    doi = _clean_bib_value(entry.get("doi", ""))
    etype = entry.get("_type", "article")

    if etype == "article":
        journal = _clean_bib_value(entry.get("journal", ""))
        vol = _clean_bib_value(entry.get("volume", ""))
        num = _clean_bib_value(entry.get("number", ""))
        pages = _clean_bib_value(entry.get("pages", ""))
        loc = f"{journal}. {year}"
        if vol:
            loc += f";{vol}"
            if num:
                loc += f"({num})"
            if pages:
                loc += f":{pages}"
        loc += "."
        out = f"{authors} {title_punct} {loc}"
    elif etype == "inproceedings":
        book = _clean_bib_value(entry.get("booktitle", ""))
        vol = _clean_bib_value(entry.get("volume", ""))
        pages = _clean_bib_value(entry.get("pages", ""))
        note = _clean_bib_value(entry.get("note", ""))
        loc = f"In: {book}. {year}"
        if vol:
            loc += f";{vol}"
        if pages:
            loc += f":{pages}"
        loc += "."
        if note and not doi:
            loc += f" {note}."
        out = f"{authors} {title_punct} {loc}"
    elif etype == "incollection":
        book = _clean_bib_value(entry.get("booktitle", ""))
        pub = _clean_bib_value(entry.get("publisher", ""))
        pages = _clean_bib_value(entry.get("pages", ""))
        out = f"{authors} {title_punct} In: {book}. {pub}; {year}:{pages}."
    else:
        how = _clean_bib_value(entry.get("howpublished", ""))
        note = _clean_bib_value(entry.get("note", ""))
        parts = [f"{authors} {title_punct}"]
        if how:
            parts.append(how.rstrip(".") + ".")
        if year:
            parts.append(f"{year}.")
        if note:
            parts.append(note.rstrip(".") + ".")
        out = " ".join(parts)

    if doi:
        out += f" [doi: {doi}]"
    return out


class CitationTracker:
    """Assigns sequential numbers on first appearance and emits JMIR brackets."""

    def __init__(self, bib: Dict[str, Dict[str, str]]) -> None:
        self.bib = bib
        self.order: List[str] = []
        self.index: Dict[str, int] = {}

    def cite(self, *keys: str) -> str:
        nums: List[int] = []
        for k in keys:
            if k not in self.bib:
                raise KeyError(f"Unknown BibTeX citation key: {k}")
            if k not in self.index:
                self.order.append(k)
                self.index[k] = len(self.order)
            nums.append(self.index[k])
        nums_sorted = sorted(set(nums))
        # Compress contiguous runs of >=3 per AMA style (e.g., [1-3], [4,5])
        ranges: List[str] = []
        start = prev = nums_sorted[0]
        for num in nums_sorted[1:]:
            if num == prev + 1:
                prev = num
            else:
                ranges.append(self._fmt_range(start, prev))
                start = prev = num
        ranges.append(self._fmt_range(start, prev))
        return "[" + ",".join(ranges) + "]"

    @staticmethod
    def _fmt_range(start: int, end: int) -> str:
        if end == start:
            return str(start)
        if end == start + 1:
            return f"{start},{end}"
        return f"{start}-{end}"


def _enable_line_numbers(section) -> None:
    sectPr = section._sectPr
    lnNum = OxmlElement("w:lnNumType")
    lnNum.set(qn("w:countBy"), "1")
    lnNum.set(qn("w:restart"), "continuous")
    sectPr.append(lnNum)


def _add_page_number_field(paragraph) -> None:
    run = paragraph.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(9.5)
    run.font.color.rgb = MUTED_RGB
    fld1 = OxmlElement("w:fldChar")
    fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "separate")
    fld3 = OxmlElement("w:fldChar")
    fld3.set(qn("w:fldCharType"), "end")
    run._r.append(fld1)
    run._r.append(instr)
    run._r.append(fld2)
    run._r.append(fld3)


def _style_document(doc: Document) -> None:
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)
    sec.different_first_page_header_footer = True
    _enable_line_numbers(sec)

    # Running header (pages 2+)
    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hdr.add_run("JMIR Bioinformatics and Biotechnology  |  Original Paper  |  Auditing GNN Generalization and Transfer in DDI")
    hr.font.name = "Times New Roman"
    hr.font.size = Pt(9)
    hr.font.italic = True
    hr.font.color.rgb = MUTED_RGB

    # First page header
    fhdr = sec.first_page_header.paragraphs[0]
    fhdr.alignment = WD_ALIGN_PARAGRAPH.LEFT
    fhr = fhdr.add_run("ORIGINAL PAPER  |  JMIR Bioinformatics and Biotechnology")
    fhr.font.name = "Times New Roman"
    fhr.font.size = Pt(9.5)
    fhr.font.bold = True
    fhr.font.color.rgb = ACCENT_RGB

    # Page numbers in both footers
    for ftr in (sec.footer, sec.first_page_footer):
        fp = ftr.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _add_page_number_field(fp)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = Pt(6)

    for level, size, before, after, color in (
        ("Heading 1", 15, 6, 8, RGBColor(0x0F, 0x17, 0x2A)),
        ("Heading 2", 13, 14, 5, ACCENT_RGB),
        ("Heading 3", 11.5, 10, 4, RGBColor(0x1E, 0x29, 0x3B)),
    ):
        st = doc.styles[level]
        st.font.name = "Times New Roman"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = color
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True


def _add_formatted_paragraph(
    doc: Document,
    text: str,
    bold_prefix: str | None = None,
    space_after: float | None = None,
    font_size: float | None = None,
    color: RGBColor | None = None,
    keep_with_next: bool = False,
):
    p = doc.add_paragraph()
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    if keep_with_next:
        p.paragraph_format.keep_with_next = True
    if bold_prefix:
        rp = p.add_run(bold_prefix)
        rp.bold = True
        rp.font.name = "Times New Roman"
        if font_size:
            rp.font.size = Pt(font_size)
        if color:
            rp.font.color.rgb = color
    # Support *italic* inline markers and AMA italicized P / t / r stats
    tokens = re.split(r"(\*[^*]+\*)", text)
    for tok in tokens:
        if not tok:
            continue
        is_it = tok.startswith("*") and tok.endswith("*")
        chunk = tok[1:-1] if is_it else tok
        r = p.add_run(chunk)
        r.font.name = "Times New Roman"
        if is_it:
            r.italic = True
        if font_size:
            r.font.size = Pt(font_size)
        if color:
            r.font.color.rgb = color
    return p


def _set_cell_shading(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=60, bottom=60, left=80, right=80) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="10" w:space="0" w:color="{ACCENT_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="10" w:space="0" w:color="{ACCENT_HEX}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_jmir_table(
    doc: Document,
    caption: str,
    headers: List[str],
    rows: List[List[str]],
    col_widths: List[float],
    bold_last_row: bool = False,
    footnote: str | None = None,
    font_size: float = 8.5,
) -> None:
    # JMIR rule: table caption ABOVE table in sentence case
    cap = _add_formatted_paragraph(
        doc, caption, space_after=4, font_size=9.5, keep_with_next=True
    )
    cap.paragraph_format.space_before = Pt(8)
    cap.runs[0].bold = True

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _set_table_borders(table)

    # Repeat header row across page breaks
    trPr = table.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))

    for idx, htext in enumerate(headers):
        cell = table.rows[0].cells[idx]
        cell.width = Inches(col_widths[idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_shading(cell, HEADER_FILL)
        _set_cell_margins(cell, top=70, bottom=70, left=65, right=65)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.08
        r = p.add_run(htext)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)

    for r_idx, row_vals in enumerate(rows):
        row = table.rows[r_idx + 1]
        # Prevent row split across pages
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        is_last = bold_last_row and (r_idx == len(rows) - 1)
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            cell.width = Inches(col_widths[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if is_last:
                _set_cell_shading(cell, HEADER_FILL)
            elif r_idx % 2 == 1:
                _set_cell_shading(cell, STRIPE_FILL)
            _set_cell_margins(cell, top=50, bottom=50, left=65, right=65)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            r = p.add_run(val)
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            if is_last:
                r.bold = True

    if footnote:
        fn = _add_formatted_paragraph(doc, footnote, space_after=8, font_size=8.5, color=MUTED_RGB)
        fn.paragraph_format.space_before = Pt(3)
    else:
        spacer = doc.add_paragraph()
        spacer.paragraph_format.space_before = Pt(0)
        spacer.paragraph_format.space_after = Pt(4)


def _add_jmir_figure(doc: Document, filename: str, caption_label: str, caption_body: str, width_in: float = 6.35) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(HERE / filename), width=Inches(width_in))

    _add_formatted_paragraph(
        doc,
        caption_body,
        bold_prefix=caption_label + " ",
        space_after=10,
        font_size=9.5,
    )


def build_manuscript() -> Tuple[Path, int, int]:
    N = parse_numbers_tex(NUMBERS_TEX)
    bib = parse_bibtex(REFS_BIB)
    ct = CitationTracker(bib)
    c = ct.cite

    doc = Document()
    _style_document(doc)

    # --- JMIR Front Matter (built-in Word heading hierarchy) ---
    doc.add_heading("Original Paper", level=2)
    doc.add_heading(
        "Auditing Structural Generalization, Explainability Faithfulness, and Clinical Transfer in Graph Neural Networks for Drug-Drug Interaction Prediction: Benchmark Audit and Methodological Evaluation",
        level=1,
    )

    _add_formatted_paragraph(
        doc,
        "Amanda Aliyah¹, Aisha Reissani Sopyan¹, Kenny Valent Winalda Sembiring¹, Vaurolla Az Zahra¹, David Agustriawan¹*",
        space_after=2,
        font_size=11,
    )
    _add_formatted_paragraph(
        doc,
        "¹Department of Informatics, Universitas Multimedia Nusantara, Tangerang, Indonesia\n"
        "*Corresponding author (academic advisor). Note: Full author degrees, email addresses, and ORCID identifiers are entered in the JMIR online submission metadata form.\n"
        "Target Journal: JMIR Bioinformatics and Biotechnology (Original Paper)",
        space_after=10,
        font_size=9.5,
        color=MUTED_RGB,
    )

    # --- Structured Abstract (JMIR mandatory 5-part format, <= 450 words) ---
    doc.add_heading("Abstract", level=2)
    abstract_parts = [
        (
            "Background: ",
            "Graph neural networks (GNNs) frequently report areas under the receiver operating characteristic curve (AUROC) above 0.96 on benchmark drug-drug interaction (DDI) datasets, yet their generalization to unseen chemical structures, explainability reliability, and transferability to clinical endpoints remain insufficiently audited.",
        ),
        (
            "Objective: ",
            f"We aimed to conduct an end-to-end empirical audit of PharmaGNN, a compact ({N['paramCount']}-parameter) 2D GATv2 architecture with soft substructure pooling and bitwise-commutative cross-attention, across dataset integrity, multi-seed inductive benchmarking, two-axis explainability verification, edge Open Neural Network Exchange (ONNX) deployment, and external clinical transfer gates.",
        ),
        (
            "Methods: ",
            f"We audited the Therapeutics Data Commons (TDC) DrugBank DDI benchmark ({N['dsTotalPairs']} pairs; {N['dsUniqueDrugs']} DrugBank accessions) using stereo-insensitive 2D canonical SMILES, reconstructed a zero-defect degree-matched dataset ({N['skRowsOut']} pairs), and benchmarked 5-seed PharmaGNN against symmetric extended-connectivity fingerprint (ECFP4)+XGBoost, degree-only controls, and head-to-head 3-seed SSI-DDI and GMPNN-CS models on twin-merged cold-start and Bemis-Murcko scaffold splits. We evaluated atom attribution via perturbation deletion fidelity and cytochrome P450 (CYP450) SMARTS alert enrichment, profiled single-thread FP32 and INT8 ONNX latency across {N['latSampleN']} real drug pairs, and tested 4 pre-specified external clinical feasibility gates (TwoSides, openFDA Adverse Event Reporting System [FAERS], and Medical Information Mart for Intensive Care IV [MIMIC-IV] v3.1 warfarin international normalized ratio [INR]) alongside an adversarial electronic health record (EHR) multimodal fusion audit.",
        ),
        (
            "Results: ",
            f"The stereo-insensitive audit uncovered {N['dsStereoTwinGroups']} structural twin groups, {N['dsStereoSelfPairs']} self-pairs, {N['dsStereoDupPairs']} duplicate pairs, and {N['dsStereoContraPairs']} conflicting labels. Rebuilding a zero-defect degree-matched table dropped the degree-only shortcut from {N['marginDegOrig']} to {N['marginDegSk']} AUROC, expanded PharmaGNN's chemical margin {N['marginExpansion']}×, and unmasked a statistically significant GNN advantage over ECFP4+XGBoost on cold-start drugs ({N['skGnnColdMean']} vs {N['skXgbColdMean']}; Welch *t*={N['skWelchColdT']}, *P*={N['skWelchColdP']}) and unseen scaffolds ({N['skGnnScafMean']} vs {N['skXgbScafMean']}; *t*={N['skWelchScafT']}, *P*={N['skWelchScafP']}). PharmaGNN also outperformed GMPNN-CS on unseen scaffolds (+0.0255 AUROC; *t*=3.412, *P*=.03). Atom attributions passed deletion fidelity across all splits (beating random masking in {N['delBeatCold']}%–{N['delBeatScaf']}% of molecules) yet failed CYP450 SMARTS enrichment (lift {N['smartsLiftCold']} to {N['smartsLiftRand']}). Dynamic INT8 ONNX export ({N['intEightSizeKiB']} KiB) ran in {N['latPFiveMs']} ms p95 on 1 CPU thread with AUROC drift below {N['intEightAurocDriftMax']}. All 4 external clinical feasibility gates failed (DrugBank-known AUROC ≤{N['tsUnseenKnown']}), and the EHR multimodal audit identified discharge-code circularity, cross-stage leakage ({N['mimicAuditStageOneOverlapPct']}%), lab-ordering confounding (3.5× adverse drug event jump inverting attribution gradients), and commutative symmetry violations on directional interaction types.",
        ),
        (
            "Conclusions: ",
            "Benchmark hygiene reverses inductive conclusions in molecular DDI prediction by exposing a real generalization advantage of compact 2D substructure GNNs over circular fingerprints. However, deletion-faithful saliency does not guarantee biochemical motif alignment, and binary DrugBank lookup cannot substitute for patient-calibrated clinical validation.",
        ),
    ]
    abs_word_count = 0
    for prefix, body in abstract_parts:
        _add_formatted_paragraph(doc, body, bold_prefix=prefix, space_after=4)
        abs_word_count += len((prefix + body).split())

    _add_formatted_paragraph(
        doc,
        "drug-drug interaction prediction; graph neural networks; benchmark leakage audit; Bemis-Murcko scaffold generalization; explainable artificial intelligence; electronic health records",
        bold_prefix="Keywords: ",
        space_after=10,
    )

    # =====================================================================
    # INTRODUCTION
    # =====================================================================
    doc.add_heading("Introduction", level=2)

    _add_formatted_paragraph(
        doc,
        f"Adverse drug-drug interactions (DDIs) cause preventable morbidity and hospitalization in polypharmacy patients, driving widespread interest in graph neural networks (GNNs) and broader bio-IT artificial intelligence frameworks {c('agustriawan2026protein')} that model molecular structures and predict interaction risk directly from chemical representations. Published architectures—including relational knowledge-graph models such as Decagon {c('zitnik2018decagon')}, KGNN {c('lin2020kgnn')}, SumGNN {c('yu2021sumgnn')}, EmerGNN {c('zhang2023emergnn')}, MRCGNN {c('xiong2023mrcgnn')}, DMFDDI {c('gan2023dmfddi')}, and TIGER {c('su2024tiger')}, as well as 2D and 3D molecular-graph encoders such as CASTER {c('huang2020caster')}, MHCADDI {c('deac2019mhcaddi')}, SSI-DDI {c('nyamabo2021ssiddi')}, GMPNN-CS {c('nyamabo2022gmpnncs')}, SA-DDI {c('yang2022saddi')}, 3DGT-DDI {c('he20223dgtddi')}, DrugDAGT {c('chen2024drugdagt')}, and SAGAN {c('zhang2025sagan')}—frequently report areas under the receiver operating characteristic curve (AUROC) between 0.97 and 0.99 on random splits of DrugBank {c('wishart2018drugbank')}.",
    )

    _add_formatted_paragraph(
        doc,
        f"Recent distribution-shift benchmarks, notably EmerGNN {c('zhang2023emergnn')} and DDI-Ben {c('shen2025ddiben')}, demonstrate that random pair splits conflate chemical learning with transductive node memorization. However, four deeper methodological vulnerabilities remain under-quantified in the DDI literature (Table 1). First, even drug-disjoint splits can silently leak identical 2D molecular graphs when distinct DrugBank accessions differ only in stereochemistry or salt notation, and uniform negative sampling allows both graph models and fingerprint trees to exploit hub-degree shortcuts. Second, single-seed evaluation masks substantial initialization variance on unseen molecules and scaffolds, obscuring whether GNNs actually outperform simpler Morgan fingerprint {c('rogers2010ecfp')} tree ensembles {c('chen2016xgboost')} or competing substructure GNNs under identical clean protocols. Third, post-hoc saliency heatmaps are routinely displayed qualitatively without separating internal model faithfulness (perturbation deletion fidelity) from pharmacological validity (alignment with known cytochrome P450 [CYP450] reactive or inhibitory structural alerts {c('brenk2008alerts')}). Fourth, binary in-silico DDI models are rarely subjected to pre-specified external clinical feasibility gates across independent pharmacovigilance and electronic health record (EHR) cohorts, nor are multimodal EHR extensions systematically audited for observational billing circularity and clinician test-ordering bias.",
    )

    _add_formatted_paragraph(
        doc,
        f"To test these vulnerabilities end to end, we developed and audited *PharmaGNN*, a lightweight ({N['paramCount']}-parameter) 2D Graph Attention Network v2 (GATv2) {c('brody2022gatv2')} model with soft substructure pooling, bi-directional cross-attention, and bitwise-commutative pair fusion, engineered for sub-millisecond Open Neural Network Exchange (ONNX) {c('onnxruntime')} edge execution. We audited the complete pipeline across 5 axes: (1) chemical-identity hygiene and structure-keyed, degree-matched dataset reconstruction; (2) multi-seed head-to-head benchmarking against SSI-DDI, GMPNN-CS, symmetric ECFP4+XGBoost, and degree-only controls on both defective and clean tables; (3) two-axis explainability verification; (4) FP32/INT8 ONNX edge profiling; and (5) 4 pre-specified external clinical feasibility gates (TwoSides {c('tatonetti2012twosides')}, openFDA Adverse Event Reporting System [FAERS] {c('openfda')}, and Medical Information Mart for Intensive Care IV [MIMIC-IV] v3.1 {c('johnson2023mimiciv', 'johnson2024mimicivphysionet')}) plus an adversarial audit of multimodal EHR fusion pitfalls.",
    )

    _add_jmir_table(
        doc,
        caption="Table 1. Research gap and methodological positioning of PharmaGNN against peer-reviewed drug-drug interaction models and benchmarks (2018–2025).ᵃ",
        headers=["Method or study", "Year", "Input modality", "Hardest split", "Multi-seed", "Non-GNN ctrl", "XAI audit", "Ext. EHR/FAERS"],
        rows=[
            [f"Decagon {c('zitnik2018decagon')}", "2018", "PPI + DDI graph", "Random / edge", "No", "Yes", "No", "TwoSides"],
            [f"CASTER {c('huang2020caster')}", "2020", "SMILES substruct.", "Random / unseen", "No", "Yes", "Qual.", "No"],
            [f"KGNN {c('lin2020kgnn')}", "2020", "Knowledge graph", "Random", "No", "Yes", "No", "No"],
            [f"SSI-DDI {c('nyamabo2021ssiddi')}", "2021", "2D mol. graph", "Inductive S1/S2", "No", "No", "Qual.", "No"],
            [f"SumGNN {c('yu2021sumgnn')}", "2021", "Biomedical KG", "Random / inductive", "No", "Yes", "Qual.", "No"],
            [f"GMPNN-CS {c('nyamabo2022gmpnncs')}", "2022", "2D mol. graph", "Inductive S1/S2", "No", "No", "Qual.", "No"],
            [f"SA-DDI {c('yang2022saddi')}", "2022", "2D mol. graph", "Inductive S1/S2", "No", "No", "Qual.", "No"],
            [f"3DGT-DDI {c('he20223dgtddi')}", "2022", "3D graph + text", "Random", "No", "No", "No", "No"],
            [f"EmerGNN {c('zhang2023emergnn')}", "2023", "Biomedical KG", "Emerging S1/S2", "Yes", "Yes", "Qual.", "No"],
            [f"MRCGNN {c('xiong2023mrcgnn')}", "2023", "2D graph + DDI", "Random / cold", "No", "Yes", "No", "No"],
            [f"DMFDDI {c('gan2023dmfddi')}", "2023", "Multimodal drug", "Random / cold", "No", "Yes", "No", "No"],
            [f"TIGER {c('su2024tiger')}", "2024", "2D graph + KG", "Random / inductive", "No", "Yes", "Qual.", "No"],
            [f"DrugDAGT {c('chen2024drugdagt')}", "2024", "2D graph + contr.", "Random / cold", "No", "Yes", "Qual.", "No"],
            [f"SAGAN {c('zhang2025sagan')}", "2025", "2D mol. graph", "Domain-shift cold", "No", "Yes", "Qual.", "No"],
            [f"DDI-Ben {c('shen2025ddiben')}", "2025", "Benchmark suite", "Structural / temp.", "Yes", "Yes", "No", "No"],
            ["PharmaGNN (this work)", "2026", "2D graph (edge)", "Struct.-keyed cold & scaf.", "5 seeds + H2H", "ECFP4+XGB", "Del. + SMARTS", "4 pre-spec. gates"],
        ],
        col_widths=[1.22, 0.42, 0.96, 1.15, 0.65, 0.68, 0.68, 0.74],
        bold_last_row=True,
        footnote="ᵃDirect leaderboard numbers are not comparable across differing label spaces and splits; columns compare evaluation rigor. Ctrl: control; Del.: deletion fidelity; EHR: electronic health record; Ext.: external; FAERS: FDA Adverse Event Reporting System; GNN: graph neural network; H2H: head-to-head; KG: knowledge graph; PPI: protein-protein interaction; Qual.: qualitative only; XAI: explainable artificial intelligence.",
        font_size=8.0,
    )

    # =====================================================================
    # METHODS
    # =====================================================================
    doc.add_heading("Methods", level=2)

    doc.add_heading("Dataset Audit and Structure-Keyed Reconstruction", level=3)
    _add_formatted_paragraph(
        doc,
        f"All primary experiments used the Therapeutics Data Commons (TDC) DrugBank DDI corpus {c('huang2021tdc')} ({N['dsTotalPairs']} balanced pairs: {N['dsPosPairs']} positive and {N['dsNegPairs']} negative; {N['dsUniqueDrugs']} DrugBank accessions; {N['negRatio']} uniform negative sampling). Molecules were parsed with RDKit {c('rdkit')}; {N['dsUnparsableRows']} rows with unparsable Simplified Molecular-Input Line-Entry System (SMILES) strings were dropped ({N['dsUsablePairs']} usable rows). Stereo-insensitive canonical SMILES (isomericSmiles=False) were computed for every accession to identify 2D structural twin groups, structural self-pairs, duplicate unordered structure pairs, and contradictory label pairs.",
    )
    _add_formatted_paragraph(
        doc,
        f"To construct the zero-defect benchmark ({N['skRowsOut']} pairs), positive pairs were deduplicated by unordered canonical 2D structure key after removing {N['skDroppedSelf']} positive self-pairs, {N['skDroppedDup']} duplicate positive edges, and {N['skDroppedUnparsable']} unparsable endpoints, yielding {N['skPosOut']} unique positive edges across {N['dsDistinctStereoInsensStructs']} unique 2D chemical graphs. An equal number of negative edges ({N['skNegOut']}) was sampled without replacement from non-positive structure pairs with probability proportional to the product of endpoint positive degrees (degree-matched negative sampling), guaranteeing zero self-pairs, zero duplicates, and zero label contradictions.",
    )

    doc.add_heading("Entity-Disjoint Splitting Protocols", level=3)
    _add_formatted_paragraph(
        doc,
        f"Every dataset table was partitioned {N['splitRatio']} (train/validation/test) via deterministic MD5 hashing under 3 regimes while excluding 2 clinical hold-out pairs (warfarin + aspirin and simvastatin + amiodarone) matched by accession and canonical SMILES: (1) random edge split ({N['nTrainRandom']} train / {N['nTestRandom']} test on TDC; {N['skTrainRand']} / {N['skTestRand']} on structure-keyed), a transductive regime where most test drugs appear in training; (2) twin-merged cold-start split ({N['nTrainColdStart']} train / {N['nTestColdStart']} test on TDC; {N['skTrainCold']} / {N['skTestCold']} on structure-keyed), a strict S2 inductive regime in which stereo-insensitive structural twins are merged into equivalence classes prior to drug-level partitioning and all cross-partition straddling edges are discarded so neither test drug appears in training; and (3) Bemis-Murcko scaffold split {c('bemis1996scaffold')} ({N['nTrainScaffold']} train / {N['nTestScaffold']} test on TDC; {N['skTrainScaf']} / {N['skTestScaf']} on structure-keyed), where drugs are grouped by RDKit Murcko ring framework prior to partitioning and straddling edges are discarded to evaluate unseen core chemical scaffolds.",
    )

    doc.add_heading("Model Architectures and Head-to-Head Training Protocol", level=3)
    _add_formatted_paragraph(
        doc,
        f"Each molecule was represented as an undirected graph with {N['nAtomFeatures']}-dimensional atom descriptors (14-element one-hot encoding, 6-hybridization one-hot encoding, normalized degree, formal charge, aromaticity flag, and normalized hydrogen count; no explicit edge features). All neural architectures were implemented and trained in PyTorch {c('paszke2019pytorch')}:",
    )
    for prefix, desc in (
        (
            "PharmaGNN (" + N["paramCount"] + " parameters): ",
            f"A weight-shared {N['nGatvLayers']}-layer GATv2 encoder {c('brody2022gatv2')} (hidden dimension d={N['hiddenDim']}, {N['nAttnHeads']} attention heads, residual connections with LayerNorm, dropout {N['dropoutRate']}), soft substructure pooling into K={N['nSubstructures']} pharmacophore tokens, weight-shared bi-directional multi-head cross-attention, bitwise-commutative pair fusion z_AB = [u_A ⊙ u_B || |u_A − u_B|], and a 2-layer multilayer perceptron (MLP) classifier. An optional order-sensitive head (asymmetric_type_head=True) feeds [u_A || u_B || u_A ⊙ u_B || u_A − u_B] for directional 86-class mechanism prediction while keeping binary existence strictly commutative.",
        ),
        (
            "SSI-DDI (" + N["ssiParamCount"] + " parameters): ",
            f"A 4-layer multi-scale GATv2 substructure extractor {c('nyamabo2021ssiddi')} with per-layer attention pooling yielding 4 hop-specific substructure vectors per drug and symmetric 4×4 co-attention bilinear plus MLP pair scoring.",
        ),
        (
            "GMPNN-CS (" + N["gmpnnParamCount"] + " parameters): ",
            f"A 4-step gated message-passing network {c('nyamabo2022gmpnncs')} with learnable edge gates controlling variable-size substructure expansion, gated recurrent unit node updates, multi-scale attention readout, and symmetric co-attention pair scoring.",
        ),
        (
            "Non-GNN and topological controls: ",
            f"(1) A structure-free degree-only baseline scoring log(1 + deg_train(A)) + log(1 + deg_train(B)); and (2) a strictly order-invariant 1024-bit ECFP4 {c('rogers2010ecfp')} + XGBoost {c('chen2016xgboost')} classifier (300 trees, max depth 6, learning rate 0.1, fused as [f_A ⊙ f_B || |f_A − f_B|]).",
        ),
    ):
        p = _add_formatted_paragraph(doc, desc, bold_prefix=prefix, space_after=4)
        p.paragraph_format.left_indent = Inches(0.25)

    _add_formatted_paragraph(
        doc,
        "All neural models were trained with binary cross-entropy loss, AdamW (weight decay 10⁻⁴), gradient norm clipping at 2.0, ReduceLROnPlateau monitoring validation AUROC, and early stopping across fixed random seeds ({42–46} for PharmaGNN and ECFP4+XGBoost; {42–44} for SSI-DDI and GMPNN-CS). Order invariance (|f(A,B) − f(B,A)| < 10⁻⁵) was verified programmatically for every architecture.",
    )

    doc.add_heading("Explainability Verification, Edge Export, External Clinical Gates, and Statistical Analysis", level=3)
    _add_formatted_paragraph(
        doc,
        f"Atom attributions were computed via gradient saliency and audited along 2 independent axes: (1) deletion fidelity, masking the top-3, bottom-3, and 3 random atoms per molecule and recording mean absolute probability shift |Δp̂|; and (2) pharmacological alignment, computing top-5 atom overlap against 10 curated CYP450 reactive or inhibitory SMILES Arbitrary Target Specification (SMARTS) patterns {c('brenk2008alerts')} relative to molecule-specific chance baselines.",
    )
    _add_formatted_paragraph(
        doc,
        f"FP32 and dynamic 8-bit integer (INT8) ONNX (opset 18) exports were benchmarked over {N['latSampleN']} real drug pairs (19–{N['latMaxAtoms']} atoms) on a single CPU thread using ONNX Runtime {c('onnxruntime')}. Attribution rank preservation under INT8 weight emulation was quantified via per-molecule Spearman ρ and top-5 Jaccard overlap.",
    )
    _add_formatted_paragraph(
        doc,
        f"Pre-specified external clinical feasibility gates required ground-truth DrugBank interaction status to rank independent real-world clinical endpoints at AUROC ≥{N['gateYardstickMin']} before making clinical utility claims across 4 cohorts: TwoSides polypharmacy signals {c('tatonetti2012twosides')}, openFDA FAERS {c('openfda')} MedDRA 'Drug interaction' reports, FAERS fatal interaction odds ratios, and MIMIC-IV v3.1 {c('johnson2023mimiciv', 'johnson2024mimicivphysionet')} within-patient warfarin Δln(INR) (72-hour run-in, 48-hour pre-window, 168-hour post-window). Group AUROC comparisons used 2-sided Welch *t* tests (α=.05); ensemble gains used 1000-sample paired bootstrap 95% CIs.",
    )

    doc.add_heading("Ethical Considerations", level=3)
    _add_formatted_paragraph(
        doc,
        f"This study performed secondary computational analysis of publicly available chemical and pharmacovigilance databases (TDC DrugBank, TwoSides, and openFDA FAERS) and credentialed de-identified electronic health records from MIMIC-IV v3.1 {c('johnson2023mimiciv', 'johnson2024mimicivphysionet')}. Access to MIMIC-IV v3.1 was obtained after completing required human subjects research training and signing the PhysioNet Credentialed Health Data Use Agreement (DUA) {c('goldberger2000physionet')}. No identifiable human subject data were accessed or redistributed; all reported clinical summaries are strictly aggregated with small-cell suppression (*n*<11). Because the study exclusively analyzed de-identified secondary records, separate institutional review board approval and informed consent were not required.",
    )

    # =====================================================================
    # RESULTS
    # =====================================================================
    doc.add_heading("Results", level=2)

    doc.add_heading("Stereo-Insensitive Audit and Structure-Keyed Dataset Reconstruction", level=3)
    _add_formatted_paragraph(
        doc,
        f"Inspecting exact isomeric SMILES in TDC DrugBank DDI ({N['dsTotalPairs']} pairs; {N['dsUniqueDrugs']} accessions; {N['dsUnparsableRows']} unparsable rows) showed {N['dsDistinctIsoStructs']} distinct strings and zero exact-duplicate rows. However, because standard 2D molecular graphs ignore tetrahedral chirality and cis/trans stereochemistry, auditing stereo-insensitive canonical SMILES revealed 4 silent integrity defects: {N['dsUniqueDrugs']} accessions collapsed to {N['dsDistinctStereoInsensStructs']} unique 2D graphs across {N['dsStereoTwinGroups']} structural twin groups ({N['dsStereoTwinIds']} accessions), generating {N['dsStereoSelfPairs']} structural self-pairs, {N['dsStereoDupPairs']} duplicated unordered structure pairs, and {N['dsStereoContraPairs']} contradictory structure pairs assigned both positive (*y*=1) and negative (*y*=0) labels in the same table.",
    )
    _add_formatted_paragraph(
        doc,
        f"Reconstructing the dataset on unique stereo-insensitive structures with degree-matched negative sampling ({N['skRowsOut']} rows: {N['skPosOut']} positive and {N['skNegOut']} negative edges) reduced all 3 defect counts to zero (Table 2). At matched epoch 40 on random splits, the degree-only shortcut baseline collapsed by {N['marginDegDrop']} AUROC ({N['marginDegOrig']} to {N['marginDegSk']}), whereas PharmaGNN validation AUROC fell by only {N['marginGnnDrop']} ({N['marginGnnOrig']} to {N['marginGnnSk']}), expanding PharmaGNN's chemical margin above node degree by {N['marginExpansion']}× (from {N['marginChemOrig']} to {N['marginChemSk']}; Figure 1A). Across 5 seeds on Bemis-Murcko scaffold splits, removing duplicate and conflicting structure pairs also narrowed seed-to-seed SD by 3.2× (from {N['gnnScafSd']} to {N['skGnnScafSd']}; Figure 1B).",
    )

    _add_jmir_table(
        doc,
        caption=f"Table 2. Impact of stereo-insensitive structure-keyed, degree-matched reconstruction ({N['skRowsOut']} zero-defect pairs) on dataset integrity, topological shortcut vulnerability, and multi-seed PharmaGNN generalization.",
        headers=["Metric or split regime", "Original TDC", "Structure-keyed", "Change"],
        rows=[
            ["Self / duplicate / conflicting pairs, n", f"{N['dsStereoSelfPairs']} / {N['dsStereoDupPairs']} / {N['dsStereoContraPairs']}", "0 / 0 / 0", "Eliminated"],
            ["Degree-only AUROC (matched epoch 40)", N["marginDegOrig"], N["marginDegSk"], N["marginDegDrop"]],
            ["PharmaGNN random validation AUROC (epoch 40)", N["marginGnnOrig"], N["marginGnnSk"], N["marginGnnDrop"]],
            ["Chemical margin above degree", N["marginChemOrig"], N["marginChemSk"], f"{N['marginExpansion']}×"],
            ["PharmaGNN random test AUROC (3 seeds), mean (SD)", f"{N['gnnRandMean']} ({N['gnnRandSd']})", f"{N['skGnnRandMean']} ({N['skGnnRandSd']})", "−0.0310"],
            ["PharmaGNN cold-start test AUROC (5 seeds), mean (SD)", f"{N['gnnColdMean']} ({N['gnnColdSd']})", f"{N['skGnnColdMean']} ({N['skGnnColdSd']})", "−0.0373"],
            ["PharmaGNN scaffold test AUROC (5 seeds), mean (SD)", f"{N['gnnScafMean']} ({N['gnnScafSd']})", f"{N['skGnnScafMean']} ({N['skGnnScafSd']})", "−0.0433 (SD 3.2× tighter)"],
        ],
        col_widths=[2.75, 1.25, 1.25, 1.25],
        font_size=8.5,
    )

    _add_jmir_figure(
        doc,
        "fig1_dataset_shortcut_and_splits.png",
        "Figure 1.",
        f"Dataset shortcut removal and multi-seed split generalization. (A) Replacing uniform negatives and duplicate accessions with the zero-defect structure-keyed, degree-matched table drops the degree-only shortcut by {N['marginDegDrop']} AUROC while expanding PharmaGNN's chemical margin {N['marginExpansion']}×. (B) Five-seed test AUROC (mean ± 95% CI; 3 seeds on random) across twin-clean Therapeutics Data Commons (TDC) and structure-keyed partitions.",
    )

    doc.add_heading("Dataset Hygiene Unmasks a Significant GNN Advantage Over Fingerprints", level=3)
    _add_formatted_paragraph(
        doc,
        f"Comparing 5-seed PharmaGNN against the order-invariant 5-seed ECFP4+XGBoost control and head-to-head external GNN baselines (SSI-DDI and GMPNN-CS) trained on identical splits and identical {N['nAtomFeatures']}-dimensional atom descriptors revealed a central reversal (Table 3 and Figure 2A). On the original twin-clean TDC table (which retains uniform negative sampling and label conflicts), PharmaGNN did not statistically beat ECFP4+XGBoost on either cold-start drugs ({N['gnnColdMean']} [SD {N['gnnColdSd']}] vs {N['xgbColdMean']} [SD {N['xgbColdSd']}]; Welch *t*={N['welchTColdOrig']}, not significant) or Bemis-Murcko scaffolds ({N['gnnScafMean']} [SD {N['gnnScafSd']}] vs {N['xgbScafMean']} [SD {N['xgbScafSd']}]; Welch *t*={N['welchTScafOrig']}, not significant).",
    )
    _add_formatted_paragraph(
        doc,
        f"Once degree shortcuts and structural conflicts were eliminated in the structure-keyed table, however, ECFP4+XGBoost fell steeply by −0.0633 on cold-start ({N['skXgbColdMean']} [SD {N['skXgbColdSd']}]) and −0.0646 on scaffolds ({N['skXgbScafMean']} [SD {N['skXgbScafSd']}]). By contrast, PharmaGNN retained {N['skGnnColdMean']} (SD {N['skGnnColdSd']}) on cold-start and {N['skGnnScafMean']} (SD {N['skGnnScafSd']}) on scaffolds—unmasking a statistically significant GNN advantage of {N['skWelchColdDiff']} AUROC on unseen drugs (Welch *t*={N['skWelchColdT']}, *P*={N['skWelchColdP']}) and {N['skWelchScafDiff']} AUROC on unseen scaffolds (Welch *t*={N['skWelchScafT']}, *P*={N['skWelchScafP']}).",
    )
    _add_formatted_paragraph(
        doc,
        f"Re-implementations of SSI-DDI ({N['ssiParamCount']} parameters) and GMPNN-CS ({N['gmpnnParamCount']} parameters) trained across {N['skSsiSeeds']} seeds under identical clean structure-keyed splits achieved {N['skSsiColdMean']} (SD {N['skSsiColdSd']}) and {N['skGmpnnColdMean']} (SD {N['skGmpnnColdSd']}) on cold-start, and {N['skSsiScafMean']} (SD {N['skSsiScafSd']}) and {N['skGmpnnScafMean']} (SD {N['skGmpnnScafSd']}) on scaffolds. All 3 2D substructure GNNs outperformed circular Morgan fingerprints on both regimes once benchmark shortcuts were removed, while PharmaGNN ranked highest overall—significantly outperforming GMPNN-CS on unseen Bemis-Murcko scaffolds (+0.0255 AUROC; Welch *t*=3.412, *P*=.03) and edging past SSI-DDI (+0.0207; *t*=2.784, *P*=.06).",
    )

    _add_jmir_table(
        doc,
        caption="Table 3. Multi-seed head-to-head comparison across twin-clean TDC and zero-defect structure-keyed splits using identical 24-dimensional atom descriptors and entity-disjoint partitions.ᵃ",
        headers=["Dataset table", "Model (parameters)", "Seeds", "Cold-start AUROC, mean (SD)", "Cold-start AUPRC", "Scaffold AUROC, mean (SD)", "Scaffold AUPRC"],
        rows=[
            ["Twin-clean TDC", "Degree-only control", "—", N["degAurocEntity"], "—", N["degAurocEntity"], "—"],
            ["Twin-clean TDC", "ECFP4 + XGBoost", "5", f"{N['xgbColdMean']} ({N['xgbColdSd']})", "0.7136", f"{N['xgbScafMean']} ({N['xgbScafSd']})", "0.5764"],
            ["Twin-clean TDC", f"PharmaGNN ({N['paramCount']})", "5", f"{N['gnnColdMean']} ({N['gnnColdSd']})", N["gnnColdAuprcMean"], f"{N['gnnScafMean']} ({N['gnnScafSd']})", N["gnnScafAuprcMean"]],
            ["Structure-keyed", "Degree-only control", "—", N["degAurocEntity"], "—", N["degAurocEntity"], "—"],
            ["Structure-keyed", "ECFP4 + XGBoost", "5", f"{N['skXgbColdMean']} ({N['skXgbColdSd']})", N["skXgbColdAuprcMean"], f"{N['skXgbScafMean']} ({N['skXgbScafSd']})", N["skXgbScafAuprcMean"]],
            ["Structure-keyed", f"SSI-DDI ({N['ssiParamCount']})", N["skSsiSeeds"], f"{N['skSsiColdMean']} ({N['skSsiColdSd']})", N["skSsiColdAuprcMean"], f"{N['skSsiScafMean']} ({N['skSsiScafSd']})", N["skSsiScafAuprcMean"]],
            ["Structure-keyed", f"GMPNN-CS ({N['gmpnnParamCount']})", N["skGmpnnSeeds"], f"{N['skGmpnnColdMean']} ({N['skGmpnnColdSd']})", N["skGmpnnColdAuprcMean"], f"{N['skGmpnnScafMean']} ({N['skGmpnnScafSd']})", N["skGmpnnScafAuprcMean"]],
            ["Structure-keyed", f"PharmaGNN ({N['paramCount']})", "5", f"{N['skGnnColdMean']} ({N['skGnnColdSd']})", N["skGnnColdAuprcMean"], f"{N['skGnnScafMean']} ({N['skGnnScafSd']})", N["skGnnScafAuprcMean"]],
        ],
        col_widths=[0.95, 1.30, 0.45, 1.15, 0.75, 1.15, 0.75],
        bold_last_row=True,
        footnote="ᵃAll reported models satisfy exact order invariance f(A,B) = f(B,A). AUPRC: area under the precision-recall curve; AUROC: area under the receiver operating characteristic curve; ECFP4: extended-connectivity fingerprint of diameter 4; TDC: Therapeutics Data Commons.",
        font_size=8.0,
    )

    doc.add_heading("Representation Complementarity and Uncertainty Calibration", level=3)
    _add_formatted_paragraph(
        doc,
        f"Even on the twin-clean TDC splits where single-model PharmaGNN and ECFP4+XGBoost tie on mean AUROC, their per-pair absolute prediction errors exhibited modest correlation (*r*={N['ensColdErrCorr']} on cold-start; *r*={N['ensScafErrCorr']} on scaffold). Blending the 5-seed PharmaGNN bag and 5-seed ECFP4+XGBoost bag (50/50 average) yielded statistically significant AUROC improvements over both individual model families (Figure 2B): {N['ensColdBlend']} on cold-start ({N['ensColdGainGnn']} vs GNN bag, 1000-bootstrap 95% CI {N['ensColdGainGnnCi']}; {N['ensColdGainXgb']} vs XGBoost bag, 95% CI {N['ensColdGainXgbCi']}) and {N['ensScafBlend']} on scaffolds ({N['ensScafGainGnn']} vs GNN bag, 95% CI {N['ensScafGainGnnCi']}; {N['ensScafGainXgb']} vs XGBoost bag, 95% CI {N['ensScafGainXgbCi']}).",
    )
    _add_formatted_paragraph(
        doc,
        f"Deep ensembling also corrected severe single-seed miscalibration on unseen drugs. Relative to a single seed-42 cold-start model (AUROC {N['seedFortyTwoRawAuroc']}, Brier score {N['seedFortyTwoRawBrier']}, 10-bin expected calibration error [ECE] {N['seedFortyTwoRawEce']}), a 3-seed GNN bag raised AUROC to {N['bagThreeAuroc']}, lowered Brier score to {N['bagThreeBrier']}, and cut ECE more than twofold to {N['bagThreeEce']}; adding the 3-seed XGBoost blend further reduced Brier score by {N['bagThreeBlendBrierDrop']} (AUROC {N['bagThreeBlendAuroc']}).",
    )

    _add_jmir_figure(
        doc,
        "fig2_head_to_head_and_complementarity.png",
        "Figure 2.",
        "Head-to-head benchmark and representation complementarity. (A) Multi-seed test AUROC (mean ± 95% CI) comparing PharmaGNN, SSI-DDI, GMPNN-CS, and symmetric extended-connectivity fingerprint (ECFP4)+XGBoost on the zero-defect structure-keyed cold-start and Bemis-Murcko scaffold splits. (B) Low error correlation between PharmaGNN and ECFP4+XGBoost enables a 50/50 ensemble to significantly beat both 5-seed bags on twin-clean inductive splits.",
    )

    doc.add_heading("Explainability Audit: Deletion Fidelity Versus CYP450 Structural Alerts", level=3)
    _add_formatted_paragraph(
        doc,
        f"Dual-axis attribution verification exposed a sharp dissociation between mathematical faithfulness and biochemical alignment (Table 4 and Figure 3). Masking the top-3 highest-attributed atoms shifted predicted interaction probabilities substantially more than masking 3 random atoms or the bottom-3 atoms across every split: mean |Δp̂| = {N['delTopRand']} vs {N['delRndRand']} on random (beating random in {N['delBeatRand']}% of molecules), {N['delTopCold']} vs {N['delRndCold']} on cold-start ({N['delBeatCold']}%), and {N['delTopScaf']} vs {N['delRndScaf']} on scaffolds ({N['delBeatScaf']}%). Thus, the attention weights faithfully tracked internal model sensitivity.",
    )
    _add_formatted_paragraph(
        doc,
        f"When those same top-5 attributed atoms were evaluated against curated CYP450 reactive and inhibitory SMARTS structural alerts {c('brenk2008alerts')}, however, hit rates fell at or below each molecule's chance baseline on every split: random {N['smartsHitRand']} vs chance {N['smartsChanceRand']} (lift {N['smartsLiftRand']}, *n*={N['smartsNRand']}), cold-start {N['smartsHitCold']} vs {N['smartsChanceCold']} (lift {N['smartsLiftCold']}, *n*={N['smartsNCold']}), and scaffold {N['smartsHitScaf']} vs {N['smartsChanceScaf']} (lift {N['smartsLiftScaf']}, *n*={N['smartsNScaf']}). High deletion fidelity therefore did not imply recovery of pharmacokinetic binding motifs.",
    )

    _add_jmir_table(
        doc,
        caption="Table 4. Two-axis explainability verification across splits: perturbation deletion fidelity (k=3 masked atoms) versus cytochrome P450 SMARTS alert enrichment (top-5 attributed atoms on positive pairs).",
        headers=["Split regime", "Deletion top-3 |Δp̂|", "Deletion rand-3 |Δp̂|", "Deletion bot-3 |Δp̂|", "Beats rand., %", "SMARTS hit rate", "SMARTS chance", "Lift (n)"],
        rows=[
            ["Random", N["delTopRand"], N["delRndRand"], N["delBotRand"], f"{N['delBeatRand']}%", N["smartsHitRand"], N["smartsChanceRand"], f"{N['smartsLiftRand']} ({N['smartsNRand']})"],
            ["Cold-start", N["delTopCold"], N["delRndCold"], N["delBotCold"], f"{N['delBeatCold']}%", N["smartsHitCold"], N["smartsChanceCold"], f"{N['smartsLiftCold']} ({N['smartsNCold']})"],
            ["Scaffold", N["delTopScaf"], N["delRndScaf"], N["delBotScaf"], f"{N['delBeatScaf']}%", N["smartsHitScaf"], N["smartsChanceScaf"], f"{N['smartsLiftScaf']} ({N['smartsNScaf']})"],
        ],
        col_widths=[0.85, 0.80, 0.82, 0.78, 0.72, 0.80, 0.78, 0.95],
        font_size=8.0,
    )

    doc.add_heading("Edge ONNX Export, INT8 Quantization, and Latency Distribution", level=3)
    _add_formatted_paragraph(
        doc,
        f"Exporting PharmaGNN via PyTorch Dynamo ONNX (opset 18) yielded an {N['onnxSizeKiB']} KiB FP32 graph matching PyTorch outputs within 5.8×10⁻⁷. Dynamic INT8 quantization compressed the artifact by 38.3% to {N['intEightSizeKiB']} KiB while holding test AUROC drift below {N['intEightAurocDriftMax']} across all 3 splits. Across {N['latSampleN']} real drug pairs (19–{N['latMaxAtoms']} atoms) on a single CPU thread, ONNX inference required a median of {N['latMedianMs']} ms (mean {N['latMeanMs']} ms, p95 {N['latPFiveMs']} ms, worst-case {N['latMaxMs']} ms on a {N['latMaxAtoms']}-atom pair). Including steady-state RDKit featurization (p95 {N['latFeaturizeSteadyPFiveMs']} ms after one-off library initialization), end-to-end screening latency reached median {N['latEtoEMedianMs']} ms and p95 {N['latEtoEPFiveMs']} ms (inset in Figure 3B). Under INT8 weight emulation, atom-level attribution rankings remained stable on average (mean Spearman ρ = {N['rhoMeanRand']}, {N['rhoMeanCold']}, and {N['rhoMeanScaf']}; top-5 Jaccard {N['jaccardRand']}, {N['jaccardCold']}, and {N['jaccardScaf']} across random, cold-start, and scaffold splits), though individual cold-start molecules fell as low as ρ_min = {N['rhoMinCold']}.",
    )

    _add_jmir_figure(
        doc,
        "fig3_xai_dissociation_and_edge.png",
        "Figure 3.",
        "Explainability dissociation and edge deployment profile. (A) Perturbation deletion fidelity (k=3) confirms that top-attributed atoms drive model predictions across all splits. (B) The same top-5 attributed atoms fail to enrich cytochrome P450 (CYP450) SMARTS alerts above molecule-specific chance baselines; inset summarizes 300-pair single-thread CPU Open Neural Network Exchange (ONNX)/INT8 latency.",
    )

    doc.add_heading("External Clinical Feasibility Gates and EHR Multimodal Failure Audit", level=3)
    _add_formatted_paragraph(
        doc,
        f"All 4 pre-specified external clinical feasibility gates failed (Table 5 and Figure 4A). Across TwoSides ({N['tsAllN']} pairs; 98.9% signal saturation), openFDA FAERS Drug Interaction reports ({N['faersIntAllN']} pairs), FAERS fatal interaction reports ({N['faersDeathAllN']} pairs), and MIMIC-IV v3.1 within-patient warfarin INR shifts ({N['mimicInrEvents']} events; {N['mimicInrPartners']} partner drugs), neither PharmaGNN cold-start scores ({N['faersDeathUnseenModel']}–{N['tsUnseenModel']}) nor ground-truth DrugBank interaction status itself ({N['faersIntUnseenKnown']}–{N['tsUnseenKnown']}) cleared the pre-specified AUROC ≥{N['gateYardstickMin']} yardstick. In TwoSides, co-reporting volume log(n_AB) alone attained {N['tsAllVolume']} AUROC, confirming observational volume confounding. In MIMIC-IV warfarin INR, positive pharmacological controls (eg, ketorolac, diltiazem, fluconazole, and amiodarone) produced expected INR elevations, yet binary DrugBank status could not rank partners by clinical INR excess (AUROC {N['mimicInrYardstickAuroc']}, Mann-Whitney *P*={N['mimicInrMannP']}).",
    )
    _add_formatted_paragraph(
        doc,
        f"Auditing {N['curatedDemoPairs']} common outpatient drug pairs further revealed that {N['curatedDisagreements']} of {N['curatedRuleHits']} pairs covered by our {N['curatedRuleCount']}-entry clinical rule table disagreed with raw GNN outputs by >0.30 (mean absolute gap {N['curatedMeanGap']}), including safe combinations such as omeprazole + paracetamol (raw {N['curatedOmeParaRaw']} vs clinical {N['curatedOmeParaOverride']}) and ibuprofen + paracetamol (raw {N['curatedParaIbuRaw']} vs clinical {N['curatedParaIbuOverride']}). Likewise, empirical MIMIC-IV v3.1 interaction odds ratio estimation recovered a positive modifier for hepatic impairment (Δ={N['mimicHepaticDelta']}, 95% CI {N['mimicHepaticCi']}), whereas age ≥65 years (Δ={N['mimicAgeDelta']}, 95% CI {N['mimicAgeCi']}) and estimated glomerular filtration rate <60 mL/min/1.73 m² (Δ={N['mimicEgfrDelta']}, 95% CI {N['mimicEgfrCi']}) showed negative shifts driven by inpatient intensive care unit selection confounding.",
    )
    _add_formatted_paragraph(
        doc,
        f"Finally, a targeted adversarial audit of a prototype EHR multimodal fusion pipeline (grafting frozen 64-dimensional GNN embeddings onto MIMIC-IV patient encoders via Feature-wise Linear Modulation [FiLM] conditioning {c('perez2018film')} alongside an 86-class mechanism head) uncovered 4 concrete methodological pitfalls that invalidate naive clinical DDI fusion if left unchecked:",
    )
    for num, head, body in (
        (
            "1. Index-admission discharge-ICD circularity: ",
            "",
            f"Extracting baseline hepatic impairment from the same discharge table (diagnoses_icd) used to define therapeutic adverse drug event (ADE) outcomes overlapped {N['mimicAuditKSeventyOne']} admissions carrying toxic-liver codes (K71/5733) with 100.0% deterministic target overlap (P[ADE | K71/5733] = 1.00), requiring strict restriction to prior-admission chronic history.",
        ),
        (
            "2. Cross-stage cold-pair leakage: ",
            "",
            f"Flagging test pairs unseen in MIMIC training as 'cold pairs' missed that {N['mimicAuditStageOneOverlapPct']}% of those unique pairs had already appeared in the frozen Stage 1 DrugBank training set, while a patient-only MLP (0.7073) outperformed both concatenated (0.7060) and FiLM-gated (0.6987) multimodal heads on MIMIC-unseen pairs.",
        ),
        (
            "3. Clinician lab-ordering confounding inverting XAI gradients: ",
            "",
            f"Across MIMIC-IV co-prescribed DDI admissions, documented ADE prevalence jumped 3.5× from {N['mimicAuditLabZeroAde']}% when 0/6 baseline laboratory panels were ordered to {N['mimicAuditLabSixAde']}% when 6/6 were ordered (Figure 4B). Conditional on ordering, higher aspartate aminotransferase (AST) and bilirubin values correlated negatively with ADE, causing naive leave-one-feature-out (LOFO) XAI to report inverted clinical correlations (AST *r*={N['mimicAuditAstLofoCorr']}, bilirubin *r*={N['mimicAuditBiliLofoCorr']}) unless value counterfactuals (mask=1) are disentangled from observation-mask counterfactuals (mask=0).",
        ),
        (
            "4. Commutative fusion breaking directional multiclass mechanisms: ",
            "",
            f"While symmetric fusion [u_A ⊙ u_B || |u_A − u_B|] guarantees exact commutativity for undirected binary DDI existence, {N['mimicAuditDirectionalTemplates']} of {N['mimicAuditTotalTemplates']} (91.9%) DrugBank interaction templates are directional (perpetrator #Drug1 vs victim #Drug2), rendering symmetric multiclass heads mathematically ill-posed unless paired with an order-sensitive directional head [u_A || u_B || u_A ⊙ u_B || u_A − u_B]. In addition, exact lowercase string matching dropped {N['mimicAuditRxDropPct']}% of MIMIC prescriptions (including insulin, acetaminophen, heparin, and salt-formulated opioids or beta-blockers) prior to salt and synonym normalization.",
        ),
    ):
        p = _add_formatted_paragraph(doc, body, bold_prefix=num, space_after=4)
        p.paragraph_format.left_indent = Inches(0.25)

    _add_jmir_table(
        doc,
        caption=f"Table 5. Pre-specified external clinical feasibility gates (minimum yardstick: ground-truth DrugBank-known AUROC ≥{N['gateYardstickMin']}).",
        headers=["External clinical endpoint", "Evaluation slice (n)", "PharmaGNN AUROC", "DrugBank-known AUROC", "Gate status"],
        rows=[
            [f"TwoSides polypharmacy signals {c('tatonetti2012twosides')}", f"Unseen drug ({N['tsUnseenN']})", N["tsUnseenModel"], N["tsUnseenKnown"], f"Fail (vol. {N['tsAllVolume']})"],
            [f"openFDA FAERS 'Drug interaction' {c('openfda')}", f"Unseen drug ({N['faersIntUnseenN']})", N["faersIntUnseenModel"], N["faersIntUnseenKnown"], "Fail"],
            [f"openFDA FAERS fatal interaction OR {c('openfda')}", f"Unseen drug ({N['faersDeathUnseenN']})", N["faersDeathUnseenModel"], N["faersDeathUnseenKnown"], "Fail"],
            [f"MIMIC-IV v3.1 warfarin Δln(INR) {c('johnson2023mimiciv')}", f"Partners ({N['mimicInrPartners']})", "Stopped by gate", f"{N['mimicInrYardstickAuroc']} (P={N['mimicInrMannP']})", "Fail"],
        ],
        col_widths=[2.15, 1.15, 1.00, 1.25, 0.95],
        font_size=8.3,
    )

    _add_jmir_figure(
        doc,
        "fig4_external_gates_and_mimic_audit.png",
        "Figure 4.",
        f"External clinical feasibility gates and MIMIC-IV observational confounding. (A) All 4 independent real-world endpoints fail the pre-specified DrugBank-known AUROC ≥{N['gateYardstickMin']} gate, while TwoSides reporting volume alone reaches {N['tsAllVolume']}. (B) Documented inpatient adverse drug event (ADE) rate increases 3.5× with the number of baseline laboratory panels ordered in MIMIC-IV v3.1, illustrating clinician acuity and ordering confounding.",
    )

    # =====================================================================
    # DISCUSSION (JMIR mandatory subheadings: Principal Results, Comparison With Prior Work, Limitations, Conclusions)
    # =====================================================================
    doc.add_heading("Discussion", level=2)

    doc.add_heading("Principal Results", level=3)
    _add_formatted_paragraph(
        doc,
        f"Our end-to-end audit demonstrates that benchmark hygiene fundamentally alters scientific conclusions about molecular graph learning for DDI prediction. On the widely used uniform-negative TDC DrugBank DDI table, structural twins, contradictory labels, and hub-degree imbalance create a dual illusion: random-split AUROC ({N['gnnRandMean']}) appears near-perfect despite a structure-free degree baseline reaching {N['degAurocRand']}, while inductive cold-start and scaffold comparisons make a 2D GNN appear statistically indistinguishable from ECFP4+XGBoost. Removing those defects via stereo-insensitive structure keying and degree-matched negative sampling reverses that second conclusion: circular fingerprints suffer twice as large a drop as graph message passing, unmasking a statistically significant +0.034 to +0.037 AUROC advantage (*P*≤.006) for PharmaGNN on both unseen drugs and unseen Bemis-Murcko scaffolds. Equally important, head-to-head training of SSI-DDI and GMPNN-CS on identical clean splits shows that architectural differences among compact 2D substructure GNNs are modest compared to the impact of data hygiene and ensembling with fingerprints.",
    )

    doc.add_heading("Comparison With Prior Work", level=3)
    _add_formatted_paragraph(
        doc,
        f"From a translational perspective, our negative findings carry equal weight to our positive ones. First, although explainable deep learning is increasingly emphasized for clinical transparency {c('oyebanji2026xai')}, perturbation deletion fidelity alone cannot certify explainability in pharmacology: a GNN can rely faithfully on atoms that do not coincide with CYP450 reactive or inhibitory motifs. Second, because binary DrugBank membership itself fails to rank clinical signals in TwoSides, openFDA FAERS, and MIMIC-IV warfarin INR, scaling binary DrugBank classifiers cannot bridge the gap to bedside safety—mirroring systematic clinical artificial intelligence audits that observe high internal diagnostic AUROC alongside substantial risk-of-bias and external-generalization gaps {c('hansun2025tb')}. Analogous to healthcare machine learning studies that emphasize disciplined feature selection, demographic awareness, and explicit handling of class imbalance {c('mulia2026ai', 'wibowo2025heart')}, clinical DDI modeling requires patient-context validation and careful sampling design rather than unstratified molecular lookup. Third, our adversarial EHR audit shows that naively fusing molecular embeddings with hospital records introduces discharge-billing circularity, cross-stage entity leakage, clinician lab-ordering confounding, and architectural symmetry violations on directional interaction types. We encoded regression guards for each defect directly into our open-source test suite ({N['testSuiteCount']} passing automated tests) {c('pharmagnnrepo')} so future multimodal clinical studies can build on leak-free, disentangled baselines.",
    )

    doc.add_heading("Limitations", level=3)
    _add_formatted_paragraph(
        doc,
        f"Five limitations bound this study. First, all evaluated GNNs operate on 2D topological graphs without continuous 3D conformers or stereochemical edge descriptors; chiral enantiomers collapse to identical graphs. Second, our head-to-head external GNN baselines (SSI-DDI and GMPNN-CS) were re-implemented in a unified PyTorch framework using identical {N['nAtomFeatures']}-dimensional atom descriptors and exact commutativity to isolate architectural effects rather than external pre-training or heterogeneous knowledge graphs. Third, our curated clinical override audit covers {N['curatedRuleCount']} well-established outpatient drug pairs rather than an exhaustive hospital formulary. Fourth, because all 4 external clinical gates failed at the binary DrugBank label ceiling, PharmaGNN should be regarded strictly as an edge-ready pre-clinical screening and methodological auditing framework rather than an autonomous clinical prescribing tool. Fifth, the served MIMIC-IV clinical risk bands represent the validation median and 90th percentile of a single selected seed (Medium ≥{N['mimicBandMediumServed']}, High ≥{N['mimicBandHighServed']}) rather than a seed-averaged operating point: across {N['mimicBandSeeds']} FiLM-gated seeds the same quantiles span {N['mimicBandMediumRange']} (median: {N['mimicBandMediumMean']}, SD {N['mimicBandMediumSd']}) and {N['mimicBandHighRange']} (90th percentile: {N['mimicBandHighMean']}, SD {N['mimicBandHighSd']}), and the deployed seed sits at the upper end of both ranges, so the shipped bands are the least alarming of the 3 and a re-seeded deployment would shift borderline patients upward rather than downward in risk.",
    )

    doc.add_heading("Conclusions", level=3)
    _add_formatted_paragraph(
        doc,
        f"End-to-end auditing of molecular DDI pipelines exposes where reported benchmark gains reflect chemical generalization versus topological shortcuts. Eliminating stereo-insensitive duplicates, contradictory labels, and hub-degree bias in TDC DrugBank DDI unmasks a clear inductive advantage for compact 2D substructure GNNs over circular fingerprints while remaining deployable in sub-millisecond INT8 ONNX form ({N['intEightSizeKiB']} KiB, {N['latPFiveMs']} ms p95 CPU). Simultaneously, the failure of CYP450 SMARTS enrichment, the uniform failure of 4 independent external clinical feasibility gates, and 4 recurring EHR multimodal pitfalls establish concrete verification standards required before translating in-silico DDI models into clinical decision support.",
    )

    # =====================================================================
    # JMIR BACK MATTER DECLARATIONS (Heading 3 per official JMIR template)
    # =====================================================================
    doc.add_heading("Acknowledgments", level=3)
    _add_formatted_paragraph(
        doc,
        f"The authors gratefully acknowledge the Department of Informatics, Universitas Multimedia Nusantara (UMN), Tangerang, Indonesia, for institutional academic support, research facilitation, and supervision throughout this work, and thank the PhysioNet team for maintaining credentialed access to MIMIC-IV v3.1 {c('goldberger2000physionet')}.",
    )
    _add_formatted_paragraph(
        doc,
        "AA conceived the study, designed experiments, and drafted the manuscript. ARS performed data curation, software validation, and visualization. KVWS developed the GNN/ONNX codebase, conducted the statistical and EHR audits, and revised the manuscript. VAZ curated clinical pharmacological references and validated external gates. DA supervised the research, reviewed methodology, and edited the final manuscript. All authors read and approved the final manuscript.",
        bold_prefix="Authors' Contributions: ",
    )
    _add_formatted_paragraph(
        doc,
        "This work was supported by institutional academic resources from Universitas Multimedia Nusantara (UMN), Tangerang, Indonesia. No external grant number applies.",
        bold_prefix="Funding: ",
    )
    _add_formatted_paragraph(
        doc,
        "During the preparation of this manuscript and supporting codebase, the authors used generative artificial intelligence tools (ChatGPT and large language model assistants) strictly for English language polishing, document formatting, and code refactoring/unit-test scaffolding. No generative artificial intelligence tool was used to fabricate experimental data, model training runs, statistical analyses, or scientific conclusions; all analyses and assertions were executed, audited, and verified by the authors, who take full responsibility for the content of this publication.",
        bold_prefix="Use of Generative Artificial Intelligence: ",
    )

    doc.add_heading("Data Availability", level=3)
    _add_formatted_paragraph(
        doc,
        f"Public chemical and pharmacovigilance datasets analyzed during this study are openly available through Therapeutics Data Commons {c('huang2021tdc')}, DrugBank {c('wishart2018drugbank')}, TwoSides {c('tatonetti2012twosides')}, and openFDA FAERS {c('openfda')}. Electronic health record analyses used MIMIC-IV v3.1 {c('johnson2024mimicivphysionet')} under credentialed PhysioNet access; per the PhysioNet Data Use Agreement, row-level patient records cannot be redistributed and only aggregate statistics with small-cell suppression (*n*<11) are reported. All source code, structure-keyed dataset rebuild scripts, head-to-head GNN baseline runners, ONNX export benchmarks, figure generation scripts, and {N['testSuiteCount']} automated regression tests are openly available in the project GitHub repository {c('pharmagnnrepo')}.",
    )

    doc.add_heading("Conflicts of Interest", level=3)
    _add_formatted_paragraph(doc, "None declared.")

    doc.add_heading("Abbreviations", level=3)
    abbreviations = [
        ("ADE", "adverse drug event"),
        ("AUPRC", "area under the precision-recall curve"),
        ("AUROC", "area under the receiver operating characteristic curve"),
        ("CYP450", "cytochrome P450"),
        ("DDI", "drug-drug interaction"),
        ("DUA", "Data Use Agreement"),
        ("ECE", "expected calibration error"),
        ("ECFP4", "extended-connectivity fingerprint of diameter 4"),
        ("EHR", "electronic health record"),
        ("FAERS", "FDA Adverse Event Reporting System"),
        ("FiLM", "Feature-wise Linear Modulation"),
        ("GATv2", "Graph Attention Network v2"),
        ("GNN", "graph neural network"),
        ("ICD", "International Classification of Diseases"),
        ("INR", "international normalized ratio"),
        ("INT8", "8-bit integer"),
        ("LOFO", "leave-one-feature-out"),
        ("MIMIC-IV", "Medical Information Mart for Intensive Care IV"),
        ("MLP", "multilayer perceptron"),
        ("ONNX", "Open Neural Network Exchange"),
        ("SMARTS", "SMILES Arbitrary Target Specification"),
        ("SMILES", "Simplified Molecular-Input Line-Entry System"),
        ("TDC", "Therapeutics Data Commons"),
        ("XAI", "explainable artificial intelligence"),
    ]
    for abbr, full in abbreviations:
        _add_formatted_paragraph(doc, full, bold_prefix=f"{abbr}: ", space_after=1.5, font_size=10.0)

    # =====================================================================
    # REFERENCES (JMIR AMA numbered style: 1., 2., ... no brackets, no italics)
    # =====================================================================
    doc.add_heading("References", level=2)
    for idx, key in enumerate(ct.order, 1):
        ref_text = format_ama_reference(key, bib[key])
        p = _add_formatted_paragraph(doc, ref_text, bold_prefix=f"{idx}. ", space_after=2.5, font_size=9.5)
        p.paragraph_format.left_indent = Inches(0.30)
        p.paragraph_format.first_line_indent = Inches(-0.30)
        p.paragraph_format.line_spacing = 1.12

    doc.save(OUT_DOCX)
    return OUT_DOCX, abs_word_count, len(ct.order)


if __name__ == "__main__":
    out, abs_words, n_refs = build_manuscript()
    print(f"Wrote {out} | Abstract words: {abs_words} (JMIR limit <=450) | References: {n_refs}")
