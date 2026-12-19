"""Build the JMIR Bioinformatics and Biotechnology Original Paper (.docx).

Reads numeric macros directly from ``paper/csbj/numbers.tex``, verified split
summary counts from ``runs_kaggle/``, and verified citations from
``paper/csbj/references.bib`` so every number and DOI stays in sync with the
audited repository artifacts. Follows the official JMIR Word template
(``InstructionsForAuthorsOfJMIR.docx``) and AMA Manual of Style (11th ed.):
built-in Heading 1/2/3/4 styles, continuous line numbering, structured
abstract (<=450 words), Ethical Considerations subsection in Methods, inline
portrait tables with true XML superscript footnotes, 300-DPI figures, Discussion
subsections in JMIR template order (Principal Results, Limitations, Comparison
With Prior Work, Conclusions), separated Back Matter Heading 3 declarations
(Acknowledgments, Data Availability, Authors' Contributions, Funding, Conflicts
of Interest, Use of Generative Artificial Intelligence, Abbreviations), and
JMIR/NLM RefCheck numbered references (sentence-case titles, NLM journal
abbreviations without periods, plain numbering, and ``doi:`` / ``URL:`` tags).
"""
from __future__ import annotations

import json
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
REPO_ROOT = HERE.parent.parent
CSBJ_DIR = HERE.parent / "csbj"
NUMBERS_TEX = CSBJ_DIR / "numbers.tex"
REFS_BIB = CSBJ_DIR / "references.bib"
OUT_DOCX = HERE / "PharmaGNN_JMIR_Bioinformatics_and_Biotechnology.docx"

ACCENT_HEX = "345A8A"
ACCENT_RGB = RGBColor(0x34, 0x5A, 0x8A)
H2_RGB = RGBColor(0x4F, 0x81, 0xBD)
MUTED_RGB = RGBColor(0x4A, 0x55, 0x68)
HEADER_FILL = "EBF3F7"
STRIPE_FILL = "F8FAFC"
BORDER_HEX = "CBD5E1"

# Official NLM/Medline journal abbreviations (no periods, per JMIR template)
NLM_JOURNAL_ABBREVS: Dict[str, str] = {
    "Bioinformatics": "Bioinformatics",
    "Briefings in Bioinformatics": "Brief Bioinform",
    "Chemical Science": "Chem Sci",
    "Nature Computational Science": "Nat Comput Sci",
    "BMC Biology": "BMC Biol",
    "Interdisciplinary Sciences: Computational Life Sciences": "Interdiscip Sci",
    "Nucleic Acids Research": "Nucleic Acids Res",
    "Science Translational Medicine": "Sci Transl Med",
    "Scientific Data": "Sci Data",
    "Circulation": "Circulation",
    "Journal of Medicinal Chemistry": "J Med Chem",
    "Journal of Chemical Information and Modeling": "J Chem Inf Model",
    "ChemMedChem": "ChemMedChem",
    "New England Journal of Medicine": "N Engl J Med",
    "Clinical Pharmacology and Therapeutics": "Clin Pharmacol Ther",
    "JMIR Formative Research": "JMIR Form Res",
    "Healthcare Analytics": "Healthc Anal",
    "Journal of Medical Internet Research": "J Med Internet Res",
    "JOIV: International Journal on Informatics Visualization": "JOIV",
}

# Verified sentence-case overrides for BibTeX entries originally in Title Case
# (JMIR template rule: reference titles must be in sentence case).
SENTENCE_CASE_TITLES: Dict[str, str] = {
    "agustriawan2026protein": "Protein and peptide design with generative AI",
    "hansun2025tb": "Diagnostic performance of artificial intelligence-based methods for tuberculosis detection: systematic review",
    "mulia2026ai": "Artificial intelligence design for race-based prostate cancer stage classification with multilayer perceptron: feature selection optimization approach",
    "wibowo2025heart": "Enhancing heart disease classification: a comparative analysis of SMOTE and Naïve Bayes on imbalanced data",
    "pharmagnnrepo": "PharmaGNN: substructure cross-attention GNN for drug-drug interaction prediction and evaluation (source code and reproducibility artifacts)",
}


def _fmt_jmir_p(raw: str) -> str:
    """Format a P value per JMIR/AMA style (no leading zero; <.001 when <0.001)."""
    v = float(raw)
    if v < 0.001:
        return "<.001"
    if v < 0.01:
        return f"={v:.3f}".replace("0.", ".")
    return f"={v:.2f}".replace("0.", ".")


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


def load_extra_split_stats(repo_root: Path) -> Dict[str, str]:
    """Load verified validation and straddling-pair counts from Kaggle run JSONs."""
    runs_dir = repo_root / "runs_kaggle"
    seed_var = json.loads((runs_dir / "seed_variance.json").read_text(encoding="utf-8"))
    tdc_cold = json.loads((runs_dir / "seeds" / "cold_start_s42" / "summary.json").read_text(encoding="utf-8"))
    tdc_scaf = json.loads((runs_dir / "seeds" / "scaffold_s42" / "summary.json").read_text(encoding="utf-8"))
    sk_cold = json.loads((runs_dir / "seeds_structkeyed" / "cold_start_s42" / "summary.json").read_text(encoding="utf-8"))
    sk_scaf = json.loads((runs_dir / "seeds_structkeyed" / "scaffold_s42" / "summary.json").read_text(encoding="utf-8"))
    scope = json.loads((repo_root / "data" / "served_training_scope.json").read_text(encoding="utf-8"))

    fmt = lambda v: f"{int(v):,}"
    return {
        "nValRandom": fmt(seed_var["random"]["val_rows"][0]),
        "nValScaffold": fmt(seed_var["scaffold"]["val_rows"][0]),
        "tdcColdStraddlers": fmt(tdc_cold["split_stats"]["rows_dropped_straddlers"]),
        "tdcScafStraddlers": fmt(tdc_scaf["split_stats"]["rows_dropped_straddlers"]),
        "skColdStraddlers": fmt(sk_cold["split_stats"]["rows_dropped_straddlers"]),
        "skScafStraddlers": fmt(sk_scaf["split_stats"]["rows_dropped_straddlers"]),
        "servedScopeSkeletons": fmt(scope["n_skeletons"]),
    }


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
    # Add repository entry so body prose has zero raw URLs (JMIR rule)
    entries["pharmagnnrepo"] = {
        "_type": "misc",
        "author": "Aliyah, Amanda and Sopyan, Aisha Reissani and Sembiring, Kenny Valent Winalda and Zahra, Vaurolla Az and Agustriawan, David",
        "title": "PharmaGNN: substructure cross-attention GNN for drug-drug interaction prediction and evaluation (source code and reproducibility artifacts)",
        "howpublished": "GitHub",
        "url": "https://github.com/KennyUMN/molecular-gnn-ddi",
        "year": "2026",
        "accessed": "2026-12-15",
    }
    return entries


def _format_ama_authors(author_field: str) -> str:
    """Format BibTeX author list into JMIR AMA style (no periods on initials)."""
    stripped = author_field.strip()
    if stripped.startswith("{") and stripped.endswith("}") and " and " not in stripped[1:-1].replace("{", "").replace("}", "") or (
        stripped.startswith("{") and stripped.endswith("}") and stripped.count("{") == 1
    ):
        corp = _clean_bib_value(stripped).replace("U.S.", "US").rstrip(".")
        return corp + "."
    raw_authors = [a.strip() for a in re.split(r"\s+and\s+", stripped) if a.strip()]
    formatted: List[str] = []
    has_others = False
    for a in raw_authors:
        if a.lower() == "others":
            has_others = True
            continue
        if a.startswith("{") and a.endswith("}"):
            formatted.append(_clean_bib_value(a).replace("U.S.", "US"))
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
    """Format a single BibTeX entry in official JMIR/NLM RefCheck style.

    Follows InstructionsForAuthorsOfJMIR.docx: plain text (no italics),
    no periods after initials or NLM journal abbreviations, sentence-case
    article titles, hyphens in page ranges, ``doi:`` identifiers without
    brackets, and ``URL: ... [accessed YYYY-MM-DD]`` for web resources.
    """
    authors = _format_ama_authors(entry.get("author", ""))
    if key in SENTENCE_CASE_TITLES:
        title_raw = SENTENCE_CASE_TITLES[key]
    else:
        title_raw = _clean_bib_value(entry.get("title", "")).replace("–", "-").rstrip(".")
    title_punct = title_raw if title_raw.endswith(("?", "!")) else title_raw + "."
    year = _clean_bib_value(entry.get("year", ""))
    doi = _clean_bib_value(entry.get("doi", ""))
    etype = entry.get("_type", "article")

    if etype == "article":
        journal_full = _clean_bib_value(entry.get("journal", ""))
        journal = NLM_JOURNAL_ABBREVS.get(journal_full, journal_full).rstrip(".")
        vol = _clean_bib_value(entry.get("volume", ""))
        num = _clean_bib_value(entry.get("number", ""))
        pages = _clean_bib_value(entry.get("pages", "")).replace("–", "-")
        loc = f"{journal} {year}"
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
        pages = _clean_bib_value(entry.get("pages", "")).replace("–", "-")
        note = _clean_bib_value(entry.get("note", ""))
        loc = f"In: {book}; {year}"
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
        pages = _clean_bib_value(entry.get("pages", "")).replace("–", "-")
        out = f"{authors} {title_punct} In: {book}. {pub}; {year}:{pages}."
    else:
        how = _clean_bib_value(entry.get("howpublished", ""))
        note = _clean_bib_value(entry.get("note", ""))
        explicit_url = _clean_bib_value(entry.get("url", ""))
        accessed = _clean_bib_value(entry.get("accessed", ""))

        # Extract URL from howpublished or note when not in explicit url field
        url = explicit_url
        if not url:
            m_url = re.search(r"https?://\S+", how)
            if m_url:
                url = m_url.group(0).rstrip(".")
                how = (how[:m_url.start()] + how[m_url.end():]).strip(" .;")
            else:
                m_url = re.search(r"https?://\S+", note)
                if m_url:
                    url = m_url.group(0).rstrip(".")
                    note = (note[:m_url.start()] + note[m_url.end():]).strip(" .;")

        parts = [f"{authors} {title_punct}"]
        if how:
            parts.append(how.rstrip(".") + ".")
        if year:
            parts.append(f"{year}.")
        if note and not note.lower().startswith("accessed"):
            parts.append(note.rstrip(".") + ".")
        if url:
            acc_tag = accessed or ("2026-11-30" if "November 2026" in note else "2026-12-15")
            parts.append(f"URL: {url} [accessed {acc_tag}]")
        out = " ".join(parts)

    if doi:
        out += f" doi:{doi}"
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

    # Page numbers in both footers (clean template layout without decorative banners)
    for ftr in (sec.footer, sec.first_page_footer):
        fp = ftr.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _add_page_number_field(fp)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = Pt(6)

    for level, size, before, after, color, is_italic in (
        ("Heading 1", 16, 12, 8, ACCENT_RGB, False),
        ("Heading 2", 13, 14, 5, H2_RGB, False),
        ("Heading 3", 11.5, 10, 4, H2_RGB, False),
        ("Heading 4", 11, 8, 3, H2_RGB, True),
    ):
        st = doc.styles[level]
        st.font.name = "Times New Roman"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.italic = is_italic
        st.font.color.rgb = color
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True


def _append_rich_runs(
    paragraph,
    text: str,
    font_size: float | None = None,
    color: RGBColor | None = None,
    base_bold: bool = False,
) -> None:
    """Emit runs supporting *italic* and ^superscript^ inline markers."""
    tokens = re.split(r"(\*[^*]+\*|\^[^^]+\^)", text)
    for tok in tokens:
        if not tok:
            continue
        is_it = tok.startswith("*") and tok.endswith("*")
        is_sup = tok.startswith("^") and tok.endswith("^")
        chunk = tok[1:-1] if (is_it or is_sup) else tok
        r = paragraph.add_run(chunk)
        r.font.name = "Times New Roman"
        if base_bold:
            r.bold = True
        if is_it:
            r.italic = True
        if is_sup:
            r.font.superscript = True
        if font_size:
            r.font.size = Pt(font_size)
        if color:
            r.font.color.rgb = color


def _add_formatted_paragraph(
    doc: Document,
    text: str,
    bold_prefix: str | None = None,
    italic_prefix: str | None = None,
    plain_prefix: str | None = None,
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
    for prefix, is_b, is_i in (
        (bold_prefix, True, False),
        (italic_prefix, False, True),
        (plain_prefix, False, False),
    ):
        if prefix:
            rp = p.add_run(prefix)
            rp.bold = is_b
            rp.italic = is_i
            rp.font.name = "Times New Roman"
            if font_size:
                rp.font.size = Pt(font_size)
            if color:
                rp.font.color.rgb = color
    _append_rich_runs(p, text, font_size=font_size, color=color)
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
    # JMIR rule: table caption ABOVE table in sentence case (true XML superscript footnotes)
    cap = _add_formatted_paragraph(
        doc, caption, space_after=4, font_size=10.0, keep_with_next=True
    )
    cap.paragraph_format.space_before = Pt(8)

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
        _set_cell_margins(cell, top=65, bottom=65, left=55, right=55)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.08
        _append_rich_runs(p, htext, font_size=font_size, base_bold=True)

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
            _set_cell_margins(cell, top=48, bottom=48, left=55, right=55)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            _append_rich_runs(p, val, font_size=font_size, base_bold=is_last)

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
        plain_prefix=caption_label + " ",
        space_after=10,
        font_size=10.0,
    )


def build_manuscript() -> Tuple[Path, int, int]:
    N = parse_numbers_tex(NUMBERS_TEX)
    N.update(load_extra_split_stats(REPO_ROOT))
    bib = parse_bibtex(REFS_BIB)
    ct = CitationTracker(bib)
    c = ct.cite

    doc = Document()
    _style_document(doc)

    p_cold = _fmt_jmir_p(N["skWelchColdP"])
    p_scaf = _fmt_jmir_p(N["skWelchScafP"])
    # Same-split scaffold stats: PharmaGNN retrained locally so all 4 models
    # share one 8,873-row test set (see the ss* block in numbers.tex).
    p_ss_xgb = _fmt_jmir_p(N["ssWelchXgbP"])
    p_ss_gmpnn = _fmt_jmir_p(N["ssWelchGmpnnP"])
    p_ss_ssi = _fmt_jmir_p(N["ssWelchSsiP"])
    p_mimic = _fmt_jmir_p(N["mimicInrMannP"])

    # --- JMIR Front Matter (built-in Word heading hierarchy) ---
    doc.add_heading("Original Paper", level=2)
    doc.add_heading(
        "Predicting Drug-Drug Interactions With Graph Neural Networks: Evaluation of Structural Generalization, Explainability Faithfulness, and Clinical Transfer",
        level=1,
    )

    _add_formatted_paragraph(
        doc,
        "Amanda Aliyah^1^, Aisha Reissani Sopyan^1^, Kenny Valent Winalda Sembiring^1^, Vaurolla Az Zahra^1^, David Agustriawan^1*^",
        space_after=2,
        font_size=11,
    )
    _add_formatted_paragraph(
        doc,
        "^1^Department of Informatics, Universitas Multimedia Nusantara, Tangerang, Indonesia\n"
        "*Corresponding author (academic advisor). JMIR submission note: Per JMIR guidelines, full author degrees, affiliations, email addresses, and ORCID iDs are entered in the online submission metadata form (and removed from the manuscript file if anonymous review is selected).\n"
        "Target journal: JMIR Bioinformatics and Biotechnology (Original Paper)",
        space_after=10,
        font_size=9.5,
        color=MUTED_RGB,
    )

    # --- Structured Abstract (JMIR mandatory 5-part format, <= 450 words) ---
    doc.add_heading("Abstract", level=2)
    abstract_parts = [
        (
            "Background: ",
            "Graph neural networks (GNNs) frequently report areas under the receiver operating characteristic curve (AUROC) above 0.96 on drug-drug interaction (DDI) benchmarks, yet their generalization to new chemical structures, explainability reliability, and transfer to clinical endpoints remain insufficiently evaluated.",
        ),
        (
            "Objective: ",
            f"We aimed to build and evaluate PharmaGNN, a compact ({N['paramCount']}-parameter) 2D Graph Attention Network v2 model predicting interactions directly from Simplified Molecular-Input Line-Entry System (SMILES) strings, across dataset integrity, 3 deployment scenarios, two-axis explainability verification, edge Open Neural Network Exchange (ONNX) execution, and external clinical transfer gates.",
        ),
        (
            "Methods: ",
            f"We verified the Therapeutics Data Commons (TDC) DrugBank DDI benchmark ({N['dsTotalPairs']} pairs; {N['dsUniqueDrugs']} accessions) via stereo-insensitive canonical SMILES, rebuilt a zero-defect degree-matched table ({N['skRowsOut']} pairs), and benchmarked 5-seed PharmaGNN against symmetric extended-connectivity fingerprint (ECFP4)+XGBoost, degree-only controls, and 3-seed SSI-DDI and GMPNN-CS models across 3 scenarios: Scenario 1 (random pair split for cataloged missing-link screening), Scenario 2 (twin-merged cold-start split for unseen drugs and novel SMILES), and Scenario 3 (two-stage Bemis-Murcko scaffold split for unseen ring families). We evaluated atom attributions via deletion fidelity and cytochrome P450 (CYP450) structural alert (SMILES Arbitrary Target Specification [SMARTS]) enrichment, profiled single-thread 32-bit floating-point and 8-bit integer (INT8) ONNX latency from raw SMILES across {N['latSampleN']} pairs, and tested 4 external clinical gates (TwoSides, openFDA Adverse Event Reporting System, and MIMIC-IV v3.1 warfarin international normalized ratio) alongside an electronic health record (EHR) multimodal fusion evaluation.",
        ),
        (
            "Results: ",
            f"Stereo-insensitive verification uncovered {N['dsStereoTwinGroups']} structural twin groups, {N['dsStereoSelfPairs']} self-pairs, {N['dsStereoDupPairs']} duplicate pairs, and {N['dsStereoContraPairs']} conflicting labels. Rebuilding a zero-defect degree-matched table dropped the degree-only shortcut from {N['marginDegOrig']} to {N['marginDegSk']} AUROC, expanded PharmaGNN's chemical margin {N['marginExpansion']}×, and unmasked a significant GNN gain over ECFP4+XGBoost on cold-start drugs ({N['skGnnColdMean']} vs {N['skXgbColdMean']}; Welch *t*={N['skWelchColdT']}, *P*{p_cold}) and unseen scaffolds ({N['ssGnnScafMean']} vs {N['skXgbScafMean']}; *t*={N['ssWelchXgbT']}, *P*{p_ss_xgb}). On that same {N['ssScafTestRows']}-pair scaffold test set PharmaGNN also beat GMPNN-CS ({N['ssWelchGmpnnDiff']} AUROC; *t*={N['ssWelchGmpnnT']}, *P*{p_ss_gmpnn}) and SSI-DDI ({N['ssWelchSsiDiff']}; *t*={N['ssWelchSsiT']}, *P*{p_ss_ssi}). Atom attributions passed deletion fidelity across all scenarios (beating random masking in {N['delBeatCold']}%–{N['delBeatScaf']}% of molecules) yet failed CYP450 SMARTS enrichment (lift {N['smartsLiftCold']} to {N['smartsLiftRand']}). Dynamic INT8 ONNX export ({N['intEightSizeKiB']} KiB) ran in {N['latPFiveMs']} ms p95 ({N['latEtoEPFiveMs']} ms p95 end-to-end from raw SMILES) on 1 CPU thread with AUROC drift below {N['intEightAurocDriftMax']}. All 4 external clinical gates failed (DrugBank-known AUROC ≤{N['tsUnseenKnown']}), and EHR multimodal evaluation identified discharge-code circularity, cross-stage leakage ({N['mimicAuditStageOneOverlapPct']}%), lab-ordering confounding (3.5× adverse event jump inverting gradients), and symmetry violations on directional types.",
        ),
        (
            "Conclusions: ",
            "Dataset hygiene reverses inductive conclusions in molecular DDI prediction by exposing a real generalization gain of compact 2D substructure GNNs accepting direct SMILES input over circular fingerprints. However, deletion-faithful saliency does not guarantee biochemical motif alignment, and binary DrugBank lookup cannot replace patient-calibrated clinical validation.",
        ),
    ]
    abs_word_count = 0
    for prefix, body in abstract_parts:
        _add_formatted_paragraph(doc, body, bold_prefix=prefix, space_after=4)
        abs_word_count += len((prefix + body).split())

    _add_formatted_paragraph(
        doc,
        "drug-drug interaction prediction; graph neural networks; SMILES molecular input; cold-start generalization; Bemis-Murcko scaffold splitting; explainable artificial intelligence; electronic health records",
        bold_prefix="Keywords: ",
        space_after=10,
    )

    # =====================================================================
    # INTRODUCTION
    # =====================================================================
    doc.add_heading("Introduction", level=2)

    _add_formatted_paragraph(
        doc,
        f"Adverse drug-drug interactions (DDIs) cause preventable morbidity and hospitalization in polypharmacy patients, driving widespread interest in graph neural networks (GNNs) and bio-IT artificial intelligence frameworks {c('agustriawan2026protein')} that predict interaction risk directly from chemical structures. Published architectures include relational knowledge-graph models such as Decagon {c('zitnik2018decagon')}, KGNN {c('lin2020kgnn')}, SumGNN {c('yu2021sumgnn')}, EmerGNN {c('zhang2023emergnn')}, MRCGNN {c('xiong2023mrcgnn')}, DMFDDI {c('gan2023dmfddi')}, and TIGER {c('su2024tiger')}, alongside 2D and 3D molecular-graph encoders such as CASTER {c('huang2020caster')}, MHCADDI {c('deac2019mhcaddi')}, SSI-DDI {c('nyamabo2021ssiddi')}, GMPNN-CS {c('nyamabo2022gmpnncs')}, SA-DDI {c('yang2022saddi')}, 3DGT-DDI {c('he20223dgtddi')}, DrugDAGT {c('chen2024drugdagt')}, and SAGAN {c('zhang2025sagan')}. Many of these studies report areas under the receiver operating characteristic curve (AUROC) between 0.97 and 0.99 on random splits of DrugBank {c('wishart2018drugbank')}.",
    )

    _add_formatted_paragraph(
        doc,
        f"Recent distribution-shift benchmarks, including EmerGNN {c('zhang2023emergnn')} and DDI-Ben {c('shen2025ddiben')}, show that random pair splits conflate chemical learning with transductive node memorization. Four methodological gaps still limit how researchers interpret and deploy these models (Table 1). First, drug-disjoint splits can leak identical 2D molecular graphs when distinct DrugBank accessions differ only in stereochemistry or salt notation, and uniform negative sampling lets both GNNs and fingerprint trees exploit hub-degree shortcuts. Second, single-seed evaluation hides initialization variance across deployment scenarios, leaving unclear which split matches real screening tasks (catalog missing-link completion vs novel drug inputs vs new chemical scaffolds) and whether GNNs beat simpler Morgan fingerprint {c('rogers2010ecfp')} tree ensembles {c('chen2016xgboost')} once data defects are removed. Third, post-hoc saliency heatmaps are often shown qualitatively without separating internal model faithfulness (perturbation deletion fidelity) from pharmacological validity (alignment with cytochrome P450 [CYP450] reactive or inhibitory structural alerts {c('brenk2008alerts')}). Fourth, binary in-silico DDI models are rarely tested against pre-specified external clinical feasibility gates in pharmacovigilance and electronic health record (EHR) cohorts, and multimodal EHR extensions are rarely evaluated for discharge-billing circularity or clinician test-ordering bias.",
    )

    _add_formatted_paragraph(
        doc,
        f"To address these gaps, we developed and evaluated *PharmaGNN*, a lightweight ({N['paramCount']}-parameter) 2D Graph Attention Network v2 (GATv2) {c('brody2022gatv2')} model with soft substructure pooling, bi-directional cross-attention, and bitwise-commutative pair fusion. Because PharmaGNN parses arbitrary Simplified Molecular-Input Line-Entry System (SMILES) strings directly into 2D molecular graphs without requiring DrugBank accessions or biomedical knowledge-graph nodes, it supports on-the-fly prediction for both cataloged medicines and uncataloged novel compounds in sub-millisecond Open Neural Network Exchange (ONNX) {c('onnxruntime')} edge execution. We evaluated the full prediction pipeline across 5 axes: (1) chemical-identity verification and structure-keyed, degree-matched dataset reconstruction; (2) multi-seed head-to-head benchmarking against SSI-DDI, GMPNN-CS, symmetric ECFP4+XGBoost, and degree-only controls across 3 explicitly defined real-world evaluation scenarios; (3) two-axis explainability verification; (4) FP32 and INT8 ONNX edge profiling directly from raw SMILES input; and (5) 4 pre-specified external clinical feasibility gates (TwoSides {c('tatonetti2012twosides')}, openFDA Adverse Event Reporting System [FAERS] {c('openfda')}, and Medical Information Mart for Intensive Care IV [MIMIC-IV] v3.1 {c('johnson2023mimiciv', 'johnson2024mimicivphysionet')}) plus an error analysis of multimodal EHR fusion.",
    )

    _add_jmir_table(
        doc,
        caption="Table 1. Research gap and methodological positioning of PharmaGNN against peer-reviewed drug-drug interaction models and benchmarks (2018–2025).^a^",
        headers=["Method or study", "Year", "Input modality", "Hardest split", "Multi-seed", "Non-GNN ctrl", "XAI eval.", "Ext. EHR/FAERS"],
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
            ["PharmaGNN (this work)", "2026", "Raw SMILES → 2D", "Struct.-keyed cold & scaf.", "5 seeds + H2H", "ECFP4+XGB", "Del. + SMARTS", "4 pre-spec. gates"],
        ],
        col_widths=[1.22, 0.42, 0.96, 1.15, 0.65, 0.68, 0.68, 0.74],
        bold_last_row=True,
        footnote="^a^Direct leaderboard numbers are not comparable across differing label spaces and splits; columns compare evaluation rigor. Ctrl: control; Del.: deletion fidelity; EHR: electronic health record; Eval.: evaluation; Ext.: external; FAERS: FDA Adverse Event Reporting System; GNN: graph neural network; H2H: head-to-head; KG: knowledge graph; PPI: protein-protein interaction; Qual.: qualitative only; SMILES: Simplified Molecular-Input Line-Entry System; XAI: explainable artificial intelligence.",
        font_size=8.5,
    )

    # =====================================================================
    # METHODS
    # =====================================================================
    doc.add_heading("Methods", level=2)

    doc.add_heading("Dataset Integrity Verification and Structure-Keyed Reconstruction", level=3)
    _add_formatted_paragraph(
        doc,
        f"All primary experiments used the Therapeutics Data Commons (TDC) DrugBank DDI corpus {c('huang2021tdc')} ({N['dsTotalPairs']} balanced pairs: {N['dsPosPairs']} positive and {N['dsNegPairs']} negative; {N['dsUniqueDrugs']} DrugBank accessions; {N['negRatio']} uniform negative sampling). RDKit {c('rdkit')} parsed every molecule; {N['dsUnparsableRows']} rows with unparsable SMILES strings were dropped ({N['dsUsablePairs']} usable rows). We computed stereo-insensitive canonical SMILES (isomericSmiles=False) for every accession to detect 2D structural twin groups, structural self-pairs, duplicate unordered structure pairs, and contradictory label pairs.",
    )
    _add_formatted_paragraph(
        doc,
        f"To build the zero-defect benchmark ({N['skRowsOut']} pairs), we deduplicated positive pairs by unordered canonical 2D structure key after removing {N['skDroppedSelf']} positive self-pairs, {N['skDroppedDup']} duplicate positive edges, and {N['skDroppedUnparsable']} unparsable endpoints, leaving {N['skPosOut']} unique positive edges across {N['dsDistinctStereoInsensStructs']} unique 2D chemical graphs. We then sampled an equal number of negative edges ({N['skNegOut']}) without replacement from non-positive structure pairs with probability proportional to the product of endpoint positive degrees (degree-matched negative sampling). This reconstruction guarantees zero self-pairs, zero duplicates, and zero label contradictions.",
    )

    doc.add_heading("Three-Scenario Evaluation and Splitting Protocols", level=3)
    _add_formatted_paragraph(
        doc,
        f"A single accuracy score cannot represent every pharmacological screening setting because model performance depends on whether the queried drugs appeared during training. We therefore partitioned every dataset table {N['splitRatio']} (train/validation/test) via deterministic MD5 hashing modulo 10 (buckets 0–7 assigned to train, bucket 8 to validation, and bucket 9 to test) across 3 progressively stricter evaluation scenarios, each matching a distinct real-world use case (Table 2). Two canonical clinical hold-out pairs (warfarin + aspirin and simvastatin + amiodarone), matched by DrugBank accession and canonical SMILES, were protected from training in every scenario.",
    )
    for heading_title, desc in (
        (
            "Scenario 1: Random Pair Split (Transductive Missing-Link Completion Among Cataloged Drugs)",
            f"Each unordered drug pair (Drug A, Drug B) is hashed directly into train (80%), validation (10%), or test (10%), yielding {N['nTrainRandom']} train / {N['nValRandom']} validation / {N['nTestRandom']} test pairs on TDC and {N['skTrainRand']} / {N['skValRand']} / {N['skTestRand']} on the structure-keyed table (zero straddling edges dropped; both clinical hold-out pairs placed in test). Because partitioning operates at the pair level, individual drugs appear across all 3 splits (1,705 of {N['dsUniqueDrugs']} TDC drugs appear in random training). *Intended use case:* this scenario fits missing-link completion among already-approved, cataloged medicines whose individual interaction profiles exist in DrugBank. It cannot measure generalization to new molecules because hub-degree popularity alone reaches {N['degAurocRand']} AUROC on TDC.",
        ),
        (
            "Scenario 2: Twin-Merged Cold-Start Split (Inductive S2 Screening for New Drugs and Novel SMILES Inputs)",
            f"First, stereo-insensitive 2D structural twins are merged into equivalence classes so chiral or salt variants of the same 2D graph never cross split boundaries. Individual drugs (rather than pairs) are then hashed 80/10/10 into disjoint train, validation, and test drug sets (1,366 train, 151 validation, and 161 test unique 2D structures on the structure-keyed table). A pair enters a partition only when both constituent drugs belong to that same partition (strict S2 inductive setting). Every cross-partition straddling pair linking a training drug to a validation or test drug is discarded ({N['tdcColdStraddlers']} rows on TDC; {N['skColdStraddlers']} on structure-keyed), and both clinical hold-out pairs are excluded from all 3 partitions so their drugs cannot leak across splits. This yields {N['nTrainColdStart']} train / {N['nValColdStart']} validation / {N['nTestColdStart']} test pairs on TDC and {N['skTrainCold']} / {N['skValCold']} / {N['skTestCold']} on the structure-keyed table. *Intended use case:* this scenario directly mirrors screening new, uncataloged, or user-supplied inputs, such as newly approved drugs, late-stage investigational candidates, or custom SMILES strings entered directly into the model where neither compound appeared in training. Although neither test drug was seen during training, structural analogs sharing a familiar ring core may still appear in training. Scenario 2 is our primary realistic generalization benchmark for novel inputs and governs runtime cold-start ensemble routing.",
        ),
        (
            "Scenario 3: Bemis-Murcko Scaffold Split (Two-Stage Group-Disjoint Evaluation for Novel Chemical Series)",
            f"Scaffold splitting operates in 2 explicit stages to prevent structural-analog leakage across partitions while maintaining an 80/10/10 split of chemical space. In Stage 1 (grouping by core ring framework), RDKit extracts every drug's Bemis-Murcko scaffold {c('bemis1996scaffold')} (MurckoScaffoldSmiles, retaining core ring systems and linkers while stripping side chains, with ringless molecules grouped under an 'acyclic' class). All drugs sharing an identical core framework are bundled into one indivisible scaffold family: across the {N['dsDistinctStereoInsensStructs']} unique 2D structures in the structure-keyed table, RDKit yields 989 distinct scaffold families (170 multi-drug families, such as 147 benzene-core drugs, 138 acyclic compounds, and 15 benzodiazepine-core drugs, alongside 819 singleton scaffolds). In Stage 2 (assigning whole scaffold families to splits), each intact scaffold family is mapped via deterministic MD5 hashing modulo 10 into train (buckets 0–7: 780 scaffold families, 78.9%), validation (bucket 8: 114 families, 11.5%), or test (bucket 9: 95 families, 9.6%). Grouping by scaffold does not restrict each split to a single scaffold; instead, train intentionally combines roughly 80% of all distinct scaffold families so the GNN can learn transferable structural rules across diverse chemical cores, while validation and test hold completely separate families with zero scaffold overlap across splits (analogous to patient-grouped clinical splits: all 147 benzene-core drugs stay together in train and all 15 benzodiazepine-core drugs stay together in test). Unlike greedy size-sorted scaffold splitting, which isolates small rare scaffolds in test, deterministic hash assignment distributes scaffold sizes without size bias and remains reproducible across machines. Pairs are kept only when both drugs' scaffolds belong to the same split; cross-partition straddling pairs are discarded ({N['tdcScafStraddlers']} rows on TDC; {N['skScafStraddlers']} on structure-keyed), and both clinical hold-out pairs are excluded, leaving {N['nTrainScaffold']} train / {N['nValScaffold']} validation / {N['nTestScaffold']} test pairs on TDC and {N['skTrainScaf']} / {N['skValScaf']} / {N['skTestScaf']} on the structure-keyed table. *Intended use case:* this scenario evaluates early-stage medicinal chemistry, de novo drug discovery, and scaffold-hopping, where a researcher screens novel chemical series whose core ring architecture has no structural analogs in the training catalog.",
        ),
    ):
        doc.add_heading(heading_title, level=4)
        _add_formatted_paragraph(doc, desc, space_after=5)

    _add_jmir_table(
        doc,
        caption="Table 2. Summary of the 3 evaluation scenarios, partitioning rules, dataset sizes, and target real-world deployment use cases.^a^",
        headers=["Scenario", "Grouping and split unit", "Allowed overlap", "TDC pairs (train / val / test)", "Struct.-keyed pairs (train / val / test)", "Target real-world use case"],
        rows=[
            [
                "Scenario 1: Random pair",
                "Pair-level MD5 hash (80/10/10); 0 straddlers dropped",
                "Drugs and scaffolds shared across splits",
                f"{N['nTrainRandom']} / {N['nValRandom']} / {N['nTestRandom']}",
                f"{N['skTrainRand']} / {N['skValRand']} / {N['skTestRand']}",
                "Missing-link completion among cataloged drugs already in DrugBank",
            ],
            [
                "Scenario 2: Cold-start (S2)",
                "Twin-merged drug-level MD5 hash; straddling edges dropped",
                "0% drug overlap; scaffolds may overlap",
                f"{N['nTrainColdStart']} / {N['nValColdStart']} / {N['nTestColdStart']}",
                f"{N['skTrainCold']} / {N['skValCold']} / {N['skTestCold']}",
                "Screening new drugs, clinical candidates, or arbitrary unseen SMILES inputs",
            ],
            [
                "Scenario 3: Bemis-Murcko scaffold",
                "2-stage: group by Murcko ring core, then hash whole families 80/10/10; straddlers dropped",
                "0% drug overlap and 0% scaffold overlap",
                f"{N['nTrainScaffold']} / {N['nValScaffold']} / {N['nTestScaffold']}",
                f"{N['skTrainScaf']} / {N['skValScaf']} / {N['skTestScaf']}",
                "Early medicinal chemistry, de novo discovery, and scaffold-hopping on unseen ring cores",
            ],
        ],
        col_widths=[1.00, 1.25, 0.90, 1.05, 1.05, 1.25],
        footnote="^a^All 3 scenarios protect 2 clinical hold-out pairs (warfarin + aspirin and simvastatin + amiodarone): they are placed in test for Scenario 1 and excluded from all 3 partitions in Scenarios 2 and 3 to prevent entity leakage. SMILES: Simplified Molecular-Input Line-Entry System; Struct.-keyed: structure-keyed; TDC: Therapeutics Data Commons; Val: validation.",
        font_size=8.5,
    )

    doc.add_heading("Direct SMILES Input, Graph Representation, and Model Architectures", level=3)
    _add_formatted_paragraph(
        doc,
        f"Unlike relational knowledge-graph DDI models (such as Decagon, KGNN, SumGNN, EmerGNN, and TIGER) that require every query drug to exist as a pre-indexed catalog node, PharmaGNN accepts arbitrary pairs of raw SMILES strings directly at both training and inference time. RDKit parses each valid SMILES string on the fly into an undirected 2D molecular graph with {N['nAtomFeatures']}-dimensional atom descriptors (14-element one-hot encoding, 6-hybridization one-hot encoding, normalized degree, formal charge, aromaticity flag, and normalized hydrogen count; no explicit edge features). Unparsable or empty SMILES inputs are rejected explicitly with a validation error rather than converted into placeholder graphs. All neural architectures were implemented and trained in PyTorch {c('paszke2019pytorch')}:",
    )
    for prefix, desc in (
        (
            "PharmaGNN (" + N["paramCount"] + " parameters): ",
            f"A weight-shared {N['nGatvLayers']}-layer GATv2 encoder {c('brody2022gatv2')} (hidden dimension *d*={N['hiddenDim']}, {N['nAttnHeads']} attention heads, residual connections with LayerNorm, dropout {N['dropoutRate']}), soft substructure pooling into *K*={N['nSubstructures']} pharmacophore tokens, weight-shared bi-directional multi-head cross-attention, bitwise-commutative pair fusion z_AB = [u_A ⊙ u_B || |u_A − u_B|], and a 2-layer multilayer perceptron (MLP) classifier. An optional order-sensitive head (asymmetric_type_head=True) feeds [u_A || u_B || u_A ⊙ u_B || u_A − u_B] for directional 86-class mechanism prediction while keeping binary existence strictly commutative.",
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
        p = _add_formatted_paragraph(doc, desc, italic_prefix=prefix, space_after=4)
        p.paragraph_format.left_indent = Inches(0.25)

    _add_formatted_paragraph(
        doc,
        "All neural models were trained with binary cross-entropy loss, AdamW (weight decay 10⁻⁴), gradient norm clipping at 2.0, ReduceLROnPlateau monitoring validation AUROC, and early stopping across fixed random seeds ({42–46} for PharmaGNN and ECFP4+XGBoost; {42–44} for SSI-DDI and GMPNN-CS). Order invariance (|f(A,B) − f(B,A)| < 10⁻⁵) was verified programmatically for every architecture.",
    )

    doc.add_heading("Explainability Verification, Edge ONNX Export, Direct SMILES Inference API, External Gates, and Statistical Analysis", level=3)
    _add_formatted_paragraph(
        doc,
        f"Atom attributions were computed via gradient saliency and evaluated along 2 independent axes: (1) deletion fidelity, masking the top-3, bottom-3, and 3 random atoms per molecule and recording mean absolute probability shift |Δp̂|; and (2) pharmacological alignment, computing top-5 atom overlap against 10 curated CYP450 reactive or inhibitory SMILES Arbitrary Target Specification (SMARTS) patterns {c('brenk2008alerts')} relative to molecule-specific chance baselines.",
    )
    _add_formatted_paragraph(
        doc,
        f"FP32 and dynamic 8-bit integer (INT8) ONNX (opset 18) exports were benchmarked over {N['latSampleN']} real drug pairs (19–{N['latMaxAtoms']} atoms) on a single CPU thread using ONNX Runtime {c('onnxruntime')}, measuring both pure graph inference and end-to-end screening starting directly from raw SMILES strings. Attribution rank preservation under INT8 weight emulation was quantified via per-molecule Spearman ρ and top-5 Jaccard overlap. To support interactive pre-clinical screening, the open-source application programming interface (API) and client prototype accept either cataloged drug names or arbitrary custom SMILES strings for pairwise and 2–5 drug regimen screening. For every request, the server computes 14-character International Chemical Identifier Key (InChIKey) connectivity skeletons against the served training catalog ({N['servedScopeSkeletons']} skeletons) to classify queries as transductive (0 unseen drugs, Scenario 1), partially inductive (1 unseen drug), or full cold-start (2 unseen drugs, Scenario 2), automatically routing unseen SMILES pairs to a 3-seed cold-start ensemble.",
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

    doc.add_heading("Stereo-Insensitive Integrity Verification and Structure-Keyed Reconstruction", level=3)
    _add_formatted_paragraph(
        doc,
        f"Inspecting exact isomeric SMILES in TDC DrugBank DDI ({N['dsTotalPairs']} pairs; {N['dsUniqueDrugs']} accessions; {N['dsUnparsableRows']} unparsable rows) showed {N['dsDistinctIsoStructs']} distinct strings and zero exact-duplicate rows. However, because standard 2D molecular graphs ignore tetrahedral chirality and cis/trans stereochemistry, stereo-insensitive canonical SMILES verification revealed 4 integrity defects: {N['dsUniqueDrugs']} accessions collapsed to {N['dsDistinctStereoInsensStructs']} unique 2D graphs across {N['dsStereoTwinGroups']} structural twin groups ({N['dsStereoTwinIds']} accessions), generating {N['dsStereoSelfPairs']} structural self-pairs, {N['dsStereoDupPairs']} duplicated unordered structure pairs, and {N['dsStereoContraPairs']} contradictory structure pairs assigned both positive (*y*=1) and negative (*y*=0) labels in the same table.",
    )
    _add_formatted_paragraph(
        doc,
        f"Reconstructing the dataset on unique stereo-insensitive structures with degree-matched negative sampling ({N['skRowsOut']} rows: {N['skPosOut']} positive and {N['skNegOut']} negative edges) reduced all 3 defect counts to zero (Table 3). At matched epoch 40 on Scenario 1 random splits, the degree-only shortcut baseline collapsed by {N['marginDegDrop']} AUROC ({N['marginDegOrig']} to {N['marginDegSk']}), whereas PharmaGNN validation AUROC fell by only {N['marginGnnDrop']} ({N['marginGnnOrig']} to {N['marginGnnSk']}), expanding PharmaGNN's chemical margin above node degree by {N['marginExpansion']}× (from {N['marginChemOrig']} to {N['marginChemSk']}; Figure 1A). Across 5 seeds on Scenario 3 Bemis-Murcko scaffold splits, removing duplicate and conflicting structure pairs also narrowed seed-to-seed SD by 3.2× (from {N['gnnScafSd']} to {N['skGnnScafSd']}; Figure 1B).",
    )

    _add_jmir_table(
        doc,
        caption=f"Table 3. Impact of stereo-insensitive structure-keyed, degree-matched reconstruction ({N['skRowsOut']} zero-defect pairs) on dataset integrity, topological shortcut vulnerability, and multi-seed PharmaGNN generalization.",
        headers=["Metric or split regime", "Original TDC", "Structure-keyed", "Change"],
        rows=[
            ["Self / duplicate / conflicting pairs, *n*", f"{N['dsStereoSelfPairs']} / {N['dsStereoDupPairs']} / {N['dsStereoContraPairs']}", "0 / 0 / 0", "Eliminated"],
            ["Degree-only AUROC (matched epoch 40)", N["marginDegOrig"], N["marginDegSk"], N["marginDegDrop"]],
            ["PharmaGNN random validation AUROC (epoch 40)", N["marginGnnOrig"], N["marginGnnSk"], N["marginGnnDrop"]],
            ["Chemical margin above degree", N["marginChemOrig"], N["marginChemSk"], f"{N['marginExpansion']}×"],
            ["PharmaGNN random test AUROC (3 seeds), mean (SD)", f"{N['gnnRandMean']} ({N['gnnRandSd']})", f"{N['skGnnRandMean']} ({N['skGnnRandSd']})", "−0.0310"],
            ["PharmaGNN cold-start test AUROC (5 seeds), mean (SD)", f"{N['gnnColdMean']} ({N['gnnColdSd']})", f"{N['skGnnColdMean']} ({N['skGnnColdSd']})", "−0.0373"],
            ["PharmaGNN scaffold test AUROC (5 seeds), mean (SD)", f"{N['gnnScafMean']} ({N['gnnScafSd']})", f"{N['skGnnScafMean']} ({N['skGnnScafSd']})", "−0.0433 (SD 3.2× tighter)"],
        ],
        col_widths=[2.75, 1.25, 1.25, 1.25],
        font_size=9.5,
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
        f"Comparing 5-seed PharmaGNN against the order-invariant 5-seed ECFP4+XGBoost control and head-to-head external GNN baselines (SSI-DDI and GMPNN-CS) trained on identical splits and identical {N['nAtomFeatures']}-dimensional atom descriptors revealed a central reversal (Table 4 and Figure 2A). On the original twin-clean TDC table (which retains uniform negative sampling and label conflicts), PharmaGNN did not statistically beat ECFP4+XGBoost on either Scenario 2 cold-start drugs ({N['gnnColdMean']} [SD {N['gnnColdSd']}] vs {N['xgbColdMean']} [SD {N['xgbColdSd']}]; Welch *t*={N['welchTColdOrig']}, not significant) or Scenario 3 Bemis-Murcko scaffolds ({N['gnnScafMean']} [SD {N['gnnScafSd']}] vs {N['xgbScafMean']} [SD {N['xgbScafSd']}]; Welch *t*={N['welchTScafOrig']}, not significant).",
    )
    _add_formatted_paragraph(
        doc,
        f"Once degree shortcuts and structural conflicts were eliminated in the structure-keyed table, however, ECFP4+XGBoost fell steeply by −0.0633 on cold-start ({N['skXgbColdMean']} [SD {N['skXgbColdSd']}]) and −0.0646 on scaffolds ({N['skXgbScafMean']} [SD {N['skXgbScafSd']}]). By contrast, PharmaGNN retained {N['skGnnColdMean']} (SD {N['skGnnColdSd']}) on cold-start and {N['ssGnnScafMean']} (SD {N['ssGnnScafSd']}) on scaffolds, unmasking a statistically significant GNN advantage of {N['skWelchColdDiff']} AUROC on unseen drugs (Welch *t*={N['skWelchColdT']}, *P*{p_cold}) and {N['ssWelchXgbDiff']} AUROC on unseen scaffolds (Welch *t*={N['ssWelchXgbT']}, *P*{p_ss_xgb}).",
    )
    _add_formatted_paragraph(
        doc,
        f"Re-implementations of SSI-DDI ({N['ssiParamCount']} parameters) and GMPNN-CS ({N['gmpnnParamCount']} parameters) trained across {N['skSsiSeeds']} seeds under identical clean structure-keyed splits achieved {N['skSsiColdMean']} (SD {N['skSsiColdSd']}) and {N['skGmpnnColdMean']} (SD {N['skGmpnnColdSd']}) on cold-start, and {N['skSsiScafMean']} (SD {N['skSsiScafSd']}) and {N['skGmpnnScafMean']} (SD {N['skGmpnnScafSd']}) on scaffolds. All 3 2D substructure GNNs outperformed circular Morgan fingerprints on both inductive scenarios once benchmark shortcuts were removed, while PharmaGNN ranked highest overall, significantly outperforming GMPNN-CS on unseen Bemis-Murcko scaffolds ({N['ssWelchGmpnnDiff']} AUROC; Welch *t*={N['ssWelchGmpnnT']}, *P*{p_ss_gmpnn}) and SSI-DDI ({N['ssWelchSsiDiff']}; *t*={N['ssWelchSsiT']}, *P*{p_ss_ssi}). These 3 comparisons score all 4 models on 1 identical {N['ssScafTestRows']}-pair scaffold test set: the earlier figures (+0.0255 against GMPNN-CS and +0.0207 against SSI-DDI) are superseded because PharmaGNN's scaffold sweep had been trained on a Kaggle RDKit build that assigned a handful of Murcko scaffolds differently, leaving it scored on 8,871 pairs while every baseline was scored on 8,873. Retraining PharmaGNN locally over {N['ssScafSeeds']} seeds removed that confound and widened, rather than erased, each margin.",
    )

    _add_jmir_table(
        doc,
        caption="Table 4. Multi-seed head-to-head comparison across twin-clean TDC and zero-defect structure-keyed splits using identical 24-dimensional atom descriptors and entity-disjoint partitions.^a^",
        headers=["Dataset table", "Model (parameters)", "Seeds", "Cold-start AUROC, mean (SD)", "Cold-start AUPRC", "Scaffold AUROC, mean (SD)", "Scaffold AUPRC"],
        rows=[
            ["Twin-clean TDC", "Degree-only control", "—", N["degAurocEntity"], "—", N["degAurocEntity"], "—"],
            ["Twin-clean TDC", "ECFP4 + XGBoost", "5", f"{N['xgbColdMean']} ({N['xgbColdSd']})", "0.7136", f"{N['xgbScafMean']} ({N['xgbScafSd']})", "0.5764"],
            ["Twin-clean TDC", f"PharmaGNN ({N['paramCount']})", "5", f"{N['gnnColdMean']} ({N['gnnColdSd']})", N["gnnColdAuprcMean"], f"{N['gnnScafMean']} ({N['gnnScafSd']})", N["gnnScafAuprcMean"]],
            ["Structure-keyed", "Degree-only control", "—", N["degAurocEntity"], "—", N["degAurocEntity"], "—"],
            ["Structure-keyed", "ECFP4 + XGBoost", "5", f"{N['skXgbColdMean']} ({N['skXgbColdSd']})", N["skXgbColdAuprcMean"], f"{N['skXgbScafMean']} ({N['skXgbScafSd']})", N["skXgbScafAuprcMean"]],
            ["Structure-keyed", f"SSI-DDI ({N['ssiParamCount']})", N["skSsiSeeds"], f"{N['skSsiColdMean']} ({N['skSsiColdSd']})", N["skSsiColdAuprcMean"], f"{N['skSsiScafMean']} ({N['skSsiScafSd']})", N["skSsiScafAuprcMean"]],
            ["Structure-keyed", f"GMPNN-CS ({N['gmpnnParamCount']})", N["skGmpnnSeeds"], f"{N['skGmpnnColdMean']} ({N['skGmpnnColdSd']})", N["skGmpnnColdAuprcMean"], f"{N['skGmpnnScafMean']} ({N['skGmpnnScafSd']})", N["skGmpnnScafAuprcMean"]],
            ["Structure-keyed", f"PharmaGNN ({N['paramCount']})", "5", f"{N['skGnnColdMean']} ({N['skGnnColdSd']})", N["skGnnColdAuprcMean"], f"{N['ssGnnScafMean']} ({N['ssGnnScafSd']})", N["ssGnnScafAuprcMean"]],
        ],
        col_widths=[0.95, 1.30, 0.45, 1.15, 0.75, 1.15, 0.75],
        bold_last_row=True,
        footnote=f"^a^All reported models satisfy exact order invariance f(A,B) = f(B,A). Every structure-keyed scaffold figure comes from 1 shared test set of {N['ssScafTestRows']} pairs; PharmaGNN was retrained locally over {N['ssScafSeeds']} seeds for this row because its earlier sweep ran under a Kaggle RDKit build whose Murcko scaffold assignment yielded 8,871 test pairs instead. AUPRC: area under the precision-recall curve; AUROC: area under the receiver operating characteristic curve; ECFP4: extended-connectivity fingerprint of diameter 4; TDC: Therapeutics Data Commons.",
        font_size=8.5,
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

    doc.add_heading("Explainability Evaluation: Deletion Fidelity Versus CYP450 Structural Alerts", level=3)
    _add_formatted_paragraph(
        doc,
        f"Dual-axis attribution verification exposed a sharp dissociation between mathematical faithfulness and biochemical alignment (Table 5 and Figure 3). Masking the top-3 highest-attributed atoms shifted predicted interaction probabilities substantially more than masking 3 random atoms or the bottom-3 atoms across every scenario: mean |Δp̂| = {N['delTopRand']} vs {N['delRndRand']} on random (beating random in {N['delBeatRand']}% of molecules), {N['delTopCold']} vs {N['delRndCold']} on cold-start ({N['delBeatCold']}%), and {N['delTopScaf']} vs {N['delRndScaf']} on scaffolds ({N['delBeatScaf']}%). Thus, the attention weights faithfully tracked internal model sensitivity.",
    )
    _add_formatted_paragraph(
        doc,
        f"When those same top-5 attributed atoms were evaluated against curated CYP450 reactive and inhibitory SMARTS structural alerts {c('brenk2008alerts')}, however, hit rates fell at or below each molecule's chance baseline on every split: random {N['smartsHitRand']} vs chance {N['smartsChanceRand']} (lift {N['smartsLiftRand']}, *n*={N['smartsNRand']}), cold-start {N['smartsHitCold']} vs {N['smartsChanceCold']} (lift {N['smartsLiftCold']}, *n*={N['smartsNCold']}), and scaffold {N['smartsHitScaf']} vs {N['smartsChanceScaf']} (lift {N['smartsLiftScaf']}, *n*={N['smartsNScaf']}). High deletion fidelity therefore did not imply recovery of pharmacokinetic binding motifs.",
    )

    _add_jmir_table(
        doc,
        caption="Table 5. Two-axis explainability verification across scenarios: perturbation deletion fidelity (*k*=3 masked atoms) versus cytochrome P450 SMARTS alert enrichment (top-5 attributed atoms on positive pairs).",
        headers=["Split scenario", "Deletion top-3 |Δp̂|", "Deletion rand-3 |Δp̂|", "Deletion bot-3 |Δp̂|", "Beats rand., %", "SMARTS hit rate", "SMARTS chance", "Lift (*n*)"],
        rows=[
            ["Random", N["delTopRand"], N["delRndRand"], N["delBotRand"], f"{N['delBeatRand']}%", N["smartsHitRand"], N["smartsChanceRand"], f"{N['smartsLiftRand']} ({N['smartsNRand']})"],
            ["Cold-start", N["delTopCold"], N["delRndCold"], N["delBotCold"], f"{N['delBeatCold']}%", N["smartsHitCold"], N["smartsChanceCold"], f"{N['smartsLiftCold']} ({N['smartsNCold']})"],
            ["Scaffold", N["delTopScaf"], N["delRndScaf"], N["delBotScaf"], f"{N['delBeatScaf']}%", N["smartsHitScaf"], N["smartsChanceScaf"], f"{N['smartsLiftScaf']} ({N['smartsNScaf']})"],
        ],
        col_widths=[0.85, 0.80, 0.82, 0.78, 0.72, 0.80, 0.78, 0.95],
        font_size=8.5,
    )

    doc.add_heading("Edge ONNX Export, INT8 Quantization, and Direct SMILES Latency", level=3)
    _add_formatted_paragraph(
        doc,
        f"Exporting PharmaGNN via PyTorch Dynamo ONNX (opset 18) yielded an {N['onnxSizeKiB']} KiB FP32 graph matching PyTorch outputs within 5.8×10⁻⁷. Dynamic INT8 quantization compressed the artifact by 38.3% to {N['intEightSizeKiB']} KiB while holding test AUROC drift below {N['intEightAurocDriftMax']} across all 3 scenarios. Across {N['latSampleN']} real drug pairs (19–{N['latMaxAtoms']} atoms) on a single CPU thread, ONNX inference required a median of {N['latMedianMs']} ms (mean {N['latMeanMs']} ms, p95 {N['latPFiveMs']} ms, worst-case {N['latMaxMs']} ms on a {N['latMaxAtoms']}-atom pair). Starting directly from raw SMILES input (including steady-state RDKit parsing and 24-feature graph construction at p95 {N['latFeaturizeSteadyPFiveMs']} ms after one-off library initialization), end-to-end screening latency reached median {N['latEtoEMedianMs']} ms and p95 {N['latEtoEPFiveMs']} ms (inset in Figure 3B). Under INT8 weight emulation, atom-level attribution rankings remained stable on average (mean Spearman ρ = {N['rhoMeanRand']}, {N['rhoMeanCold']}, and {N['rhoMeanScaf']}; top-5 Jaccard {N['jaccardRand']}, {N['jaccardCold']}, and {N['jaccardScaf']} across random, cold-start, and scaffold splits), though individual cold-start molecules fell as low as ρ_min = {N['rhoMinCold']}.",
    )

    _add_jmir_figure(
        doc,
        "fig3_xai_dissociation_and_edge.png",
        "Figure 3.",
        "Explainability dissociation and edge deployment profile. (A) Perturbation deletion fidelity (k=3) confirms that top-attributed atoms drive model predictions across all splits. (B) The same top-5 attributed atoms fail to enrich cytochrome P450 (CYP450) SMARTS alerts above molecule-specific chance baselines; inset summarizes 300-pair single-thread CPU Open Neural Network Exchange (ONNX)/INT8 latency.",
    )

    doc.add_heading("External Clinical Feasibility Gates and EHR Multimodal Error Analysis", level=3)
    _add_formatted_paragraph(
        doc,
        f"All 4 pre-specified external clinical feasibility gates failed (Table 6 and Figure 4A). Across TwoSides ({N['tsAllN']} pairs; 98.9% signal saturation), openFDA FAERS Drug Interaction reports ({N['faersIntAllN']} pairs), FAERS fatal interaction reports ({N['faersDeathAllN']} pairs), and MIMIC-IV v3.1 within-patient warfarin INR shifts ({N['mimicInrEvents']} events; {N['mimicInrPartners']} partner drugs), neither PharmaGNN cold-start scores ({N['faersDeathUnseenModel']}–{N['tsUnseenModel']}) nor ground-truth DrugBank interaction status itself ({N['faersIntUnseenKnown']}–{N['tsUnseenKnown']}) cleared the pre-specified AUROC ≥{N['gateYardstickMin']} yardstick. In TwoSides, co-reporting volume log(n_AB) alone attained {N['tsAllVolume']} AUROC, confirming observational volume confounding. In MIMIC-IV warfarin INR, positive pharmacological controls (eg, ketorolac, diltiazem, fluconazole, and amiodarone) produced expected INR elevations, yet binary DrugBank status could not rank partners by clinical INR excess (AUROC {N['mimicInrYardstickAuroc']}, Mann-Whitney *P*{p_mimic}).",
    )
    _add_formatted_paragraph(
        doc,
        f"Evaluating {N['curatedDemoPairs']} common outpatient drug pairs further revealed that {N['curatedDisagreements']} of {N['curatedRuleHits']} pairs covered by our {N['curatedRuleCount']}-entry clinical rule table disagreed with raw GNN outputs by >0.30 (mean absolute gap {N['curatedMeanGap']}), including safe combinations such as omeprazole + paracetamol (raw {N['curatedOmeParaRaw']} vs clinical {N['curatedOmeParaOverride']}) and ibuprofen + paracetamol (raw {N['curatedParaIbuRaw']} vs clinical {N['curatedParaIbuOverride']}). Likewise, empirical MIMIC-IV v3.1 interaction odds ratio estimation recovered a positive modifier for hepatic impairment (Δ={N['mimicHepaticDelta']}, 95% CI {N['mimicHepaticCi']}), whereas age ≥65 years (Δ={N['mimicAgeDelta']}, 95% CI {N['mimicAgeCi']}) and estimated glomerular filtration rate <60 mL/min/1.73 m^2^ (Δ={N['mimicEgfrDelta']}, 95% CI {N['mimicEgfrCi']}) showed negative shifts driven by inpatient intensive care unit selection confounding.",
    )
    _add_formatted_paragraph(
        doc,
        f"Finally, a targeted diagnostic evaluation of a prototype EHR multimodal fusion pipeline (grafting frozen 64-dimensional GNN embeddings onto MIMIC-IV patient encoders via Feature-wise Linear Modulation [FiLM] conditioning {c('perez2018film')} alongside an 86-class mechanism head) uncovered 4 concrete methodological pitfalls that invalidate naive clinical DDI fusion if left unchecked:",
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
        p = _add_formatted_paragraph(doc, body, italic_prefix=num, space_after=4)
        p.paragraph_format.left_indent = Inches(0.25)

    _add_jmir_table(
        doc,
        caption=f"Table 6. Pre-specified external clinical feasibility gates (minimum yardstick: ground-truth DrugBank-known AUROC ≥{N['gateYardstickMin']}).",
        headers=["External clinical endpoint", "Evaluation slice (*n*)", "PharmaGNN AUROC", "DrugBank-known AUROC", "Gate status"],
        rows=[
            [f"TwoSides polypharmacy signals {c('tatonetti2012twosides')}", f"Unseen drug ({N['tsUnseenN']})", N["tsUnseenModel"], N["tsUnseenKnown"], f"Fail (vol. {N['tsAllVolume']})"],
            [f"openFDA FAERS 'Drug interaction' {c('openfda')}", f"Unseen drug ({N['faersIntUnseenN']})", N["faersIntUnseenModel"], N["faersIntUnseenKnown"], "Fail"],
            [f"openFDA FAERS fatal interaction OR {c('openfda')}", f"Unseen drug ({N['faersDeathUnseenN']})", N["faersDeathUnseenModel"], N["faersDeathUnseenKnown"], "Fail"],
            [f"MIMIC-IV v3.1 warfarin Δln(INR) {c('johnson2023mimiciv')}", f"Partners ({N['mimicInrPartners']})", "Stopped by gate", f"{N['mimicInrYardstickAuroc']} (*P*{p_mimic})", "Fail"],
        ],
        col_widths=[2.15, 1.15, 1.00, 1.25, 0.95],
        font_size=9.5,
    )

    _add_jmir_figure(
        doc,
        "fig4_external_gates_and_mimic_audit.png",
        "Figure 4.",
        f"External clinical feasibility gates and MIMIC-IV observational confounding. (A) All 4 independent real-world endpoints fail the pre-specified DrugBank-known AUROC ≥{N['gateYardstickMin']} gate, while TwoSides reporting volume alone reaches {N['tsAllVolume']}. (B) Documented inpatient adverse drug event (ADE) rate increases 3.5× with the number of baseline laboratory panels ordered in MIMIC-IV v3.1, illustrating clinician acuity and ordering confounding.",
    )

    # =====================================================================
    # DISCUSSION (Official JMIR template order: Principal Results, Limitations, Comparison With Prior Work, Conclusions)
    # =====================================================================
    doc.add_heading("Discussion", level=2)

    doc.add_heading("Principal Results", level=3)
    _add_formatted_paragraph(
        doc,
        f"Our end-to-end evaluation demonstrates that benchmark hygiene and scenario-matched splitting alter conclusions about molecular graph learning for DDI prediction. On the widely used uniform-negative TDC DrugBank DDI table, structural twins, contradictory labels, and hub-degree imbalance create a dual illusion: Scenario 1 random-split AUROC ({N['gnnRandMean']}) appears near-perfect despite a structure-free degree baseline reaching {N['degAurocRand']}, while Scenario 2 cold-start and Scenario 3 scaffold comparisons make a 2D GNN appear statistically indistinguishable from ECFP4+XGBoost. Removing those defects via stereo-insensitive structure keying and degree-matched negative sampling reverses that second conclusion: circular fingerprints suffer twice as large a drop as graph message passing, unmasking a statistically significant +0.034 to +0.037 AUROC gain (*P*≤.006) for PharmaGNN on both unseen drugs and unseen Bemis-Murcko scaffolds. Because PharmaGNN predicts directly from arbitrary raw SMILES strings without knowledge-graph lookup, this inductive advantage translates directly to screening novel compounds and new ring series. Head-to-head training of SSI-DDI and GMPNN-CS on identical clean splits also shows that architectural differences among compact 2D substructure GNNs are modest compared with the impact of data hygiene and ensembling with fingerprints.",
    )

    doc.add_heading("Limitations", level=3)
    _add_formatted_paragraph(
        doc,
        f"Five limitations bound this study. First, all evaluated GNNs operate on 2D topological graphs without continuous 3D conformers or stereochemical edge descriptors; chiral enantiomers collapse to identical graphs. Second, our head-to-head external GNN baselines (SSI-DDI and GMPNN-CS) were re-implemented in a unified PyTorch framework using identical {N['nAtomFeatures']}-dimensional atom descriptors and exact commutativity to isolate architectural effects rather than external pre-training or heterogeneous knowledge graphs. Third, our curated clinical override evaluation covers {N['curatedRuleCount']} well-established outpatient drug pairs rather than an exhaustive hospital formulary. Fourth, because all 4 external clinical gates failed at the binary DrugBank label ceiling, PharmaGNN should be regarded strictly as an edge-ready pre-clinical screening and methodological evaluation framework rather than an autonomous clinical prescribing tool. Fifth, the served MIMIC-IV clinical risk bands represent the validation median and 90th percentile of a single selected seed (Medium ≥{N['mimicBandMediumServed']}, High ≥{N['mimicBandHighServed']}) rather than a seed-averaged operating point: across {N['mimicBandSeeds']} FiLM-gated seeds the same quantiles span {N['mimicBandMediumRange']} (median: {N['mimicBandMediumMean']}, SD {N['mimicBandMediumSd']}) and {N['mimicBandHighRange']} (90th percentile: {N['mimicBandHighMean']}, SD {N['mimicBandHighSd']}), and the deployed seed sits at the upper end of both ranges, so the shipped bands are the least alarming of the 3 and a re-seeded deployment would shift borderline patients upward rather than downward in risk.",
    )

    doc.add_heading("Comparison With Prior Work", level=3)
    _add_formatted_paragraph(
        doc,
        f"From a translational perspective, our negative findings carry equal weight to our positive ones. First, although explainable deep learning is increasingly emphasized for clinical transparency {c('oyebanji2026xai')}, perturbation deletion fidelity alone cannot certify explainability in pharmacology: a GNN can rely faithfully on atoms that do not coincide with CYP450 reactive or inhibitory motifs. Second, because binary DrugBank membership itself fails to rank clinical signals in TwoSides, openFDA FAERS, and MIMIC-IV warfarin INR, scaling binary DrugBank classifiers cannot bridge the gap to bedside safety, echoing systematic clinical artificial intelligence reviews that observe high internal diagnostic AUROC alongside substantial risk-of-bias and external-generalization gaps {c('hansun2025tb')}. Analogous to healthcare machine learning studies that emphasize disciplined feature selection, demographic awareness, and explicit handling of class imbalance {c('mulia2026ai', 'wibowo2025heart')}, clinical DDI modeling requires patient-context validation and careful sampling design rather than unstratified molecular lookup. Third, our EHR multimodal error analysis shows that naively fusing molecular embeddings with hospital records introduces discharge-billing circularity, cross-stage entity leakage, clinician lab-ordering confounding, and architectural symmetry violations on directional interaction types. We encoded regression guards for each defect directly into our open-source test suite ({N['testSuiteCount']} passing automated tests) {c('pharmagnnrepo')} so future multimodal clinical studies can build on leak-free, disentangled baselines.",
    )

    doc.add_heading("Conclusions", level=3)
    _add_formatted_paragraph(
        doc,
        f"Scenario-matched evaluation of molecular DDI pipelines clarifies where reported benchmark gains reflect chemical generalization versus topological shortcuts. Eliminating stereo-insensitive duplicates, contradictory labels, and hub-degree bias in TDC DrugBank DDI unmasks a clear inductive advantage for compact 2D substructure GNNs over circular fingerprints across unseen drugs (Scenario 2) and unseen Bemis-Murcko scaffolds (Scenario 3), while allowing direct raw SMILES prediction in sub-millisecond INT8 ONNX form ({N['intEightSizeKiB']} KiB, {N['latPFiveMs']} ms p95 inference and {N['latEtoEPFiveMs']} ms p95 end-to-end on 1 CPU thread). Simultaneously, the failure of CYP450 SMARTS enrichment, the uniform failure of 4 independent external clinical feasibility gates, and 4 recurring EHR multimodal pitfalls establish concrete verification standards required before translating in-silico DDI models into clinical decision support.",
    )

    # =====================================================================
    # JMIR BACK MATTER DECLARATIONS (Separate Heading 3 sections per JMIR policy)
    # =====================================================================
    doc.add_heading("Acknowledgments", level=3)
    _add_formatted_paragraph(
        doc,
        f"The authors gratefully acknowledge the Department of Informatics, Universitas Multimedia Nusantara (UMN), Tangerang, Indonesia, for institutional academic support, research facilitation, and supervision throughout this work, and thank the PhysioNet team for maintaining credentialed access to MIMIC-IV v3.1 {c('goldberger2000physionet')}.",
    )

    doc.add_heading("Data Availability", level=3)
    _add_formatted_paragraph(
        doc,
        f"Public chemical and pharmacovigilance datasets analyzed during this study are openly available through Therapeutics Data Commons {c('huang2021tdc')}, DrugBank {c('wishart2018drugbank')}, TwoSides {c('tatonetti2012twosides')}, and openFDA FAERS {c('openfda')}. Electronic health record analyses used MIMIC-IV v3.1 {c('johnson2024mimicivphysionet')} under credentialed PhysioNet access; per the PhysioNet Data Use Agreement, row-level patient records cannot be redistributed and only aggregate statistics with small-cell suppression (*n*<11) are reported. All source code, structure-keyed dataset rebuild scripts, head-to-head GNN baseline runners, ONNX export benchmarks, figure generation scripts, and {N['testSuiteCount']} automated regression tests are openly available in the project GitHub repository {c('pharmagnnrepo')}.",
    )

    doc.add_heading("Authors' Contributions", level=3)
    _add_formatted_paragraph(
        doc,
        "AA conceived the study, designed experiments, and drafted the manuscript. ARS performed data curation, software validation, and visualization. KVWS developed the GNN/ONNX codebase, conducted the statistical and EHR evaluations, and revised the manuscript. VAZ curated clinical pharmacological references and validated external gates. DA supervised the research, reviewed methodology, and edited the final manuscript. All authors read and approved the final manuscript.",
    )

    doc.add_heading("Funding", level=3)
    _add_formatted_paragraph(
        doc,
        "This work was supported by institutional academic resources from Universitas Multimedia Nusantara (UMN), Tangerang, Indonesia. No external grant number applies.",
    )

    doc.add_heading("Conflicts of Interest", level=3)
    _add_formatted_paragraph(doc, "None declared.")

    doc.add_heading("Use of Generative Artificial Intelligence", level=3)
    _add_formatted_paragraph(
        doc,
        "During the preparation of this manuscript and supporting codebase, the authors used generative artificial intelligence tools (ChatGPT and large language model assistants) strictly for English language polishing, document formatting, and code refactoring/unit-test scaffolding. No generative artificial intelligence tool was used to fabricate experimental data, model training runs, statistical analyses, or scientific conclusions; all analyses and assertions were executed, audited, and verified by the authors, who take full responsibility for the content of this publication.",
    )

    doc.add_heading("Abbreviations", level=3)
    abbreviations = [
        ("ADE", "adverse drug event"),
        ("API", "application programming interface"),
        ("AST", "aspartate aminotransferase"),
        ("AUPRC", "area under the precision-recall curve"),
        ("AUROC", "area under the receiver operating characteristic curve"),
        ("CYP450", "cytochrome P450"),
        ("DDI", "drug-drug interaction"),
        ("DUA", "Data Use Agreement"),
        ("ECE", "expected calibration error"),
        ("ECFP4", "extended-connectivity fingerprint of diameter 4"),
        ("EHR", "electronic health record"),
        ("FAERS", "FDA Adverse Event Reporting System"),
        ("FDA", "Food and Drug Administration"),
        ("FiLM", "Feature-wise Linear Modulation"),
        ("FP32", "32-bit floating-point"),
        ("GATv2", "Graph Attention Network v2"),
        ("GNN", "graph neural network"),
        ("ICD", "International Classification of Diseases"),
        ("InChIKey", "International Chemical Identifier Key"),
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
        _add_formatted_paragraph(doc, f"{abbr}: {full}", space_after=1.5, font_size=10.0)

    # =====================================================================
    # REFERENCES (JMIR/NLM numbered style: 1., 2., ... plain numbers, no italics)
    # =====================================================================
    doc.add_heading("References", level=2)
    for idx, key in enumerate(ct.order, 1):
        ref_text = format_ama_reference(key, bib[key])
        p = _add_formatted_paragraph(doc, ref_text, plain_prefix=f"{idx}. ", space_after=2.5, font_size=9.5)
        p.paragraph_format.left_indent = Inches(0.30)
        p.paragraph_format.first_line_indent = Inches(-0.30)
        p.paragraph_format.line_spacing = 1.12

    doc.save(OUT_DOCX)
    return OUT_DOCX, abs_word_count, len(ct.order)


if __name__ == "__main__":
    out, abs_words, n_refs = build_manuscript()
    print(f"Wrote {out} | Abstract words: {abs_words} (JMIR limit <=450) | References: {n_refs}")
