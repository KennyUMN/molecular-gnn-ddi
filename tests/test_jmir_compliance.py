"""Regression guards for verified JMIR Bioinformatics and Biotechnology submission rules.

Pins every verified compliance requirement from JMIR's Instructions for Authors,
Figure Guidelines, Guidelines for Reporting Statistics, and Editorial Policies:
  1. Standalone figure uploads <= 1200x1200 px and < 5 MB (while source PNGs stay high-res).
  2. Composite figure panel titles use uppercase A / B labels.
  3. Back-matter Heading 3 order follows JMIR's prescribed sequence.
  4. Twin-clean TDC Welch tests report exact scipy-verified P values (never "not significant").
  5. Ethical Considerations includes BIDMC IRB approval/waiver, policy basis, compensation, and images.
  6. MIT LICENSE exists at repo root naming all 5 authors and is referenced in Data Availability.
  7. Generative AI disclosure follows JMIR [ProductName, Version, from CompanyName, Year] format
     (including OpenAI) in both the manuscript and SUBMISSION_FORM.md.
  8. BibTeX entries carry no bare arXiv notes without 10.48550/arXiv DOIs, and published conference
     papers cite their proceedings.
  9. Cover letter justifies body length over 10,000 words and asks editor confirmation for 7 tables.
 10. Third-party tracked data files are documented in data/THIRD_PARTY_DATA.md.
 11. Table/figure cross-reference ranges use plain ASCII hyphens (never "through" or en-dashes).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JMIR_DIR = ROOT / "paper" / "jmir"
PKG_DIR = JMIR_DIR / "submission_package"
DOCX = JMIR_DIR / "PharmaGNN_JMIR_Bioinformatics_and_Biotechnology.docx"
COVER_LETTER = PKG_DIR / "Cover_Letter_JMIR_Bioinformatics_and_Biotechnology.docx"
FORM = PKG_DIR / "SUBMISSION_FORM.md"
NUMBERS = JMIR_DIR / "numbers.tex"
BIB = JMIR_DIR / "references.bib"
FIG_SCRIPT = ROOT / "scripts" / "generate_scientific_reports_figures.py"
LICENSE_FILE = ROOT / "LICENSE"
THIRD_PARTY_DOC = ROOT / "data" / "THIRD_PARTY_DATA.md"

FIVE_AUTHORS = (
    "Amanda Aliyah",
    "Aisha Reissani Sopyan",
    "Kenny Valent Winalda Sembiring",
    "Vaurolla Az Zahra",
    "David Agustriawan",
)


def _docx_paragraphs(path: Path) -> list[tuple[str, str]]:
    docx = pytest.importorskip("docx", reason="python-docx not installed")
    return [(p.style.name, p.text) for p in docx.Document(str(path)).paragraphs]


@pytest.mark.skipif(not PKG_DIR.is_dir(), reason="submission_package not built")
def test_standalone_figure_uploads_are_within_1200px_and_5mb() -> None:
    pil = pytest.importorskip("PIL.Image", reason="pillow not installed")
    uploads = sorted(PKG_DIR.glob("Figure*.png"))
    assert len(uploads) == 4, f"expected 4 Figure*.png uploads, found {uploads}"
    for path in uploads:
        with pil.open(path) as img:
            w, h = img.size
            assert w <= 1200 and h <= 1200, f"{path.name} is {w}x{h} (> 1200x1200)"
            assert img.mode == "RGB", f"{path.name} is mode {img.mode}, expected RGB"
        size_bytes = path.stat().st_size
        assert size_bytes < 5 * 1024 * 1024, f"{path.name} is {size_bytes} bytes (>= 5 MB)"


def test_figure_generator_uses_uppercase_panel_labels() -> None:
    src = FIG_SCRIPT.read_text(encoding="utf-8")
    titles = re.findall(r'set_title\(\s*"([^"]+)"', src)
    assert len(titles) == 8, f"expected 8 panel titles, found {len(titles)}"
    for title in titles:
        assert re.match(r"^[A-Z]\s{2}", title), f"panel title must start with uppercase label: {title!r}"


@pytest.mark.skipif(not DOCX.is_file(), reason="manuscript not built")
def test_back_matter_heading_order_matches_jmir_policy() -> None:
    paras = _docx_paragraphs(DOCX)
    h3_after_conclusions: list[str] = []
    seen_conclusions = False
    for style, text in paras:
        t = text.strip()
        if t == "Conclusions":
            seen_conclusions = True
            continue
        if not seen_conclusions:
            continue
        if t == "References":
            break
        if style == "Heading 3":
            h3_after_conclusions.append(t)

    prescribed = [
        "Acknowledgments",
        "Funding",
        "Conflicts of Interest",
        "Data Availability",
        "Authors' Contributions",
        "Abbreviations",
    ]
    absent = [h for h in prescribed if h not in h3_after_conclusions]
    assert not absent, f"Back-matter sections missing entirely: {absent}"
    indices = [h3_after_conclusions.index(h) for h in prescribed]
    assert indices == sorted(indices), (
        f"Back-matter sections out of JMIR order: {h3_after_conclusions}"
    )
    assert "Use of Generative Artificial Intelligence" in h3_after_conclusions
    genai_idx = h3_after_conclusions.index("Use of Generative Artificial Intelligence")
    # GenAI must sit immediately before or after Abbreviations, not between the 5 prescribed sections.
    assert genai_idx >= h3_after_conclusions.index("Authors' Contributions") + 1, (
        f"Use of Generative Artificial Intelligence placed inside core back-matter sections: {h3_after_conclusions}"
    )


def test_twin_clean_welch_p_values_match_scipy_and_no_not_significant_in_docx() -> None:
    scipy_stats = pytest.importorskip("scipy.stats")
    xgb_path = ROOT / "runs_kaggle" / "baseline_ecfp4_xgb_seeds.json"
    if not xgb_path.is_file() or not (ROOT / "runs_kaggle" / "seeds" / "cold_start_s42" / "summary.json").is_file():
        pytest.skip("per-seed twin-clean artifacts absent")

    xgb = json.loads(xgb_path.read_text(encoding="utf-8"))
    numbers_text = NUMBERS.read_text(encoding="utf-8")

    for split, macro in (("cold_start", "welchPColdOrig"), ("scaffold", "welchPScafOrig")):
        gnn_vals = [
            json.loads((ROOT / "runs_kaggle" / "seeds" / f"{split}_s{s}" / "summary.json").read_text(encoding="utf-8"))["test"]["auroc"]
            for s in range(42, 47)
        ]
        xgb_vals = [xgb[split]["per_seed"][str(s)]["auroc"] for s in range(42, 47)]
        p_val = float(scipy_stats.ttest_ind(gnn_vals, xgb_vals, equal_var=False).pvalue)
        m = re.search(r"\\newcommand\{\\" + macro + r"\}\{([^}]+)\}", numbers_text)
        assert m, f"\\{macro} missing from paper/jmir/numbers.tex"
        assert float(m.group(1)) == pytest.approx(p_val, abs=5e-4), (
            f"\\{macro}={m.group(1)} disagrees with scipy Welch P={p_val:.6f}"
        )

    if not DOCX.is_file():
        pytest.skip("manuscript not built")
    full_text = "\n".join(text for _, text in _docx_paragraphs(DOCX))
    assert "not significant" not in full_text.lower(), (
        "Manuscript still prints 'not significant' instead of exact P values"
    )
    assert "P=.28" in full_text and "P=.38" in full_text


@pytest.mark.skipif(not DOCX.is_file(), reason="manuscript not built")
def test_ethical_considerations_covers_irb_policy_compensation_and_images() -> None:
    paras = [text for _, text in _docx_paragraphs(DOCX)]
    idx = paras.index("Ethical Considerations")
    ethics_text = paras[idx + 1]
    assert "Beth Israel Deaconess Medical Center" in ethics_text
    assert "waiver of informed consent" in ethics_text.lower()
    assert "45 CFR 46" in ethics_text or "policy" in ethics_text.lower()
    assert "compensation" in ethics_text.lower()
    assert "identifiable patient images" in ethics_text.lower()


def test_mit_license_exists_names_all_authors_and_is_cited() -> None:
    assert LICENSE_FILE.is_file(), "root LICENSE file is missing"
    lic = LICENSE_FILE.read_text(encoding="utf-8")
    assert "MIT License" in lic
    for author in FIVE_AUTHORS:
        assert author in lic, f"LICENSE missing author {author!r}"
    if not DOCX.is_file():
        pytest.skip("manuscript not built")
    paras = [text for _, text in _docx_paragraphs(DOCX)]
    da_idx = paras.index("Data Availability")
    assert "MIT License" in paras[da_idx + 1]


def test_genai_disclosure_includes_versions_vendors_and_form_answer() -> None:
    if not (DOCX.is_file() and FORM.is_file()):
        pytest.skip("submission bundle not built; run make submission")
    paras = [text for _, text in _docx_paragraphs(DOCX)]
    idx = paras.index("Use of Generative Artificial Intelligence")
    genai = paras[idx + 1]
    for token in ("from Anthropic, 2026", "from Google, 2026", "from OpenAI, 2026"):
        assert token in genai, f"GenAI section missing {token!r}"
    form_text = FORM.read_text(encoding="utf-8")
    assert "**Generative AI:**" in form_text
    for token in ("from Anthropic, 2026", "from Google, 2026", "from OpenAI, 2026"):
        assert token in form_text, f"SUBMISSION_FORM.md missing {token!r}"


def test_references_bib_has_no_bare_arxiv_notes_and_cites_proceedings() -> None:
    text = BIB.read_text(encoding="utf-8")
    blocks = re.split(r"\n(?=@\w+\{)", "\n" + text)
    entries = {}
    for blk in blocks:
        blk = blk.strip()
        m = re.match(r"@(\w+)\{([^,]+),", blk)
        if m:
            entries[m.group(2).strip()] = (m.group(1).lower(), blk)

    for key in ("deac2019mhcaddi", "huang2021tdc", "brody2022gatv2", "velickovic2018gat", "paszke2019pytorch"):
        etype, blk = entries[key]
        assert "10.48550/arXiv." in blk, f"{key} missing arXiv DOI"
        assert "note" not in blk or "arXiv:" not in blk, f"{key} still has bare arXiv note"
    for key in ("huang2021tdc", "brody2022gatv2", "velickovic2018gat", "paszke2019pytorch"):
        etype, blk = entries[key]
        assert etype == "inproceedings", f"{key} should be @inproceedings, got @{etype}"
        assert "booktitle" in blk and "url" in blk, f"{key} missing proceedings booktitle/url"


@pytest.mark.skipif(not COVER_LETTER.is_file(), reason="cover letter not built")
def test_cover_letter_justifies_body_length_and_seven_tables() -> None:
    text = "\n".join(t for _, t in _docx_paragraphs(COVER_LETTER))
    assert "10,000-word" in text
    assert "multiplicity-correction" in text or "multiplicity correction" in text
    assert "7 main tables" in text or "7 tables" in text
    assert "confirm" in text.lower()


def test_third_party_data_notice_documents_every_restricted_dataset() -> None:
    assert THIRD_PARTY_DOC.is_file(), "data/THIRD_PARTY_DATA.md is missing"
    doc = THIRD_PARTY_DOC.read_text(encoding="utf-8")
    for fname in (
        "ChCh-Miner_durgbank-chem-chem.tsv.gz",
        "drugs_tdc.json",
        "crediblemeds_qtc.json",
    ):
        assert fname in doc, f"data/THIRD_PARTY_DATA.md missing {fname}"


@pytest.mark.skipif(not DOCX.is_file(), reason="manuscript not built")
def test_table_and_figure_ranges_use_plain_ascii_hyphens() -> None:
    text = "\n".join(t for _, t in _docx_paragraphs(DOCX))
    bad_through = re.findall(r"\b(?:Tables?|Figures?)\s+\d+\s+through\s+\d+\b", text, re.I)
    bad_en_dash = re.findall(r"\b(?:Tables?|Figures?)\s+\d+[–—]\d+\b", text, re.I)
    assert not bad_through, f"JMIR forbids 'through' in table/figure ranges: {bad_through}"
    assert not bad_en_dash, f"JMIR forbids en-dash/em-dash in table/figure ranges: {bad_en_dash}"
    assert "Tables 2-4" in text
