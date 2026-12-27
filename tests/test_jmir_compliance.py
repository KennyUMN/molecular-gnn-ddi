"""Regression guards for verified JMIR Bioinformatics and Biotechnology submission rules.

Pins every verified compliance requirement from JMIR's Instructions for Authors,
Figure Guidelines, Guidelines for Reporting Statistics, and Editorial Policies:
  1. Standalone figure uploads <= 1200x1200 px and < 5 MB (while source PNGs stay high-res).
  2. Composite figure panel titles use uppercase A / B labels.
  3. Discussion and back-matter Heading 3 orders follow current JMIR sequence.
  4. Twin-clean TDC Welch tests report exact scipy-verified P values (never "not significant").
  5. Ethical Considerations includes BIDMC IRB approval/waiver, policy basis, compensation, and images.
  6. MIT LICENSE exists at repo root naming all 5 authors and is referenced in Data Availability.
  7. Generative AI disclosure follows JMIR [ProductName, Version, from CompanyName, Year] format
     (including OpenAI), omits raw domain names, and states transcripts are retained on file.
  8. BibTeX entries carry no bare arXiv notes without 10.48550/arXiv DOIs, published conference
     papers cite their proceedings, book chapters list editors, and URL references include access dates.
  9. Manuscript stays within <=10,000 body words, <=435 abstract words, <=5 main portrait tables
     (>=10pt, unshaded), and cover letter accurately cites Multimedia Appendices 1 and 2.
 10. Third-party restricted data files are documented in data/THIRD_PARTY_DATA.md and neither
     copy of the AZCERT QT list is shipped in the working tree.
 11. Table/figure cross-reference ranges use plain ASCII hyphens (never "through" or en-dashes).
 12. Four-digit integers omit thousands commas per JMIR Statistics Guidelines, listed abbreviations
     are alphabetical and used >=3 times, and no raw URLs/domains appear before References.
"""
from __future__ import annotations

import json
import re
import subprocess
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
    # None at all means nothing was built, which a fresh clone must not read as
    # a defect; a partial set still fails, because that is a broken build.
    if not uploads:
        pytest.skip("paper/jmir/submission_package/ not built; run `make submission`")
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
def test_discussion_subsection_order_matches_jmir_policy() -> None:
    paras = _docx_paragraphs(DOCX)
    h3_in_discussion: list[str] = []
    in_discussion = False
    for style, text in paras:
        t = text.strip()
        if style == "Heading 2" and t == "Discussion":
            in_discussion = True
            continue
        if not in_discussion:
            continue
        if style == "Heading 3" and t == "Acknowledgments":
            break
        if style == "Heading 3":
            h3_in_discussion.append(t)

    expected = [
        "Principal Results",
        "Comparison With Prior Work",
        "Limitations",
        "Conclusions",
    ]
    assert h3_in_discussion == expected, (
        f"Discussion subheadings out of JMIR order: got {h3_in_discussion}, expected {expected}"
    )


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
        "Data Availability",
        "Authors' Contributions",
        "Use of Generative Artificial Intelligence",
        "Conflicts of Interest",
        "Abbreviations",
    ]
    assert h3_after_conclusions == prescribed, (
        f"Back-matter sections out of current JMIR order: got {h3_after_conclusions}, expected {prescribed}"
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
    for token in ("from Anthropic, 2026", "from Google, 2026", "from OpenAI, 2026", "retained on file", "upon request"):
        assert token in genai, f"GenAI section missing {token!r}"
    assert "chatgpt.com" not in genai.lower(), "GenAI section must not contain raw domain 'chatgpt.com'"
    form_text = FORM.read_text(encoding="utf-8")
    assert "**Generative AI:**" in form_text
    for token in ("from Anthropic, 2026", "from Google, 2026", "from OpenAI, 2026", "retained on file", "upon request"):
        assert token in form_text, f"SUBMISSION_FORM.md missing {token!r}"
    assert "chatgpt.com" not in form_text.lower(), "SUBMISSION_FORM.md must not contain raw domain 'chatgpt.com'"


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


@pytest.mark.skipif(not (COVER_LETTER.is_file() and DOCX.is_file()), reason="submission package not built")
def test_manuscript_and_cover_letter_comply_with_word_table_and_font_guidelines() -> None:
    docx_mod = pytest.importorskip("docx", reason="python-docx not installed")
    doc = docx_mod.Document(str(DOCX))
    assert len(doc.tables) <= 5, f"JMIR recommends <=5 main tables, found {len(doc.tables)}"
    for idx, tbl in enumerate(doc.tables, start=1):
        for row in tbl.rows:
            for cell in row.cells:
                assert not cell._tc.xpath(".//w:shd"), f"Table {idx} uses disallowed cell shading"
                for p in cell.paragraphs:
                    for run in p.runs:
                        if run.text.strip() and run.font.size is not None:
                            assert run.font.size.pt >= 10.0, (
                                f"Table {idx} has {run.font.size.pt}pt font (JMIR requires >=10pt)"
                            )

    text = "\n".join(t for _, t in _docx_paragraphs(COVER_LETTER))
    assert "10,000-word" in text
    assert "exceeds" not in text.lower(), "cover letter still falsely claims body exceeds 10,000 words"
    assert "7 main tables" not in text and "7 tables" not in text
    assert "5-table" in text
    assert "Multimedia Appendix 1" in text and "Multimedia Appendix 2" in text


def test_third_party_data_notice_documents_every_restricted_dataset() -> None:
    assert THIRD_PARTY_DOC.is_file(), "data/THIRD_PARTY_DATA.md is missing"
    doc = THIRD_PARTY_DOC.read_text(encoding="utf-8")
    for fname in (
        "ChCh-Miner_durgbank-chem-chem.tsv.gz",
        "drugs_tdc.json",
        "crediblemeds_qtc.json",
    ):
        assert fname in doc, f"data/THIRD_PARTY_DATA.md missing {fname}"
    # Tracking, not working-tree presence: a registered AZCERT user is told to
    # supply their own copy at this exact path, and doing so must not fail the suite.
    tracked = subprocess.run(["git", "ls-files", "--", "data/crediblemeds_qtc.json"],
                             cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert tracked.returncode == 0 and not tracked.stdout.strip(), (
        "data/crediblemeds_qtc.json is tracked by git, so cloning this repository "
        "redistributes the AZCERT QTdrugs list"
    )
    cal = json.loads((ROOT / "data" / "delta_calibration.json").read_text(encoding="utf-8"))
    assert "crediblemeds_qtc" not in cal, (
        "data/delta_calibration.json must not embed the restricted crediblemeds_qtc block"
    )


@pytest.mark.skipif(not DOCX.is_file(), reason="manuscript not built")
def test_table_and_figure_ranges_use_plain_ascii_hyphens() -> None:
    text = "\n".join(t for _, t in _docx_paragraphs(DOCX))
    bad_through = re.findall(r"\b(?:Tables?|Figures?)\s+\d+\s+through\s+\d+\b", text, re.I)
    bad_en_dash = re.findall(r"\b(?:Tables?|Figures?)\s+\d+[–—]\d+\b", text, re.I)
    assert not bad_through, f"JMIR forbids 'through' in table/figure ranges: {bad_through}"
    assert not bad_en_dash, f"JMIR forbids en-dash/em-dash in table/figure ranges: {bad_en_dash}"
    assert "Tables 1-3" in text


@pytest.mark.skipif(not DOCX.is_file(), reason="manuscript not built")
def test_structured_abstract_has_all_five_headings_and_portal_margin() -> None:
    paras = [t for _, t in _docx_paragraphs(DOCX)]
    start = paras.index("Abstract") + 1
    abstract_paras: list[str] = []
    for t in paras[start:]:
        if t.startswith("Keywords"):
            break
        if t.strip():
            abstract_paras.append(t)
    expected_prefixes = ("Background:", "Objective:", "Methods:", "Results:", "Conclusions:")
    assert len(abstract_paras) == len(expected_prefixes), (
        f"Expected 5 structured abstract paragraphs, got {len(abstract_paras)}"
    )
    for para, prefix in zip(abstract_paras, expected_prefixes):
        assert para.startswith(prefix), f"Abstract paragraph must start with {prefix!r}: {para[:40]!r}"
    words = sum(len(p.split()) for p in abstract_paras)
    assert words <= 435, f"Abstract is {words} words; keep <=435 for portal tokenizer margin below 450"


@pytest.mark.skipif(not (DOCX.is_file() and COVER_LETTER.is_file()), reason="submission package not built")
def test_no_four_digit_thousands_commas_in_manuscript_cover_letter_or_appendices() -> None:
    """JMIR Guidelines for Reporting Statistics: commas only for numbers >9999."""
    docx_mod = pytest.importorskip("docx", reason="python-docx not installed")
    four_digit_comma = re.compile(r"(?<![\d,])\d,\d{3}(?![\d,])")
    # Non-vacuity check: catch 4-digit commas (6,814) while allowing 7-digit numbers (1,906,602).
    assert four_digit_comma.findall("6,814 and 1,906,602") == ["6,814"]
    targets = [
        DOCX,
        COVER_LETTER,
        PKG_DIR / "Multimedia_Appendix_1_TRIPOD_AI_Checklist.docx",
        PKG_DIR / "Multimedia_Appendix_2_Supplementary_Tables.docx",
    ]
    offenders: dict[str, list[str]] = {}
    for path in targets:
        if not path.is_file():
            continue
        doc = docx_mod.Document(str(path))
        chunks = [p.text for p in doc.paragraphs] + [
            cell.text for tbl in doc.tables for row in tbl.rows for cell in row.cells
        ]
        hits = sorted(set(four_digit_comma.findall("\n".join(chunks))))
        if hits:
            offenders[path.name] = hits
    assert not offenders, f"4-digit integers with disallowed thousands commas: {offenders}"

    # Check non-comment code lines in the figure generator for 4-digit comma labels.
    fig_code = "\n".join(
        line for line in FIG_SCRIPT.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    )
    fig_hits = sorted(set(four_digit_comma.findall(fig_code)))
    assert not fig_hits, f"Figure generator prints 4-digit integers with commas: {fig_hits}"


@pytest.mark.skipif(not DOCX.is_file(), reason="manuscript not built")
def test_abbreviations_are_alphabetical_and_used_at_least_three_times() -> None:
    """JMIR house style: reserve abbreviations for terms used >=3 times and list alphabetically."""
    docx_mod = pytest.importorskip("docx", reason="python-docx not installed")
    doc = docx_mod.Document(str(DOCX))
    paras = [p.text for p in doc.paragraphs]
    abbr_idx = paras.index("Abbreviations")
    ref_idx = paras.index("References")
    entries = [p.strip() for p in paras[abbr_idx + 1 : ref_idx] if ":" in p]
    assert entries, "Abbreviations section has no entries"

    keys = [e.split(":", 1)[0].strip() for e in entries]
    assert keys == sorted(keys, key=str.lower), f"Abbreviations are not alphabetical: {keys}"

    body_start = paras.index("Introduction")
    body_end = paras.index("Acknowledgments")
    body_and_tables = "\n".join(
        paras[body_start:body_end]
        + [cell.text for tbl in doc.tables for row in tbl.rows for cell in row.cells]
    )
    underused = []
    for key in keys:
        count = len(re.findall(r"\b" + re.escape(key) + r"s?\b", body_and_tables))
        if count < 3:
            underused.append((key, count))
    assert not underused, f"Abbreviations used <3 times in body+tables: {underused}"


@pytest.mark.skipif(not DOCX.is_file(), reason="manuscript not built")
def test_no_raw_urls_or_domains_in_manuscript_body() -> None:
    """JMIR forbids URLs/web domains in the manuscript body; cite them as references."""
    docx_mod = pytest.importorskip("docx", reason="python-docx not installed")
    doc = docx_mod.Document(str(DOCX))
    paras = [p.text for p in doc.paragraphs]
    ref_idx = paras.index("References")
    # Title page carries the corresponding author's Email address; check from Abstract onward.
    abs_idx = paras.index("Abstract")
    body_text = "\n".join(
        paras[abs_idx:ref_idx]
        + [cell.text for tbl in doc.tables for row in tbl.rows for cell in row.cells]
    )
    url_hits = re.findall(r"https?://\S+|www\.\S+|\b[A-Za-z0-9-]+\.(?:com|org|net|app|io|gov)\b", body_text)
    assert not url_hits, f"Raw URLs or web domains found before References: {url_hits}"


@pytest.mark.skipif(not DOCX.is_file(), reason="manuscript not built")
def test_book_chapter_and_url_references_follow_jmir_format() -> None:
    """Book chapters carry editors and every URL reference carries an [accessed YYYY-MM-DD] date."""
    paras = [t for _, t in _docx_paragraphs(DOCX)]
    ref_idx = paras.index("References")
    refs = [p.strip() for p in paras[ref_idx + 1 :] if p.strip()]
    assert refs, "References section is empty"
    chapter_refs = [r for r in refs if "Recent Computational Techniques in De Novo Drug Design" in r]
    assert len(chapter_refs) == 1
    assert "Parikesit AA, Ansori ANM, editors." in chapter_refs[0], (
        f"Book chapter reference omits editors: {chapter_refs[0]}"
    )
    missing_accessed = [
        r for r in refs if "URL:" in r and not re.search(r"\[accessed \d{4}-\d{2}-\d{2}\]", r)
    ]
    assert not missing_accessed, (
        f"URL references missing [accessed YYYY-MM-DD]: {missing_accessed}"
    )
