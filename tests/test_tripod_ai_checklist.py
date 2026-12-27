"""Verification guards for Multimedia Appendix 1 (TRIPOD+AI checklist) and
Multimedia Appendix 2 (Supplementary Tables S1-S2).

Pins four properties so the appendices cannot drift from the manuscript:
  1. Every one of the 27 TRIPOD+AI items (52 sub-items from Collins et al.,
     BMJ 2024;385:e078378) appears in Multimedia_Appendix_1_TRIPOD_AI_Checklist.docx.
  2. Every reported or partially reported item resolves to a real section heading
     and anchor phrase in the built manuscript DOCX and a live page number in
     the rendered PDF proof; every Not applicable item states an explicit reason.
  3. Honest disclosures are preserved (non-applicable human-enrollment items,
     no public registration, no sociodemographic fairness evaluation on MIMIC-IV,
     no clinical model updating after gate failure) — never inflated to "Reported".
  4. Both Multimedia Appendices follow JMIR's supplementary-file rules (no
     manuscript title inside the file, no "Multimedia Appendix N" internal heading,
     and explicit citation of both appendices in the main manuscript).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

docx = pytest.importorskip("docx", reason="python-docx not installed")

ROOT = Path(__file__).resolve().parents[1]
JMIR_DIR = ROOT / "paper" / "jmir"
PKG_DIR = JMIR_DIR / "submission_package"
DOCX = JMIR_DIR / "PharmaGNN_JMIR_Bioinformatics_and_Biotechnology.docx"
PDF = JMIR_DIR / "PharmaGNN_JMIR_Bioinformatics_and_Biotechnology.pdf"
APP1 = PKG_DIR / "Multimedia_Appendix_1_TRIPOD_AI_Checklist.docx"
APP2 = PKG_DIR / "Multimedia_Appendix_2_Supplementary_Tables.docx"

sys.path.insert(0, str(JMIR_DIR))
import build_jmir_docx as manuscript_builder  # noqa: E402
import build_jmir_submission as submission  # noqa: E402
import build_tripod_ai_checklist as checklist  # noqa: E402

EXPECTED_TRIPOD_AI_ITEM_IDS = [
    "1", "2",
    "3a", "3b", "3c", "4",
    "5a", "5b",
    "6a", "6b", "6c",
    "7",
    "8a", "8b", "8c",
    "9a", "9b", "9c",
    "10", "11",
    "12a", "12b", "12c", "12d", "12e", "12f", "12g",
    "13", "14", "15", "16", "17",
    "18a", "18b", "18c", "18d", "18e", "18f",
    "19",
    "20a", "20b", "20c",
    "21", "22",
    "23a", "23b",
    "24", "25", "26",
    "27a", "27b", "27c",
]


def test_tripod_ai_spec_covers_all_52_official_subitems() -> None:
    actual_ids = [item.item for item in checklist.TRIPOD_AI_ITEMS]
    assert actual_ids == EXPECTED_TRIPOD_AI_ITEM_IDS
    assert len(actual_ids) == 52


@pytest.mark.skipif(not (DOCX.is_file() and PDF.is_file()), reason="manuscript DOCX/PDF not built")
def test_every_checklist_item_resolves_to_live_locator_or_reason() -> None:
    pytest.importorskip("pymupdf", reason="pymupdf not installed")
    resolved = checklist.resolve_checklist_rows(docx_path=DOCX, pdf_path=PDF)
    assert len(resolved) == 52

    page_pat = re.compile(r"\(p\. (\d+)\)")
    for entry, locator in resolved:
        assert entry.status in checklist.VALID_STATUSES
        assert len(entry.notes.strip()) >= 20, f"Item {entry.item} lacks an informative note/reason"
        if entry.status in ("Reported", "Partially reported"):
            assert entry.locator_section is not None, f"Item {entry.item} missing locator_section"
            m = page_pat.search(locator)
            assert m and int(m.group(1)) >= 1, f"Item {entry.item} missing resolved PDF page: {locator!r}"
        else:
            assert "not applicable" in entry.notes.lower(), (
                f"Item {entry.item} marked Not applicable without explicit explanation"
            )


def test_honest_non_applicable_and_partial_items_are_not_inflated() -> None:
    by_id = {item.item: item for item in checklist.TRIPOD_AI_ITEMS}
    must_be_na = ("3c", "6a", "6b", "6c", "8b", "8c", "9c", "12f", "14", "19", "20a", "24")
    for item_id in must_be_na:
        assert by_id[item_id].status == "Not applicable", (
            f"TRIPOD+AI item {item_id} must remain honestly marked Not applicable"
        )
    assert by_id["20b"].status == "Partially reported", (
        "Item 20b must remain Partially reported (no full patient demographic table tabulated)"
    )
    assert "no prospective public registration" in by_id["18d"].notes.lower()
    assert "no fairness" in by_id["14"].notes.lower()


@pytest.mark.skipif(not (APP1.is_file() and APP2.is_file() and DOCX.is_file()), reason="submission package not built")
def test_generated_checklist_docx_matches_resolved_rows_and_jmir_rules() -> None:
    pytest.importorskip("pymupdf", reason="pymupdf not installed")
    doc1 = docx.Document(str(APP1))
    assert len(doc1.tables) == 1
    rows = doc1.tables[0].rows
    assert len(rows) == 1 + 52
    rendered_ids = [row.cells[0].text.strip() for row in rows[1:]]
    assert rendered_ids == EXPECTED_TRIPOD_AI_ITEM_IDS

    expected = checklist.resolve_checklist_rows(docx_path=DOCX, pdf_path=PDF)
    for row, (entry, locator) in zip(rows[1:], expected):
        assert row.cells[3].text.strip() == entry.status
        assert locator in row.cells[4].text, (
            f"Checklist DOCX stale at item {entry.item}: expected {locator!r} in {row.cells[4].text!r}"
        )

    # JMIR Multimedia Appendix internal formatting rules: no manuscript title, no "Multimedia Appendix N" heading.
    for path in (APP1, APP2):
        text = "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
        assert submission.TITLE not in text, f"{path.name} must not embed the manuscript title"
        assert not re.search(r"Multimedia Appendix \d", text), (
            f"{path.name} must not number itself as 'Multimedia Appendix N' inside the file"
        )

    # Main manuscript must explicitly cite both Multimedia Appendices.
    main_text = "\n".join(p.text for p in docx.Document(str(DOCX)).paragraphs)
    assert "Multimedia Appendix 1" in main_text
    assert "Multimedia Appendix 2" in main_text


@pytest.mark.skipif(not APP2.is_file(), reason="Multimedia Appendix 2 not built")
def test_supplementary_tables_appendix_carries_literature_and_verbatim_smarts() -> None:
    doc2 = docx.Document(str(APP2))
    assert len(doc2.tables) == 2
    assert len(doc2.tables[0].rows) == 1 + 16  # 15 prior models + PharmaGNN
    assert len(doc2.tables[1].rows) == 1 + 10  # 10 verbatim CYP450 SMARTS patterns
    rendered_smarts = [row.cells[2].text.strip() for row in doc2.tables[1].rows[1:]]
    expected_smarts = [smarts for _, _, smarts in manuscript_builder.cyp_panel(ROOT)]
    assert rendered_smarts == expected_smarts
