"""Guards for the served-scope funnel and the manuscript's paragraph structure.

Both checks exist because of defects found in review: the served training scope
double-counted molecules RDKit cannot key, and one Methods paragraph was passed
as a bold prefix, fusing it onto its neighbour in the rendered DOCX.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCOPE = ROOT / "data" / "served_training_scope.json"
SCOPE_SCRIPT = ROOT / "data" / "build_served_training_scope.py"
NUMBERS = ROOT / "paper" / "jmir" / "numbers.tex"
BUILDER = ROOT / "paper" / "jmir" / "build_jmir_docx.py"
DOCX = ROOT / "paper" / "jmir" / "PharmaGNN_JMIR_Bioinformatics_and_Biotechnology.docx"


@pytest.fixture(scope="module")
def scope() -> dict:
    if not SCOPE.exists():
        pytest.skip("served_training_scope.json not built")
    return json.loads(SCOPE.read_text(encoding="utf-8"))


def test_scope_artifact_is_newer_than_its_builder(scope: dict) -> None:
    assert SCOPE.stat().st_mtime >= SCOPE_SCRIPT.stat().st_mtime


def test_unkeyable_molecules_are_counted_once_each(scope: dict) -> None:
    listed = scope["unkeyable_smiles"]
    assert scope["unparsable_smiles"] == len(listed) == len(set(listed))
    assert all("[Pt]" in smiles for smiles in listed), listed


def test_the_funnel_arithmetic_closes(scope: dict) -> None:
    assert scope["keyable_structures"] - scope["n_skeletons"] == scope["block_collisions"]
    assert scope["block_collisions"] >= 0
    assert scope["n_skeletons"] <= scope["keyable_structures"]


def test_builder_reads_the_funnel_counts_from_the_artifact() -> None:
    source = BUILDER.read_text(encoding="utf-8")
    for macro, key in (
        ("servedScopeUnkeyable", "unparsable_smiles"),
        ("servedScopeCollisions", "block_collisions"),
        ("servedScopeKeyable", "keyable_structures"),
        ("servedScopeSkeletons", "n_skeletons"),
    ):
        assert f'"{macro}": fmt(scope["{key}"])' in source, macro
    assert "servedScopeUnparsable" not in source


@pytest.mark.skipif(not DOCX.exists(), reason="manuscript not built")
def test_no_manuscript_paragraph_is_entirely_bold() -> None:
    docx = pytest.importorskip("docx")
    document = docx.Document(str(DOCX))
    offenders = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if len(text) < 300 or paragraph.style.name.startswith("Heading"):
            continue
        if all(run.bold for run in paragraph.runs if run.text.strip()):
            offenders.append(text[:80])
    assert not offenders, offenders


@pytest.mark.skipif(not DOCX.exists(), reason="manuscript not built")
def test_structured_abstract_stays_within_the_jmir_word_limit() -> None:
    """JMIR caps the structured abstract at 450 words; keep <=435 whitespace
    words for a 15-word buffer against portal tokenizers that split hyphens."""
    docx = pytest.importorskip("docx")
    paragraphs = [p.text for p in docx.Document(str(DOCX)).paragraphs]
    start = paragraphs.index("Abstract") + 1
    body: list[str] = []
    for text in paragraphs[start:]:
        if text.startswith("Keywords"):
            break
        if text.strip():
            body.append(text)
    else:
        pytest.fail("Keywords paragraph not found after the abstract")
    words = sum(len(p.split()) for p in body)
    assert words <= 435, f"structured abstract is {words} words, safety ceiling 435 (JMIR hard limit 450)"
