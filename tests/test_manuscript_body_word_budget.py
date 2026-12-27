"""Ratchet on the JMIR manuscript's body length.

JMIR Bioinformatics and Biotechnology asks Original Papers to stay near 10,000
body words. This manuscript is over that, which is a judgement call for the
authors rather than a defect, so the guard pins the current figure instead of
the guideline: the body may shrink freely but may not grow, and once it reaches
the guideline the ceiling has to come down with it. Either way the number lands
in SUBMISSION_FORM.md on every build, so nobody learns about it from a desk
rejection.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JMIR_DIR = ROOT / "paper" / "jmir"
DOCX = JMIR_DIR / "PharmaGNN_JMIR_Bioinformatics_and_Biotechnology.docx"
FORM = JMIR_DIR / "submission_package" / "SUBMISSION_FORM.md"

sys.path.insert(0, str(JMIR_DIR))
from word_count import JMIR_BODY_WORD_GUIDELINE, body_word_count  # noqa: E402

# Tightened 2026-12-26 after trimming the manuscript body below JMIR's guideline.
# Lower this further if the body shrinks; never raise it above 10,000.
BODY_WORD_CEILING = 10_000


@pytest.fixture(scope="module")
def body() -> tuple[int, dict[str, int]]:
    if not DOCX.exists():
        pytest.skip("manuscript not built")
    pytest.importorskip("docx")
    return body_word_count(DOCX)


def test_the_body_never_grows_past_its_recorded_ceiling(body) -> None:
    total, sections = body
    assert total <= BODY_WORD_CEILING, (
        f"body grew to {total} words, past the recorded ceiling of {BODY_WORD_CEILING} "
        f"and {total - JMIR_BODY_WORD_GUIDELINE} over the JMIR guideline. "
        f"Per section: {sections}"
    )


def test_the_ceiling_tightens_once_the_body_meets_the_guideline(body) -> None:
    """A ratchet that stays loose after the work is done stops being a ratchet."""
    total, _ = body
    if total > JMIR_BODY_WORD_GUIDELINE:
        pytest.skip(f"body is still {total - JMIR_BODY_WORD_GUIDELINE} words over")
    assert BODY_WORD_CEILING <= JMIR_BODY_WORD_GUIDELINE, (
        f"the body is now {total} words, within the guideline, so BODY_WORD_CEILING "
        f"should be lowered to {JMIR_BODY_WORD_GUIDELINE} or below"
    )


def test_the_submission_form_states_the_body_length(body) -> None:
    """The point of the guard is that the figure is in front of whoever submits."""
    if not FORM.exists():
        pytest.skip("submission package not built; run make submission")
    total, _ = body
    text = FORM.read_text(encoding="utf-8")
    assert f"## Body length ({total} words; JMIR guideline {JMIR_BODY_WORD_GUIDELINE})" in text, (
        "SUBMISSION_FORM.md no longer reports the body length; rebuild with make submission"
    )
