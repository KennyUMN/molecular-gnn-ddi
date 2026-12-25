"""Body word count for the JMIR manuscript, shared by the builder and its guard.

JMIR Bioinformatics and Biotechnology asks Original Papers to stay near 10,000
words of body text. The count here runs from the Introduction heading to the
Acknowledgments heading, so it excludes the title page, the structured abstract,
the back matter, the reference list, and the tables (python-docx keeps table
cells out of ``document.paragraphs``). Reporting it in SUBMISSION_FORM.md and
pinning it in a test is what makes an overrun visible at build time instead of
at desk rejection.
"""

from __future__ import annotations

from pathlib import Path

JMIR_BODY_WORD_GUIDELINE = 10_000

BODY_START_HEADING = "Introduction"
BODY_END_HEADING = "Acknowledgments"
SECTION_HEADINGS = ("Introduction", "Methods", "Results", "Discussion")


def _heading_index(paragraphs: list[str], heading: str) -> int:
    for i, text in enumerate(paragraphs):
        if text.strip() == heading:
            return i
    raise ValueError(f"heading {heading!r} not found in the manuscript")


def body_word_count(docx_path: str | Path) -> tuple[int, dict[str, int]]:
    """Return (total body words, words per top-level section)."""
    import docx  # imported lazily so the guard can skip when python-docx is absent

    paragraphs = [p.text for p in docx.Document(str(docx_path)).paragraphs]
    start = _heading_index(paragraphs, BODY_START_HEADING)
    end = _heading_index(paragraphs, BODY_END_HEADING)
    bounds = [_heading_index(paragraphs, h) for h in SECTION_HEADINGS] + [end]
    per_section = {
        name: sum(len(t.split()) for t in paragraphs[bounds[i] : bounds[i + 1]])
        for i, name in enumerate(SECTION_HEADINGS)
    }
    return sum(len(t.split()) for t in paragraphs[start:end]), per_section
