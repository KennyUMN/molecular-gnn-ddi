"""Guards on the two things a JMIR editor checks before the manuscript reaches a
reviewer: a complete corresponding-author block, plus an ORCID iD and an email for
every author.

All three were carried as bracketed placeholders for weeks. A placeholder that reaches
the editor is a desk rejection, and nothing in the build failed on one, so the
shape of the placeholder is what is pinned here rather than the values.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JMIR_DIR = ROOT / "paper" / "jmir"
DOCX = JMIR_DIR / "PharmaGNN_JMIR_Bioinformatics_and_Biotechnology.docx"
COVER_LETTER = JMIR_DIR / "submission_package" / "Cover_Letter_JMIR_Bioinformatics_and_Biotechnology.docx"

sys.path.insert(0, str(JMIR_DIR))

# Bracketed ALL-CAPS runs of two or more words: [STREET ADDRESS], [DEGREES].
# Single-word brackets are abbreviation expansions the manuscript needs, such as
# [CYP450] and [SMARTS], and "[SD 0.0027]" is a statistic.
PLACEHOLDER = re.compile(r"\[[A-Z][A-Z]+(?:[ ,'-]+[A-Z][A-Z]+)+[^\]]*\]")

CORRESPONDING_FIELDS = ("Corresponding Author", "Phone:", "Email:", "Indonesia")


@pytest.fixture(scope="module")
def title_page() -> str:
    if not DOCX.exists():
        pytest.skip("manuscript not built")
    docx = pytest.importorskip("docx")
    paragraphs = [p.text for p in docx.Document(str(DOCX)).paragraphs]
    end = next(i for i, t in enumerate(paragraphs) if t.strip() == "Abstract")
    return "\n".join(paragraphs[:end])


def test_the_corresponding_author_block_is_complete(title_page: str) -> None:
    missing = [f for f in CORRESPONDING_FIELDS if f not in title_page]
    assert not missing, f"corresponding-author block is missing {missing}"
    assert re.search(r"Email:\s*\S+@\S+\.\S+", title_page), "no email on the title page"
    assert re.search(r"Phone:\s*\+?\d[\d ()-]{6,}", title_page), "no phone on the title page"


def test_the_title_page_carries_no_bracketed_placeholders(title_page: str) -> None:
    left = sorted(set(PLACEHOLDER.findall(title_page)))
    assert not left, f"unresolved placeholders on the title page: {left}"


def test_every_author_has_an_orcid_id() -> None:
    """JMIR requires an iD for all authors before publication, and a missing one
    is invisible until the editor asks for it."""
    from build_jmir_submission import AUTHORS, ORCIDS

    checksum = re.compile(r"^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$")
    missing = [name for name, _ in AUTHORS if name not in ORCIDS]
    assert not missing, f"authors without an ORCID iD: {missing}"
    malformed = [v for v in ORCIDS.values() if not checksum.match(v)]
    assert not malformed, f"malformed ORCID iDs: {malformed}"


def test_every_author_has_a_contact_email() -> None:
    """The submission form rendered "[email]" for 4 of 5 authors for weeks. JMIR
    will not open a submission without one address per author, so an empty cell
    stops the upload rather than surfacing at review."""
    from build_jmir_submission import AUTHORS, CONTACTS_FILE, load_emails

    if not CONTACTS_FILE.is_file():
        pytest.skip(f"{CONTACTS_FILE.name} is untracked and absent on this clone")
    emails = load_emails()
    shaped = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
    missing = [name for name, _ in AUTHORS if name not in emails]
    assert not missing, f"authors without an email: {missing}"
    malformed = sorted(name for name, v in emails.items() if not shaped.match(v))
    assert not malformed, f"authors with a malformed email: {malformed}"


def test_the_submission_form_lists_no_email_placeholder() -> None:
    """The form is what gets read while filling the JMIR wizard, so the guard
    above only helps if the rendered table carries the addresses too."""
    form = JMIR_DIR / "submission_package" / "SUBMISSION_FORM.md"
    if not form.exists():
        pytest.skip("submission package not built; run make submission")
    text = form.read_text(encoding="utf-8")
    assert "[email]" not in text, (
        "SUBMISSION_FORM.md still has an [email] cell; rebuild with make submission"
    )


def test_the_submission_form_publishes_no_private_address() -> None:
    """This file is tracked, so whatever the builder renders into it is published.
    The 4 co-authors gave their personal addresses to JMIR, not to a public
    repository, so only the corresponding author's already-published address may
    appear and the rest must stay a pointer to the untracked local file."""
    import sys

    sys.path.insert(0, str(JMIR_DIR))
    from build_jmir_submission import PUBLIC_EMAILS

    form = JMIR_DIR / "submission_package" / "SUBMISSION_FORM.md"
    if not form.exists():
        pytest.skip("submission package not built; run make submission")
    found = set(re.findall(r"[^@\s|]+@[^@\s|]+\.[A-Za-z]{2,}", form.read_text(encoding="utf-8")))
    leaked = sorted(found - set(PUBLIC_EMAILS.values()))
    assert not leaked, (
        f"{len(leaked)} private address(es) reached the tracked submission form; "
        "they belong in paper/jmir/author_contacts.local.json"
    )


def test_the_cover_letter_states_a_definite_apf_position() -> None:
    """JMIR assesses fee support by staff through a separate application form and
    says editors cannot act on waiver requests, so the letter has to state a
    position rather than ask. A silent or placeholder letter reads as unsettled."""
    if not COVER_LETTER.exists():
        pytest.skip("submission package not built; run make submission")
    docx = pytest.importorskip("docx")
    text = "\n".join(p.text for p in docx.Document(str(COVER_LETTER)).paragraphs)
    assert "[APF STATEMENT" not in text, "the APF placeholder is back in the cover letter"
    apf = [line for line in text.splitlines() if "article processing fee" in line]
    assert apf, "the cover letter says nothing about the article processing fee"
    assert any("covered by" in line or "agree to pay" in line for line in apf), (
        f"the fee sentence names no payer: {apf}"
    )
    # The letter points the editor at Funding for the payer, so the two have to
    # agree. Only the letter is rebuilt by make submission, so they can drift.
    funding = (JMIR_DIR / "build_jmir_docx.py").read_text(encoding="utf-8")
    assert "article processing fee for this publication" in funding, (
        "the cover letter cites the Funding section for the APF payer, but that "
        "section no longer mentions the fee"
    )
