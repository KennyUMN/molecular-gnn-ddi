"""A priority item that calls a document wrong must be able to show it.

Three items in the priority list (4, 10 and 11(i)) kept telling a reader that
some document still put the random split first, still called TwoSides
unimplemented, or still had the seed-bagged model unserved — long after the
fixes had landed in those very files. The report's own action list was the most
out-of-date part of the report, which is worse than a missing item: it sends the
reader to re-do finished work and quietly undercounts what the audit achieved.

Section 10.4 pins the report's numbers to the artifacts that produced them.
This file does the same for its *claims about the repository*: when an item
quotes a phrase as still being present somewhere, the phrase has to be there.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "AUDIT_REPORT.md"

CITATION = re.compile(
    r"`([A-Za-z0-9_./ -]+\.(?:py|md|json|html)):(\d+)(?:-(\d+))?`"
)

# Documents here are regenerated often, so a cited line drifts by a few lines
# without the claim becoming wrong. More slack than this and the citation stops
# being a pointer.
CITATION_SLACK = 3


def _decimal(text):
    """Indonesian decimal commas and English points name the same number."""
    return text.replace(",", ".")

# Phrases the priority list must NOT reattach to a file that no longer earns
# them, keyed by the file and the text that would prove the claim.
RESOLVED_CLAIMS = (
    # Item 4: these tables now lead with the entity splits. The evidence is the
    # live cold-start figure, not a fixed literal: anchoring it to the
    # three-seed 0.7408 made the test fail the moment the five-seed sweep
    # replaced that number, which is a resweep, not a regression in item 4.
    ("MASTER_PROJECT_SPECIFICATION.md", "0.7340", "Random Split"),
    ("archive/progress_deliverables/LAPORAN_PROGRES_IF542_DEEP_LEARNING_PHARMAGNN.md", "0,7340", "Random"),
)


def _report_text():
    return REPORT.read_text(encoding="utf-8")


def _priority_section():
    text = _report_text()
    start = text.index("## 12. Prioritas")
    return text[start:]


def test_the_priority_section_exists():
    assert "## 12. Prioritas" in _report_text(), (
        "the priority list is the part of the report a reader acts on; "
        "if it is renamed, update this guard with it"
    )


def _citations():
    for match in CITATION.finditer(_priority_section()):
        first = int(match.group(2))
        last = int(match.group(3) or first)
        yield match, match.group(1), first, last


def test_every_cited_line_number_exists():
    """A citation past the end of a file is a pointer to nothing."""
    broken = []
    for match, name, first, last in _citations():
        path = ROOT / name
        if not path.exists():
            broken.append(f"{match.group(0)} — file is gone")
            continue
        total = len(path.read_text(encoding="utf-8", errors="replace")
                    .splitlines())
        if last > total:
            broken.append(f"{match.group(0)} — file has {total} lines")
    assert not broken, (
        "the priority list cites lines that do not exist:\n  "
        + "\n  ".join(broken)
    )


def test_every_cited_line_still_carries_the_numbers_claimed_beside_it():
    """A figure quoted next to a citation must be at the line cited.

    This is what catches the real failure mode. Documents here are regenerated
    constantly, so a citation drifts silently: the line number still resolves,
    it simply points at a different sentence now. Pinning the figure to the
    span makes that drift fail instead of misleading a reader. Text claims are
    deliberately NOT checked this way — README calls several datasets
    "belum diimplementasikan" for unrelated reasons, so phrase presence proves
    nothing about the item's subject.
    """
    section = _priority_section()
    wrong = []
    for match, name, first, last in _citations():
        path = ROOT / name
        if not path.exists():
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        span = "\n".join(lines[max(0, first - 1 - CITATION_SLACK):
                               last + CITATION_SLACK])
        sentence_start = section.rfind(".", 0, match.start())
        sentence_end = section.find(".", match.end())
        sentence = section[sentence_start + 1:sentence_end]
        for number in set(re.findall(r"\d[,.]\d{3,4}", sentence)):
            if _decimal(number) not in _decimal(span):
                wrong.append(f"{match.group(0)} is quoted beside {number}, "
                             f"which is not within {CITATION_SLACK} lines")
    assert not wrong, (
        "these citations no longer point at the figures claimed beside "
        "them:\n  " + "\n  ".join(wrong)
    )


@pytest.mark.parametrize("name,evidence,context", RESOLVED_CLAIMS)
def test_documents_the_list_calls_corrected_really_are(name, evidence, context):
    """The other direction: a 'done' claim must have evidence in the file.

    Marking an item done is the cheaper mistake to make and the harder one to
    notice, because nothing sends a reader to check it.
    """
    body = (ROOT / name).read_text(encoding="utf-8", errors="replace")
    assert evidence in body, (
        f"the priority list reports {name} as corrected, but the entity-split "
        f"figure {evidence} is not in it"
    )
    assert context in body, (
        f"{name} no longer mentions {context!r}; the comparison the item "
        "claims to have reordered is not there at all"
    )


def test_every_priority_item_states_an_outcome():
    """An item with no status leaves the reader unable to tell what is left."""
    section = _priority_section()
    items = [item for item in re.split(r"\n(?=\d+\. )", section)
             if re.match(r"\d+\. ", item)]
    assert len(items) >= 15, f"only parsed {len(items)} priority items"
    # Words that resolve an item either way: done, partly done, or still owed.
    outcome_markers = (
        "selesai", "belum", "tidak", "sebagian", "diperlukan", "dibutuhkan",
        "rencana", "cabut", "bangun ulang", "larang", "laporkan", "ganti",
        "revisi", "pasang", "nyatakan", "latih ulang", "hapus", "tambahkan",
    )
    silent = [
        item.split("\n", 1)[0][:70]
        for item in items
        if not any(marker in item.lower() for marker in outcome_markers)
    ]
    assert not silent, (
        "these priority items state no outcome, so a reader cannot tell "
        f"whether they are still owed:\n  " + "\n  ".join(silent)
    )
