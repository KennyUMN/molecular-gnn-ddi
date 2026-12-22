"""The Indonesian and English READMEs must advertise the same numbers.

README.md (Bahasa Indonesia) and README.en.md are hand-maintained translations
of each other, and a reader arriving from the manuscript follows the English
one. Nothing else stops the two from drifting: on 2026-12-20 the Indonesian
file was still claiming "3 seed", a 0.7243 baseline and "699+ tes" after its
own tables had moved to 5 seeds, 0.7234 +/- 0.0027 and 798 tests. This guard
compares the multiset of claim-like numbers in the two files, so a figure
corrected in one language and forgotten in the other fails here instead of
reaching a reviewer.

Only claim-like numbers are compared: a figure with at least 2 fraction digits
(0.7340, 0,5357, 382.804) or a bare integer of at least 4 digits (118021,
2026). Small bare integers are deliberately excluded, because ordinary prose
differences carry them ("3 credits", list numbering, "IF542") and would make
the guard noisy without catching a single real claim.

Both decimal conventions canonicalise the same way, by dropping every "." and
",": the Indonesian prose writes 0,5357 and 382.804 where the English writes
0.5357 and 382,804, and both collapse to the same digit string.
"""
import re
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INDONESIAN = REPO_ROOT / "README.md"
ENGLISH = REPO_ROOT / "README.en.md"

CLAIM_PATTERN = re.compile(r"\d+[.,]\d{2,}|\b\d{4,}\b")


def _canonical(raw: str) -> str:
    """Digits only, so 0,5357 and 0.5357 (and 382.804 and 382,804) compare equal."""
    return raw.replace(".", "").replace(",", "")


def _claim_counts(text: str) -> Counter:
    return Counter(_canonical(m.group(0)) for m in CLAIM_PATTERN.finditer(text))


def _lines_containing(text: str, canonical: str) -> list[str]:
    """Every line whose claim-like numbers include this one, for the failure message."""
    found = []
    for number, line in enumerate(text.splitlines(), start=1):
        if canonical in {_canonical(m.group(0)) for m in CLAIM_PATTERN.finditer(line)}:
            found.append(f"line {number}: {line.strip()[:160]}")
    return found


def test_both_readmes_exist() -> None:
    assert INDONESIAN.is_file(), "README.md (Bahasa Indonesia) is missing"
    assert ENGLISH.is_file(), "README.en.md (English) is missing"


def test_claim_extraction_is_not_vacuous() -> None:
    """A regex that matched nothing would make the comparison below pass silently."""
    counts = _claim_counts(INDONESIAN.read_text(encoding="utf-8"))
    assert sum(counts.values()) >= 150, (
        f"only {sum(counts.values())} claim-like numbers found in README.md; "
        "the extraction pattern is probably broken"
    )


def test_readme_translations_advertise_the_same_numbers() -> None:
    id_text = INDONESIAN.read_text(encoding="utf-8")
    en_text = ENGLISH.read_text(encoding="utf-8")
    id_counts = _claim_counts(id_text)
    en_counts = _claim_counts(en_text)

    drifted = sorted(
        (number for number in set(id_counts) | set(en_counts)
         if id_counts[number] != en_counts[number]),
        key=lambda number: (-max(id_counts[number], en_counts[number]), number),
    )
    if not drifted:
        return

    report = []
    for number in drifted:
        report.append(
            f"{number}: README.md x{id_counts[number]}, README.en.md x{en_counts[number]}"
        )
        for where in _lines_containing(id_text, number)[:2]:
            report.append(f"    README.md {where}")
        for where in _lines_containing(en_text, number)[:2]:
            report.append(f"    README.en.md {where}")
    raise AssertionError(
        "README.md and README.en.md advertise different numbers "
        "(digits compared after dropping . and , so 0,53 == 0.53):\n"
        + "\n".join(report)
    )


def test_guard_catches_a_drifted_number() -> None:
    """The comparison must fail when one translation keeps a stale figure."""
    en_text = ENGLISH.read_text(encoding="utf-8")
    stale = en_text.replace("0.7340", "0.7623", 1)
    assert stale != en_text, "expected README.en.md to quote the 0.7340 cold-start AUROC"
    id_counts = _claim_counts(INDONESIAN.read_text(encoding="utf-8"))
    assert _claim_counts(stale) != id_counts
