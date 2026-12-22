"""Published test-suite counts must match the suite that actually exists.

The repository advertised "71 tes" in README.md, PROBLEM_LIST.md, both
presentation decks and five PDF generators long after the suite had grown past
200; one notebook builder still said 54. A reader checking the claim would have
found it false. This test collects the real suite and compares, so the next
person to add tests is told which documents to update instead of discovering the
drift months later.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Every place that states a suite size, with the pattern that captures it.
ADVERTISED = {
    "README.md": re.compile(r"Tests-(\d+)%20Passed"),
    # README.en.md is the English translation of README.md and carries the same badge;
    # tests/test_readme_translations_agree.py compares their figures, but a 3-digit
    # suite size is below that guard's threshold, so it is swept here instead.
    "README.en.md": re.compile(r"Tests-(\d+)%20Passed"),
    "archive/progress_deliverables/PROBLEM_LIST.md": re.compile(r"Status Test Suite Saat Ini:\*\* (\d+) tes"),
    "archive/progress_deliverables/PRESENTASI_PROGRESS_DEEP_LEARNING.md": re.compile(r"\*\*(\d+)/\d+ unit tests\*\*"),
    "paper/PRESENTASI_PROGRESS_DEEP_LEARNING.md": re.compile(r"\*\*(\d+)/\d+ unit tests\*\*"),
    "archive/progress_deliverables/presentation_slides.html": re.compile(r"(\d+)/\d+ Unit Tests Passed"),
    "presentation/index.html": re.compile(r"(\d+)/\d+ Unit Tests Passed"),
    "archive/generators/build_openslide_presentation.py": re.compile(r"(\d+)/\d+ test lulus"),
    "archive/generators/build_master_notebook.py": re.compile(r"\*\*Unit testing:\*\* (\d+) tes"),
    "presentation/uts/NASKAH_PRESENTASI.md": re.compile(r"punya (\d+) tes otomatis"),
    "archive/generators/generate_dataset_catalog_pdf.py": re.compile(r"(\d+) test lulus, ONNX FP32"),
    "archive/generators/generate_table_only_pdf.py": re.compile(r"(\d+) tes lulus, ekspor ONNX"),
    "archive/generators/generate_comprehensive_project_guide_pdf.py": re.compile(r"Suite (\d+) tes"),
    "presentation/uts/build_uts_deck.py": re.compile(r"(\d+) unit test lulus"),
    # The submitted manuscripts advertise the suite size too, and no sweep
    # reached them: both still said 705 after the suite grew to 706.
    "paper/scientific_reports/numbers.tex": re.compile(r"\\newcommand\{\\testSuiteCount\}\{(\d+)\}"),
    "paper/elsevier/main.tex": re.compile(r"\((\d+) passing tests\)"),
}

# The map above was hand-written, and a hand-written map is the same failure
# mode it exists to catch: `presentation/uts/build_uts_deck.py` stated "71
# lulus" for months and no test noticed, because nobody had added it. The sweep
# below finds the sites instead of trusting the list.
# Only phrases that can mean nothing but "the suite has this many tests". A
# looser pattern matches row counts, years and figure labels, and a guard that
# cries wolf gets muted.
COUNT_CLAIM = re.compile(
    r"\b(\d{2,4})\s*(?:/\s*\d+\s*)?unit[- ]tests?\b"
    r"|\b(\d{2,4})\s*(?:tes|test)\s+lulus\b"
    r"|\bsuite\s+(\d{2,4})\s+tes\b"
    r"|\b(\d{2,4})\s+tes\s+otomatis\b"
    # presentation/uts/STATUS_PDF.md phrases it this way and had gone stale.
    r"|\bberisi\s+(\d{2,4})\s+tes\b"
    r"|\b(\d{2,4})\s+tes\s+lulus\b"
    r"|Tests-(\d{2,4})%20Passed"
    # presentation/uts/build_uts_deck.py builds a deck card whose label and
    # value are separate strings ("Unit test", "536 lulus"), so the count never
    # sits next to the word "test" and every pattern above missed it. That card
    # advertised 536 while the suite had 588.
    r"|\"Unit test\",\s*\"(\d{2,4})\s+lulus\""
    # This report states its own suite size in prose, and that sentence went
    # stale while every other site was in sync.
    r"|Jumlah saat ini:\s*(\d{2,4})"
    # The manuscripts state it as a LaTeX macro and as prose in the data
    # availability statement; neither sat next to the word "test".
    r"|\\newcommand\{\\testSuiteCount\}\{(\d{2,4})\}"
    r"|\((\d{2,4}) passing tests\)",
    re.I,
)

SWEPT_SUFFIXES = (".md", ".py", ".html", ".ipynb", ".tex")
SWEPT_SKIP_DIRECTORIES = {".venv", ".git", "tests", "htmlcov", "__pycache__",
                          "node_modules", "scratchpad",
                          "unrelated_ecg_project", "scratch_probes",
                          "legacy_bundles", "legacy_runs", "deprecated_scripts"}

# A document may name an old count on purpose, in a sentence that retracts it
# or quotes a stale artifact it cannot rebuild.
QUOTATION_MARKERS = (
    "ditarik", "dikoreksi", "koreksi", "klaim lama", "sebelumnya", "usang",
    "masih memuat", "retracted", "corrected", "stale",
    "advertised", "long after", "luput", "berbunyi", "menyatakan", "contoh",
)
# Lines, not characters. A 240-character window reached into the neighbouring
# sentence and exempted live claims: "suite saat ini berisi 536 tes" sat two
# clauses away from a retraction about something else and was read as quoted.
# A marker has to share the claim's own line, or the line either side of it.
QUOTATION_WINDOW = 1

# Numbers that are not suite sizes: percentages, years, sizes, drug counts.
IGNORED_NUMBERS = {"100", "2024", "2025", "2026"}


def _collected_test_count():
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q",
         str(ROOT / "tests")],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    match = re.search(r"(\d+) tests? collected", result.stdout)
    assert match, f"could not parse collection output:\n{result.stdout[-2000:]}"
    return int(match.group(1))


def test_every_advertised_test_count_matches_the_real_suite():
    actual = _collected_test_count()
    wrong = []
    for relative, pattern in ADVERTISED.items():
        path = ROOT / relative
        assert path.exists(), f"{relative} disappeared; update this test's map"
        match = pattern.search(path.read_text(encoding="utf-8", errors="replace"))
        assert match, f"{relative} no longer states a test count ({pattern.pattern})"
        claimed = int(match.group(1))
        if claimed != actual:
            wrong.append(f"{relative} claims {claimed}")
    assert not wrong, (
        f"the suite collects {actual} tests, but: " + "; ".join(wrong)
        + ". Update the text (and regenerate any PDF built from it)."
    )


def _quotation_window(text, match):
    """True when a retraction marker shares the claim's line neighbourhood."""
    lines = text.splitlines()
    index = text.count("\n", 0, match.start())
    window = "\n".join(
        lines[max(0, index - QUOTATION_WINDOW):index + QUOTATION_WINDOW + 1]
    ).lower()
    return any(marker in window for marker in QUOTATION_MARKERS)


def _swept_files():
    for path in ROOT.rglob("*"):
        if path.suffix not in SWEPT_SUFFIXES or not path.is_file():
            continue
        if SWEPT_SKIP_DIRECTORIES.isdisjoint(path.parts):
            yield path


def test_no_unguarded_file_states_a_stale_suite_size():
    """Find count claims anywhere in the repo, not only in the curated map."""
    actual = _collected_test_count()
    offenders = []
    for path in sorted(_swept_files()):
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in COUNT_CLAIM.finditer(text):
            claimed = next(group for group in match.groups() if group)
            if claimed in IGNORED_NUMBERS or int(claimed) == actual:
                continue
            if _quotation_window(text, match):
                continue
            line = text.count("\n", 0, match.start()) + 1
            offenders.append(
                f"{path.relative_to(ROOT)}:{line} says "
                f"{match.group(0).strip()!r}"
            )
    assert not offenders, (
        f"the suite collects {actual} tests, but these places state another "
        "number without marking it as retracted or quoted:\n  "
        + "\n  ".join(offenders)
    )
