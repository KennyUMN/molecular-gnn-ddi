"""No shipped PDF, PPTX or HTML may quietly repeat a claim the audit retracted.

Documentation corrections land in Markdown, but a reviewer opens the generated
artifact. `tools/scan_retracted_claims.py` reads every one of them and reports a
retracted claim only when the surrounding sentence does not retract it, so the
corrected documents that name an old number on purpose stay clean.

Two artifacts were listed exceptions and neither is any more. The UTS PDF left
the list once LibreOffice was installed, and the IEEE paper left it once a TeX
toolchain was. The list is empty, so every shipped artifact is held to the same
rule — keep it that way.

An entry here is a promise to come back, so each one must name its blocker, and
`test_no_exception_is_listed_without_a_live_blocker` fails an entry whose
artifact no longer carries a retracted claim — an obsolete exception cannot
linger and quietly widen the rule.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCANNER = ROOT / "tools" / "scan_retracted_claims.py"
RESULT = ROOT / "runs_kaggle" / "retracted_in_artifacts.json"

# Stale artifacts that genuinely cannot be rebuilt here, each with its blocker.
# Empty: the UTS PDF was rebuilt with LibreOffice 26.8
# (presentation/uts/STATUS_PDF.md) and paper/ieee/main.pdf with Tectonic
# (paper/ieee/README.md). An entry here is a promise to come back, not a place
# to park work.
KNOWN_UNREBUILDABLE = {}


@pytest.fixture(scope="module")
def scan():
    completed = subprocess.run(
        [sys.executable, str(SCANNER)],
        capture_output=True, text=True, cwd=ROOT, timeout=900,
    )
    assert RESULT.exists(), (
        f"scanner produced no report: {completed.stderr[-2000:]}"
    )
    return json.loads(RESULT.read_text(encoding="utf-8"))


def test_the_scanner_still_reads_every_artifact(scan):
    # Coursework deliverables, presentations, and competing-journal drafts are
    # frozen under archive/; the active tree holds the JMIR manuscript PDF(s),
    # READMEs, specification/gap docs, architecture HTML, and API mock client.
    assert scan["scanned"] >= 10, (
        f"only {scan['scanned']} active artifacts were readable; a broken PDF "
        "reader would make this test pass by finding nothing"
    )
    jmir_pdf = ROOT / "paper" / "jmir" / "PharmaGNN_JMIR_Bioinformatics_and_Biotechnology.pdf"
    assert jmir_pdf.is_file(), "JMIR manuscript PDF missing from active tree"
    unreadable = [name for name, hits in scan["hits"].items()
                  if "unreadable" in hits]
    assert not unreadable, f"unreadable artifacts: {unreadable}"


def test_no_unexpected_artifact_carries_a_retracted_claim(scan):
    offenders = {name: hits for name, hits in scan["hits"].items()
                 if name not in KNOWN_UNREBUILDABLE}
    assert not offenders, (
        "these shipped artifacts repeat retracted claims; regenerate them from "
        f"their corrected sources: {json.dumps(offenders, indent=2)}"
    )


def test_no_exception_is_listed_without_a_live_blocker(scan):
    """An exception that no longer applies must fail, not quietly widen the rule."""
    for name, blocker in KNOWN_UNREBUILDABLE.items():
        assert (ROOT / name).exists(), (
            f"{name} is gone; drop it from KNOWN_UNREBUILDABLE"
        )
        assert name in scan["hits"], (
            f"{name} no longer carries retracted claims, so the exception "
            f"({blocker}) is obsolete: delete the entry"
        )


def test_the_latex_sources_hold_no_live_superseded_number():
    """The JMIR manuscript keys every result to paper/jmir/numbers.tex.

    A superseded three-seed value in numbers.tex would reappear in the rebuilt
    DOCX/PDF with nothing in the rendered text to show which sweep it came
    from, so the live macros must hold the five-seed sweep and neither
    numbers.tex nor build_jmir_docx.py may reintroduce retracted three-seed
    numbers.
    """
    numbers = ROOT / "paper" / "jmir" / "numbers.tex"
    assert numbers.exists(), "paper/jmir/numbers.tex is missing"
    text = numbers.read_text(encoding="utf-8")

    for macro, value in (("gnnColdMean", "0.7340"),
                         ("gnnColdSd", "0.0187"),
                         ("gnnScafMean", "0.6693"),
                         ("gnnScafSd", "0.0281"),
                         ("gnnColdCi", "0.0232")):
        line = f"\\newcommand{{\\{macro}}}{{{value}}}"
        assert line in text, f"{macro} must hold the five-seed value {value}"

    # 0.0366 reads two ways: it is the retracted three-seed scaffold sd, and with a
    # sign it is the live Welch cold-start difference (\skWelchColdDiff{+0.0366}).
    # Dropping the pin over that collision would let the retracted value return
    # unnoticed, so the signed form is what gets exempted, not the number.
    LIVE_WHEN_SIGNED = {"0.0366"}
    for superseded in ("0.7408", "0.6660", "0.0167", "0.0366"):
        for line in text.splitlines():
            if superseded not in line or line.lstrip().startswith("%"):
                continue
            if superseded in LIVE_WHEN_SIGNED and f"+{superseded}" in line:
                continue
            assert "Three" in line, (
                f"numbers.tex states {superseded} in a live macro: "
                f"{line.strip()}")

    builder = (ROOT / "paper" / "jmir" / "build_jmir_docx.py").read_text(encoding="utf-8")
    assert "0.7408" not in builder and "0.0909" not in builder, (
        "build_jmir_docx.py must carry no hard-coded superseded three-seed "
        "numbers; live metrics belong in paper/jmir/numbers.tex")
