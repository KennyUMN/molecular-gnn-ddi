"""Do the shipped artifacts still display numbers the audit retracted?

Every documentation correction lands in Markdown first. The PDFs, the PPTX decks
and the HTML slides are separate generated artifacts, and they are what a
lecturer or reviewer actually opens. An artifact built before a correction keeps
publishing the retracted claim until someone regenerates it, and nothing in the
repository notices.

This script reads the text of every .pdf, .pptx and .html in the tree and looks
for the claims the audit retracted. A hit is only reported when no retraction
marker appears near it: the corrected documents mention the old number on
purpose, in sentences that say it was wrong, and flagging those would train the
reader to ignore the output.

    .venv/bin/python tools/scan_retracted_claims.py

Writes runs_kaggle/retracted_in_artifacts.json and exits non-zero when any
artifact still carries an unmarked retracted claim.
"""
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "runs_kaggle" / "retracted_in_artifacts.json"

# Each pattern is a claim the audit retracted, named by why it is wrong now.
PATTERNS = {
    "0.7623 leaked cold-start AUROC": r"0[.,]7623",
    "0.7559 patience-4 mean": r"0[.,]7559",
    "0.0065 understated sd": r"(±|\+/-)\s*0[.,]0065",
    "INT8 export failed": r"INT8[^.]{0,40}(gagal|fail)",
    "0.0125 below GMPNN-CS": r"0[.,]0125",
    "0.0291 below SA-DDI": r"0[.,]0291[^.]{0,60}SA-DDI|SA-DDI[^.]{0,60}0[.,]0291",
    "stale test count 54": r"\b54 (tes|test|lulus)",
    "stale test count 71": r"\b71 (tes|test|lulus)",
    "0.6792 pre-fix scaffold": r"0[.,]6792",
    # Superseded by the five-seed sweep of 19 Nov 2026 (AUDIT_REPORT 8.3.1).
    # These are the three-seed means every generator printed before it, so an
    # artifact still showing them was built against the old sweep.
    "0.7408 three-seed cold-start": r"0[.,]7408",
    "0.6660 three-seed scaffold": r"0[.,]6660",
    # Superseded by the same-split scaffold rerun of 19 Dec 2026
    # (runs_local/scaffold_same_split_comparison.json). PharmaGNN's scaffold
    # sweep ran on Kaggle, whose RDKit build assigns a few Murcko scaffolds
    # differently, so it was scored on 8,871 test pairs while every baseline
    # was scored on 8,873. These margins compared two test sets as much as
    # two models; retraining PharmaGNN locally widened all three.
    "+0.0340 cross-split scaffold margin over XGBoost": r"\+\s*0[.,]0340",
    "+0.0255 cross-split scaffold margin over GMPNN-CS": r"\+\s*0[.,]0255",
    # Anchored to SSI-DDI, as the SA-DDI entry above is: the corrected manuscript
    # now reports +0.0207 as a live cold-start margin over GMPNN-CS, so a bare
    # 4-digit match would flag a legitimate number. Both retracted phrasings named
    # SSI-DDI next to the figure, with no sentence break between the two.
    "+0.0207 cross-split scaffold margin over SSI-DDI":
        r"\+\s*0[.,]0207[^.]{0,80}SSI-DDI|SSI-DDI[^.]{0,80}\+\s*0[.,]0207",
    # Superseded by the 2x T4 protocol-parity rerun of 20 Dec 2026
    # (runs_kaggle/h2h_2xt4_parity/). The 26 Nov head-to-head gave SSI-DDI and
    # GMPNN-CS 3 seeds and stopped every scaffold run at a 30-epoch cap while
    # PharmaGNN trained for up to 60 with patience 10, so these same-split
    # margins still compared training budgets. Both baselines were retrained
    # under PharmaGNN's configuration with 5 seeds: the GMPNN-CS margin widened
    # to +0.0420 and the SSI-DDI margin narrowed to +0.0230. Both were
    # superseded again on 25 Dec 2026, when the isolated-atom fix in both
    # baseline encoders moved the margins to +0.0384 and +0.0382.
    "+0.0355 under-trained-baseline scaffold margin over GMPNN-CS": r"\+\s*0[.,]0355",
    "+0.0306 under-trained-baseline scaffold margin over SSI-DDI": r"\+\s*0[.,]0306",
    # Superseded by the isolated-atom fix of 25 Dec 2026, which stopped both
    # baseline encoders discarding atoms that carry no bonds. SSI-DDI and
    # GMPNN-CS were retrained together under it (Kaggle kernel versions 2 and
    # 3) and the scaffold margins settled at +0.0384 over GMPNN-CS and +0.0382
    # over SSI-DDI, so an artifact still printing these two predates that rerun.
    "+0.0420 pre-isolated-atom-fix scaffold margin over GMPNN-CS": r"\+\s*0[.,]0420",
    "+0.0229 pre-isolated-atom-fix scaffold margin over SSI-DDI": r"\+\s*0[.,]0229",
}

# Words a corrected document uses when it names the old number deliberately.
RETRACTION_MARKERS = (
    "ditarik", "dikoreksi", "koreksi", "klaim lama", "sebelumnya",
    "artefak early stopping", "bukan kestabilan", "keliru", "usang",
    "tidak pernah benar-benar gagal", "berhasil", "audit",
    "retracted", "corrected", "superseded", "stale",
    "initially recorded", "re-examination", "early-stopping artefact",
    "does not survive", "shown only to document", "we report",
    # Indonesian ways of saying superseded. Without these, a paragraph that
    # correctly announces its own replacement still counted as a live claim,
    # which buries the real hits under false ones.
    "menggantikan", "digantikan", "tidak andal", "tidak lagi",
    "angka lama", "sweep 5 seed", "lima seed",
    # A document that names a number as an earlier one is retracting it.
    "an earlier figure", "earlier figure of", "earlier report",
)

# The audit report is the document that does the retracting: every retracted
# number appears there by design, in the paragraph that withdraws it. Scanning
# it reports the retraction itself as the defect and buries the real hits.
SKIP_FILES = {"AUDIT_REPORT.md"}

# How much text around a hit counts as its sentence, in characters.
CONTEXT_WINDOW = 320

# Frozen coursework, presentations, legacy drafts, and generated local bundles
# live under archive/ and are intentionally excluded from active claim checks.
SKIP_DIRECTORIES = {".venv", ".git", "htmlcov", "__pycache__", "node_modules",
                    "archive",
                    "PharmaGNN_Laporan_Progres_IF542",
                    "PharmaGNN_Laporan_Progres_IF542 2"}


def pdf_text(path):
    try:
        import pymupdf
    except ImportError:
        completed = subprocess.run(["pdftotext", str(path), "-"],
                                   capture_output=True, text=True)
        return completed.stdout if completed.returncode == 0 else ""
    with pymupdf.open(path) as document:
        return "\n".join(page.get_text() for page in document)


def pptx_text(path):
    """Slide runs plus chart cell values.

    Chart data lives in `ppt/charts/*.xml` as `<c:v>` cells, not as `<a:t>`
    runs, and a column chart's data labels do not survive pptx -> PDF text
    extraction either. A results chart plotting a superseded mean was
    therefore invisible to this scanner from both directions at once, which is
    how the UTS deck kept plotting the three-seed numbers after every
    prose mention of them had been corrected.
    """
    chunks = []
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if name.startswith("ppt/slides/slide") and name.endswith(".xml"):
                xml = archive.read(name).decode("utf-8", "replace")
                chunks.extend(re.findall(r"<a:t>(.*?)</a:t>", xml, re.S))
            elif name.startswith("ppt/charts/") and name.endswith(".xml"):
                xml = archive.read(name).decode("utf-8", "replace")
                chunks.extend(re.findall(r"<c:v>(.*?)</c:v>", xml, re.S))
    return "\n".join(chunks)


def artifact_text(path):
    if path.suffix == ".pdf":
        return pdf_text(path)
    if path.suffix == ".pptx":
        return pptx_text(path)
    return path.read_text(encoding="utf-8", errors="replace")


def unmarked_hits(text):
    """Count only the hits whose surrounding sentence does not retract them."""
    counts = {}
    for label, expression in PATTERNS.items():
        unmarked = 0
        for match in re.finditer(expression, text, re.I):
            start = max(0, match.start() - CONTEXT_WINDOW)
            window = text[start:match.end() + CONTEXT_WINDOW].lower()
            if not any(marker in window for marker in RETRACTION_MARKERS):
                unmarked += 1
        if unmarked:
            counts[label] = unmarked
    return counts


def artifacts():
    """Everything a reader can be handed, Markdown included.

    Markdown was outside this sweep at first, on the reasoning that it is
    source rather than a shipped artifact. It is not: the progress report and
    the benchmark compilation are read as documents, several are mirrored into
    `paper/`, and some are the input a PDF generator renders, so a stale number
    there reaches a reader twice.
    """
    for suffix in ("*.pdf", "*.pptx", "*.html", "*.md"):
        for path in ROOT.rglob(suffix):
            if (SKIP_DIRECTORIES.isdisjoint(path.parts)
                    and path.name not in SKIP_FILES):
                yield path


def main():
    report = {}
    scanned = 0
    for path in sorted(artifacts()):
        try:
            text = artifact_text(path)
        except Exception as error:               # unreadable artifact
            report[str(path.relative_to(ROOT))] = {"unreadable": str(error)}
            continue
        scanned += 1
        hits = unmarked_hits(text)
        if hits:
            report[str(path.relative_to(ROOT))] = hits

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(
        {"scanned": scanned, "context_window": CONTEXT_WINDOW,
         "artifacts_with_unmarked_claims": len(report), "hits": report},
        indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"scanned {scanned} artifacts; "
          f"{len(report)} carry unmarked retracted claims")
    for name in sorted(report):
        print(f"  {name}: {report[name]}")
    print(f"wrote {OUTPUT}")
    return 1 if report else 0


if __name__ == "__main__":
    sys.exit(main())
