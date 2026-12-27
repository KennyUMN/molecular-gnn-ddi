"""The INT8 drift artifact must still describe the files the manuscripts ship.

Before Dec 22, 2026 the "AUROC drift below 2e-4" claim existed only as prose in
AUDIT_REPORT.md and a comment in src/export_onnx.py: every
runs_kaggle/{split}/summary.json records onnx_int8_ok = false, so nothing in the
repo measured it. tools/onnx_int8_drift.py now scores each split's own INT8 and
FP32 export over that split's full test fold; this guard keeps the artifact
pinned to the artifacts it claims to describe, because a re-export that changes
a file size or a re-run that changes the drift must not leave the manuscript
quoting the old number.

Rescoring 52,800 pairs costs about 26 s, so the heavy check stays in the tool:
here we assert the artifact agrees with the files on disk and with itself.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from _artifacts import need_sources

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT = ROOT / "runs_local" / "onnx_int8_drift.json"
SPLITS = ("random", "cold_start", "scaffold")


@pytest.fixture(scope="module")
def drift() -> dict:
    if not ARTIFACT.is_file():
        pytest.skip(f"{ARTIFACT.relative_to(ROOT)} missing; run tools/onnx_int8_drift.py")
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def test_every_scenario_was_scored(drift):
    assert tuple(drift["splits"]) == SPLITS
    for name in SPLITS:
        block = drift["splits"][name]
        assert block["test_pairs_scored"] > 3000, name
        assert block["test_pairs_skipped"] == 0, name
        assert block["batch_size"] if "batch_size" in block else drift["batch_size"] == 1


def test_sizes_match_the_exports_on_disk(drift):
    for name in SPLITS:
        block = drift["splits"][name]
        for key, rel in (("fp32_size_kib", block["fp32_artifact"]), ("int8_size_kib", block["int8_artifact"])):
            path = ROOT / rel
            need_sources(path)
            assert block[key] == pytest.approx(path.stat().st_size / 1024.0, abs=0.05), rel


def test_the_headline_drift_is_the_worst_scenario(drift):
    worst = max(drift["splits"][name]["auroc_abs_drift"] for name in SPLITS)
    assert drift["max_auroc_abs_drift"] == pytest.approx(worst, abs=1e-9)
    # The manuscripts quote this as the maximum, so it must not hide a larger one.
    for name in SPLITS:
        block = drift["splits"][name]
        # Both AUROCs are stored rounded to 6 decimals, so allow that rounding.
        assert abs(block["auroc_int8"] - block["auroc_fp32"]) <= drift["max_auroc_abs_drift"] + 1e-6, name


def test_the_manuscript_quotes_the_measured_drift(drift):
    docx = ROOT / "paper" / "jmir" / "PharmaGNN_JMIR_Bioinformatics_and_Biotechnology.docx"
    if not docx.is_file():
        pytest.skip("JMIR DOCX not built")
    from docx import Document

    mantissa, exponent = f"{drift['max_auroc_abs_drift']:.2e}".split("e")
    superscript = str.maketrans("-0123456789", "\u207b\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079")
    rendered = f"{mantissa}\u00d710{str(int(exponent)).translate(superscript)}"
    text = "\n".join(p.text for p in Document(str(docx)).paragraphs)
    assert rendered in text, f"the DOCX does not quote {rendered}; rebuild paper/jmir/build_jmir_docx.py"
    assert "drift below 2\u00d710\u207b\u2074" not in text
