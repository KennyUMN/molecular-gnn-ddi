"""Folds from different provenances must never be compared or summed silently.

The repo holds two TDC Bemis-Murcko scaffold partitions of the same rule:
`runs_kaggle/seeds/scaffold_s42/summary.json` (200,384 / 4,587 / 10,923), built
in a Kaggle kernel whose RDKit version was never recorded and reported as the
5-seed benchmark in the manuscript's Table 2, and `runs_kaggle/scaffold/
summary.json` (200,383 / 4,560 / 10,979), which the local RDKit 2023.09.6
reproduces exactly and whose checkpoint was exported to ONNX. Murcko scaffold
perception changed between RDKit releases, so the same deterministic rule puts
56 extra pairs in the test fold.

Round 7 of the JMIR review caught the consequence: the INT8 drift artifact
scored 10,979 scaffold pairs, the manuscript summed its folds to 52,800, and
Table 2 said 52,744. The prose now states the 56-pair difference. This guard
keeps the two partitions distinct, keeps each INT8 fold pinned to the
checkpoint that produced it, and fails if the delta the manuscript prints stops
matching the artifacts.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DRIFT = ROOT / "runs_local" / "onnx_int8_drift.json"
NUMBERS = ROOT / "paper" / "jmir" / "numbers.tex"
BUILDER = ROOT / "paper" / "jmir" / "build_jmir_docx.py"
DOCX = ROOT / "paper" / "jmir" / "PharmaGNN_JMIR_Bioinformatics_and_Biotechnology.docx"
SEED_SCAFFOLD = ROOT / "runs_kaggle" / "seeds" / "scaffold_s42" / "summary.json"
EXPORT_SCAFFOLD = ROOT / "runs_kaggle" / "scaffold" / "summary.json"

# A scored fold may differ from the run's own evaluation fold only for a reason
# written down here. cold_start is scored on the twin-merged fold the prototype
# API serves (3,333 pairs), a subset of the 3,493-pair fold the Kaggle run was
# evaluated on, because structural twins were merged after that run finished.
FOLD_EXCEPTIONS = {"cold_start": "twin-merged served fold, subset of the training run's test fold"}


@pytest.fixture(scope="module")
def drift() -> dict:
    if not DRIFT.is_file():
        pytest.skip(f"{DRIFT.relative_to(ROOT)} missing; run tools/onnx_int8_drift.py")
    return json.loads(DRIFT.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def macros() -> dict:
    spec = importlib.util.spec_from_file_location("build_jmir_docx", BUILDER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_extra_split_stats(ROOT)


def _summary_for(block: dict) -> dict:
    path = ROOT / Path(block["fp32_artifact"]).parent / "summary.json"
    assert path.is_file(), path
    return json.loads(path.read_text(encoding="utf-8"))


def test_each_int8_fold_belongs_to_the_checkpoint_it_scored(drift: dict) -> None:
    for name, block in drift["splits"].items():
        summary = _summary_for(block)
        if name in FOLD_EXCEPTIONS:
            # The served cold-start fold is a documented subset, so pin it to
            # the fold the served checkpoint was actually evaluated on instead
            # of accepting any smaller number.
            served = json.loads((ROOT / "runs_kaggle" / "served_checkpoint_eval.json").read_text(encoding="utf-8"))
            expected = int(served[name]["split_own_ckpt"]["n"])
            assert block["test_pairs_scored"] == expected, (
                f"{name} scored {block['test_pairs_scored']} pairs, not the {expected} of the "
                f"served fold; it is meant to be a {FOLD_EXCEPTIONS[name]}")
            assert block["test_pairs_scored"] < summary["test_rows"], (
                f"{name} no longer looks like a {FOLD_EXCEPTIONS[name]}")
            assert block["auroc_fp32"] == pytest.approx(served[name]["split_own_ckpt"]["auroc"], abs=5e-3), (
                f"{name} FP32 AUROC does not match the served evaluation of that fold")
            continue
        assert block["test_pairs_scored"] == summary["test_rows"], (
            f"{name} scored a fold that is not its own checkpoint's test fold; "
            "either the export moved or two provenances got mixed")
        assert block["auroc_fp32"] == pytest.approx(summary["test"]["auroc"], abs=5e-4), name


def test_the_two_tdc_scaffold_partitions_stay_distinct(macros: dict) -> None:
    for path in (SEED_SCAFFOLD, EXPORT_SCAFFOLD):
        if not path.is_file():
            pytest.skip(f"{path.relative_to(ROOT)} missing")
    benchmark = json.loads(SEED_SCAFFOLD.read_text(encoding="utf-8"))["test_rows"]
    export = json.loads(EXPORT_SCAFFOLD.read_text(encoding="utf-8"))["test_rows"]
    assert benchmark != export, (
        "the two scaffold partitions now agree; drop the reconciliation sentence "
        "in paper/jmir/build_jmir_docx.py instead of leaving a stale 56-pair claim")
    assert int(macros["intEightScafPairs"].replace(",", "")) == export
    assert int(macros["intEightScafFoldDelta"].replace(",", "")) == export - benchmark


def test_table_two_reports_the_benchmark_partition_not_the_export_one() -> None:
    if not SEED_SCAFFOLD.is_file():
        pytest.skip(f"{SEED_SCAFFOLD.relative_to(ROOT)} missing")
    text = NUMBERS.read_text(encoding="utf-8")
    # The macro body carries LaTeX digit grouping (10{,}923), so it holds braces.
    match = re.search(r"\\newcommand\{\\nTestScaffold\}\{(.+)\}\s*$", text, flags=re.MULTILINE)
    assert match, "nTestScaffold macro missing from paper/jmir/numbers.tex"
    declared = int(match.group(1).replace("{,}", "").replace(",", ""))
    assert declared == json.loads(SEED_SCAFFOLD.read_text(encoding="utf-8"))["test_rows"]


def test_the_manuscript_states_the_fold_difference(macros: dict) -> None:
    if not DOCX.is_file():
        pytest.skip("manuscript not built; run paper/jmir/build_jmir_docx.py")
    docx = pytest.importorskip("docx")
    text = "\n".join(p.text for p in docx.Document(str(DOCX)).paragraphs)
    delta = macros["intEightScafFoldDelta"]
    assert f"{delta}-pair difference" in text, (
        "Methods no longer reconciles the two scaffold partitions")
    assert f"{delta} pairs larger than" in text, (
        "the INT8 Results sentence no longer says which scaffold fold it scored")
