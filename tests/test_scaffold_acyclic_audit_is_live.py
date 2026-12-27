"""The ring-free scaffold audit must still describe the runs it summarises.

`runs_local/scaffold_acyclic_audit.json` carries two claims the manuscripts
quote: that the Bemis-Murcko fold hands every ring-free drug to the test split
(54.6% of its pairs), and that restricting the fold to ring-bearing pairs wipes
out PharmaGNN's margin over SSI-DDI and GMPNN-CS while leaving its margin over
ECFP4+XGBoost intact. Both are computed from the dataset and from saved per-row
predictions, and both are stored rather than recomputed at build time.

A copy goes stale the moment a source moves. Recut the split, retrain a seed or
regenerate a prediction file and the artifact keeps asserting the old numbers
while `build_jmir_docx.py` reads them straight into the manuscript. So this
module checks that the artifact is younger than every file it was derived from,
that its own counts add up, and that the full-fold AUROCs it reports agree with
the same-split comparison artifact the rest of the paper is built on.

Recomputing the audit here would cost ~20 s of RDKit work per run; the question
is whether the stored numbers are current, not whether AUROC is implemented
correctly, which tests/test_aggregate_seed_runs.py already covers.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from _artifacts import checkout_write_skew, need_sources

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "audit_scaffold_acyclic_share.py"
ARTIFACT = ROOT / "runs_local" / "scaffold_acyclic_audit.json"
SAME_SPLIT = ROOT / "runs_local" / "scaffold_same_split_comparison.json"

REGENERATE = ".venv/bin/python scripts/audit_scaffold_acyclic_share.py"
MISSING = (f"{ARTIFACT.relative_to(ROOT)} absent (the local scaffold sweep is "
           f"not in this clone); regenerate it with `{REGENERATE}`")

# Baseline keys differ between the two artifacts: the audit names the model,
# the same-split comparison names the feature set.
SAME_SPLIT_NAMES = {"ecfp4_xgboost": "ecfp4_xgb", "ssi_ddi": "ssi_ddi", "gmpnn_cs": "gmpnn_cs"}


def _load_script():
    """The audit script itself, so its source list is never duplicated here."""
    spec = importlib.util.spec_from_file_location("audit_scaffold_acyclic_share", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script()
requires_artifact = pytest.mark.skipif(not ARTIFACT.is_file(), reason=MISSING)


@pytest.fixture(scope="module")
def audit():
    if not ARTIFACT.is_file():
        pytest.skip(MISSING)
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def _sources() -> list[Path]:
    paths = [script.DATA]
    for per_seed, _, _ in script.PRED_SOURCES.values():
        paths.extend(per_seed.values())
    # Every source the script treats as mandatory must exist, or the
    # freshness check below would silently pass on a deleted input.
    # Returns only the present ones, so one gitignored dataset being
    # absent does not stop the per-seed prediction files being checked.
    return need_sources(*paths)


@requires_artifact
def test_audit_is_newer_than_every_file_it_summarises():
    sources = _sources()
    allowance = ARTIFACT.stat().st_mtime + checkout_write_skew(ARTIFACT, *sources)
    stale = [p for p in sources if p.stat().st_mtime > allowance]
    assert not stale, (
        "scaffold_acyclic_audit.json is older than "
        + ", ".join(str(p.relative_to(ROOT)) for p in sorted(stale))
        + f"; the manuscripts quote it, so regenerate it with `{REGENERATE}`"
    )


@requires_artifact
def test_counts_add_up(audit):
    test_split = audit["splits"]["test"]
    ring_bearing = audit["ring_bearing_only"]

    assert ring_bearing["rows"] == test_split["rows"] - test_split["rows_with_acyclic_drug"]
    for split in audit["splits"].values():
        assert split["rows_acyclic_on_both_sides"] <= split["rows_with_acyclic_drug"] <= split["rows"]
        assert split["pct_rows_with_acyclic_drug"] == pytest.approx(
            100 * split["rows_with_acyclic_drug"] / split["rows"], abs=0.05
        )
    assert audit["acyclic_drugs"] <= audit["unique_drugs"]

    # One hash key holds every ring-free drug, so the trained folds see none of
    # them. If that ever stops being true the Limitations paragraph is wrong.
    assert audit["splits"]["train"]["rows_with_acyclic_drug"] == 0
    assert audit["splits"]["val"]["rows_with_acyclic_drug"] == 0
    assert test_split["rows_with_acyclic_drug"] > 0


@requires_artifact
def test_full_fold_aurocs_match_the_same_split_comparison(audit):
    if not SAME_SPLIT.is_file():
        pytest.skip(f"{SAME_SPLIT.relative_to(ROOT)} absent")
    stored = json.loads(SAME_SPLIT.read_text(encoding="utf-8"))
    models = audit["ring_bearing_only"]["models"]

    assert models["pharmagnn"]["full_auroc"]["mean"] == pytest.approx(
        stored["pharmagnn"]["auroc"]["mean"], abs=5e-4
    ), "the audit rescored a different PharmaGNN sweep than the paper's scaffold comparison"
    for audit_name, same_split_name in SAME_SPLIT_NAMES.items():
        assert models[audit_name]["full_auroc"]["mean"] == pytest.approx(
            stored["baselines"][same_split_name]["auroc"]["mean"], abs=5e-4
        ), f"{audit_name} disagrees between the two scaffold artifacts"
        assert models[audit_name]["full_auroc"]["n"] == stored["baselines"][same_split_name]["auroc"]["n"]
