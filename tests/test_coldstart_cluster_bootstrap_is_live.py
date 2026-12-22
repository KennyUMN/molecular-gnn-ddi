"""The cold-start cluster bootstrap must still describe the runs it summarises.

`runs_local/coldstart_cluster_bootstrap.json` backs the cold-start half of the
resampling sensitivity analysis: the 2D-GNN margin over ECFP4+XGBoost holds
when test rows are resampled but widens to include zero once whole drugs are
resampled two-way. The manuscript reads the stored numbers, so a stale artifact
silently publishes old statistics.

PharmaGNN is deliberately absent from that artifact because its five
structure-keyed cold-start runs saved summary metrics only. If per-row
PharmaGNN predictions for this fold ever appear, the artifact is incomplete and
must be regenerated, which is what the last test here enforces.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "audit_coldstart_cluster_bootstrap.py"
ARTIFACT = ROOT / "runs_local" / "coldstart_cluster_bootstrap.json"
NUMBERS = ROOT / "paper" / "jmir" / "numbers.tex"
PHARMAGNN_COLD_PREDS = [
    ROOT / "runs_kaggle" / "seeds_structkeyed" / f"cold_start_s{s}" / "test_predictions.npz"
    for s in (42, 43, 44, 45, 46)
]

REGENERATE = ".venv/bin/python scripts/audit_coldstart_cluster_bootstrap.py"
MISSING = (f"{ARTIFACT.relative_to(ROOT)} absent (the cold-start resampling sweep is "
           f"not in this clone); regenerate it with `{REGENERATE}`")


def _load_script():
    spec = importlib.util.spec_from_file_location("audit_coldstart_cluster_bootstrap", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script()
requires_artifact = pytest.mark.skipif(not ARTIFACT.is_file(), reason=MISSING)


@pytest.fixture(scope="module")
def boot():
    if not ARTIFACT.is_file():
        pytest.skip(MISSING)
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def _sources() -> list[Path]:
    paths = [script.DATA]
    for per_seed, _, _ in script.PRED_SOURCES.values():
        paths.extend(per_seed.values())
    # Every source the script treats as mandatory must exist, or the
    # freshness check below would silently pass on a deleted input.
    missing = [str(p) for p in paths if not p.is_file()]
    assert not missing, f"source files the artifact was built from are gone: {missing}"
    return paths


@requires_artifact
def test_bootstrap_is_newer_than_every_file_it_summarises():
    stale = [p for p in _sources() if p.stat().st_mtime > ARTIFACT.stat().st_mtime]
    assert not stale, (
        "coldstart_cluster_bootstrap.json is older than "
        + ", ".join(str(p.relative_to(ROOT)) for p in sorted(stale))
        + f"; the manuscript quotes it, so regenerate it with `{REGENERATE}`"
    )


@requires_artifact
def test_resampling_geometry_is_sane(boot):
    assert boot["replicates"] >= 1000, "the manuscript cites a 1000-replicate run"
    assert boot["test_rows"] == 3469, "the cold-start test fold changed size; recut artifacts"
    assert 0 < boot["drug_clusters"] < boot["test_rows"]

    for res in boot["contrasts"].values():
        for scheme in ("pair_bootstrap", "cluster_bootstrap"):
            stats = res[scheme]
            assert stats["replicates_used"] == boot["replicates"]
            assert stats["ci95_lo"] <= stats["mean_difference"] <= stats["ci95_hi"]
        # Resampling whole drugs must not look more certain than resampling
        # rows; if it ever does, the dyadic weights are broken.
        assert res["cluster_bootstrap"]["sd"] >= res["pair_bootstrap"]["sd"]


@requires_artifact
def test_point_auroc_matches_the_manuscript_macros(boot):
    """The same cold-start means the head-to-head table reports."""
    text = NUMBERS.read_text(encoding="utf-8")

    def macro(name: str) -> float:
        m = re.search(r"\\newcommand\{\\" + name + r"\}\{([0-9.]+)\}", text)
        assert m, f"\\{name} missing from {NUMBERS.relative_to(ROOT)}"
        return float(m.group(1))

    for model, macro_name in (
        ("ecfp4_xgboost", "skXgbColdMean"),
        ("ssi_ddi", "skSsiColdMean"),
        ("gmpnn_cs", "skGmpnnColdMean"),
    ):
        assert boot["point_auroc_mean"][model] == pytest.approx(macro(macro_name), abs=5e-4), (
            f"{model} cold-start mean disagrees with \\{macro_name}; one of the two is stale"
        )


@requires_artifact
def test_pharmagnn_absence_is_still_true(boot):
    """If the missing Kaggle predictions ever land, this bootstrap is incomplete."""
    assert boot["pharmagnn_per_row_predictions_available"] is False
    found = [p for p in PHARMAGNN_COLD_PREDS if p.is_file()]
    assert not found, (
        "per-row PharmaGNN cold-start predictions now exist ("
        + ", ".join(str(p.relative_to(ROOT)) for p in found)
        + f"); rerun `{REGENERATE}` with PharmaGNN included and drop the disclosure "
          "sentence from Results"
    )
