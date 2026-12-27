"""The scaffold cluster bootstrap must still describe the runs it summarises.

`runs_local/scaffold_cluster_bootstrap.json` backs the sentence in Statistical
Analysis and the matching caveat in Limitations: PharmaGNN's scaffold margins
hold when test rows are resampled, but widen to include zero once whole
Bemis-Murcko scaffold families are resampled two-way. The manuscript reads the
stored numbers, so a stale artifact silently publishes old statistics.

This module checks that the artifact is younger than the data and prediction
files it was derived from, that its point differences still agree with the
same-split comparison the rest of the paper is built on, and that the weighted
AUROC the bootstrap relies on is the real thing: with unit weights it must
equal `sklearn.metrics.roc_auc_score`, and with integer weights it must equal the
AUROC of the row-replicated table, ties included.

The 1000-replicate run costs minutes of RDKit and resampling work, so it is not
repeated here; what is tested is whether the stored numbers are current and
whether the estimator under them is correct.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from _artifacts import checkout_write_skew, need_sources

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "audit_scaffold_cluster_bootstrap.py"
ARTIFACT = ROOT / "runs_local" / "scaffold_cluster_bootstrap.json"
SAME_SPLIT = ROOT / "runs_local" / "scaffold_same_split_comparison.json"

REGENERATE = ".venv/bin/python scripts/audit_scaffold_cluster_bootstrap.py"
MISSING = (f"{ARTIFACT.relative_to(ROOT)} absent (the local scaffold sweep is "
           f"not in this clone); regenerate it with `{REGENERATE}`")

# The bootstrap names models, the same-split comparison names feature sets.
SAME_SPLIT_NAMES = {"ecfp4_xgboost": "ecfp4_xgb", "ssi_ddi": "ssi_ddi", "gmpnn_cs": "gmpnn_cs"}


def _load_script():
    """The bootstrap script itself, so its source list lives in one place."""
    spec = importlib.util.spec_from_file_location("audit_scaffold_cluster_bootstrap", SCRIPT)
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
    audit = script.load_acyclic_audit()
    paths = [audit.DATA]
    for per_seed, _, _ in audit.PRED_SOURCES.values():
        paths.extend(per_seed.values())
    # Every source the script treats as mandatory must exist, or the
    # freshness check below would silently pass on a deleted input.
    # Returns only the present ones, so one gitignored dataset being
    # absent does not stop the per-seed prediction files being checked.
    return need_sources(*paths)


def test_weighted_auroc_matches_sklearn_with_unit_weights():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, size=400).astype(float)
    # Coarse rounding forces ties, which is where a rank estimator goes wrong.
    scores = np.round(rng.random(400), 2)
    scorer = script.WeightedAuroc(labels, scores)
    assert scorer(np.ones_like(labels)) == pytest.approx(roc_auc_score(labels, scores), abs=1e-12)


def test_integer_weights_equal_row_replication():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, size=200).astype(float)
    scores = np.round(rng.random(200), 2)
    weights = rng.integers(0, 4, size=200).astype(float)
    if labels[weights > 0].sum() == 0 or (1 - labels[weights > 0]).sum() == 0:
        pytest.skip("degenerate draw")
    replicated = np.repeat(np.arange(labels.size), weights.astype(int))
    expected = roc_auc_score(labels[replicated], scores[replicated])
    assert script.WeightedAuroc(labels, scores)(weights) == pytest.approx(expected, abs=1e-12)


@requires_artifact
def test_bootstrap_is_newer_than_every_file_it_summarises():
    sources = _sources()
    allowance = ARTIFACT.stat().st_mtime + checkout_write_skew(ARTIFACT, *sources)
    stale = [p for p in sources if p.stat().st_mtime > allowance]
    assert not stale, (
        "scaffold_cluster_bootstrap.json is older than "
        + ", ".join(str(p.relative_to(ROOT)) for p in sorted(stale))
        + f"; the manuscripts quote it, so regenerate it with `{REGENERATE}`"
    )


@requires_artifact
def test_point_differences_match_the_same_split_comparison(boot):
    if not SAME_SPLIT.is_file():
        pytest.skip(f"{SAME_SPLIT.relative_to(ROOT)} absent")
    stored = json.loads(SAME_SPLIT.read_text(encoding="utf-8"))
    for boot_name, same_split_name in SAME_SPLIT_NAMES.items():
        assert boot["pharmagnn_minus_baseline"][boot_name]["point_difference"] == pytest.approx(
            stored["baselines"][same_split_name]["pharmagnn_minus_baseline"]["difference"], abs=5e-4
        ), f"{boot_name} margin disagrees between the two scaffold artifacts"


@requires_artifact
def test_resampling_geometry_is_sane(boot):
    assert boot["replicates"] >= 1000, "the manuscript cites a 1000-replicate run"
    assert boot["test_rows"] == 8873, "the scaffold test fold changed size; recut artifacts"
    assert 0 < boot["scaffold_clusters"] < boot["test_rows"]

    for res in boot["pharmagnn_minus_baseline"].values():
        for scheme in ("pair_bootstrap", "cluster_bootstrap"):
            stats = res[scheme]
            assert stats["replicates_used"] == boot["replicates"]
            assert stats["ci95_lo"] <= stats["mean_difference"] <= stats["ci95_hi"]
        # Resampling whole ring systems must not look more certain than
        # resampling rows; if it ever does, the dyadic weights are broken.
        assert res["cluster_bootstrap"]["sd"] >= res["pair_bootstrap"]["sd"]
