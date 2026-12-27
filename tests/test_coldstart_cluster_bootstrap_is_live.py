"""The cold-start cluster bootstrap must still describe the runs it summarises.

`runs_local/coldstart_cluster_bootstrap.json` backs the cold-start half of the
resampling sensitivity analysis: the 2D-GNN margin over ECFP4+XGBoost holds
when test rows are resampled but widens to include zero once whole drugs are
resampled two-way. The manuscript reads the stored numbers, so a stale artifact
silently publishes old statistics.

PharmaGNN's published structure-keyed cold-start runs saved summary metrics
without model weights, so they can never yield per-row predictions. It is
therefore scored from the Tesla T4 parity lane: the same configuration and code
retrained over the same five seeds. The last two tests here keep that
substitution honest, so the artifact can never present a parity-lane rerun as
the published lane.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

from _artifacts import checkout_write_skew, need_sources

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "audit_coldstart_cluster_bootstrap.py"
ARTIFACT = ROOT / "runs_local" / "coldstart_cluster_bootstrap.json"
NUMBERS = ROOT / "paper" / "jmir" / "numbers.tex"
PHARMAGNN_COLD_PREDS = [
    ROOT / "runs_kaggle" / "seeds_structkeyed" / f"cold_start_s{s}" / "test_predictions.npz"
    for s in (42, 43, 44, 45, 46)
]
PHARMAGNN_T4_COLD_PREDS = [
    ROOT / "runs_kaggle" / "accel_parity_t4" / "head_to_head_preds"
    / f"structkeyed_pharmagnn_cold_start_s{s}.npz"
    for s in (42, 43, 44, 45, 46)
]
PHARMAGNN_T4_SUMMARY = (ROOT / "runs_kaggle" / "accel_parity_t4"
                        / "head_to_head_pharmagnn_structkeyed.json")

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
    # Returns only the present ones, so one gitignored dataset being
    # absent does not stop the per-seed prediction files being checked.
    return need_sources(*paths)


@requires_artifact
def test_bootstrap_is_newer_than_every_file_it_summarises():
    sources = _sources()
    allowance = ARTIFACT.stat().st_mtime + checkout_write_skew(ARTIFACT, *sources)
    stale = [p for p in sources if p.stat().st_mtime > allowance]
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
def test_pharmagnn_is_scored_from_the_declared_parity_lane(boot):
    """The PharmaGNN arm must name the lane it came from and ship that lane's files."""
    assert boot["pharmagnn_per_row_predictions_available"] is True
    assert boot["pharmagnn_lane"] == "accel_parity_t4"
    missing = [p for p in PHARMAGNN_T4_COLD_PREDS if not p.is_file()]
    assert not missing, (
        "the artifact claims a parity-lane PharmaGNN arm but these prediction files are "
        "absent (" + ", ".join(str(p.relative_to(ROOT)) for p in missing)
        + f"); regenerate with `{REGENERATE}` once the Tesla T4 cold-start run is restored"
    )
    note = boot["pharmagnn_note"]
    assert "Tesla T4" in note and "per-row predictions" in note, (
        "pharmagnn_note must still state that the published cold-start runs carry no "
        f"per-row predictions and that this arm is the T4 retrain; got: {note!r}"
    )


@requires_artifact
def test_the_published_cold_start_lane_is_not_silently_substituted(boot):
    """The parity arm is a stand-in; if the published lane ever lands, prefer it."""
    found = [p for p in PHARMAGNN_COLD_PREDS if p.is_file()]
    assert not found, (
        "per-row predictions from the published cold-start lane now exist ("
        + ", ".join(str(p.relative_to(ROOT)) for p in found)
        + f"); rerun `{REGENERATE}` against that lane instead of the Tesla T4 parity "
          "lane and reword the Results sentence that names the substitution"
    )
    t4 = json.loads(PHARMAGNN_T4_SUMMARY.read_text(encoding="utf-8"))
    lane_mean = t4["cold_start"]["pharmagnn"]["auroc"]["mean"]
    assert boot["point_auroc_mean"]["pharmagnn"] == pytest.approx(lane_mean, abs=5e-4), (
        "the bootstrap's PharmaGNN point AUROC must come from the Tesla T4 cold-start "
        f"summary ({lane_mean}), not from the published lane"
    )
