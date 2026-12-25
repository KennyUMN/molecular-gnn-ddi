"""The K-fold scaffold CV artifacts must stay internally consistent.

`tools/scaffold_kfold_cv.py` answers the limitation that every scaffold number
in the manuscript came from ONE fixed Bemis-Murcko partition. Two protocols are
stored: ringless drugs keyed individually (`scaffold_kfold_cv.json`) and every
pair touching a ringless drug dropped (`scaffold_kfold_cv_acyclic_excluded.json`).

These checks recompute the aggregates from the per-fold rows, so a hand-edited
summary, a re-run that only partly overwrote the file, or a protocol mix-up
fails here instead of reaching the manuscript. They do not re-train anything.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = {
    "stratify": ROOT / "runs_local" / "scaffold_kfold_cv.json",
    "exclude": ROOT / "runs_local" / "scaffold_kfold_cv_acyclic_excluded.json",
}


def _load(protocol: str) -> dict:
    path = ARTIFACTS[protocol]
    if not path.is_file():
        pytest.skip(f"{path.relative_to(ROOT)} missing; run tools/scaffold_kfold_cv.py --acyclic {protocol}")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(params=sorted(ARTIFACTS))
def artifact(request) -> dict:
    return _load(request.param)


@pytest.mark.parametrize("protocol", sorted(ARTIFACTS))
def test_protocol_label_matches_the_file_it_was_written_to(protocol: str) -> None:
    """The file named for a protocol must carry that protocol's label, so a run
    written over the wrong path cannot be cited as the other protocol."""
    assert _load(protocol)["acyclic_protocol"] == protocol


def test_every_fold_is_evaluated_and_nonempty(artifact: dict) -> None:
    folds = artifact["folds"]
    assert len(artifact["per_fold"]) == folds
    seen = set()
    for entry in artifact["per_fold"]:
        assert entry["test_fold"] not in seen, "a fold index was scored twice"
        seen.add(entry["test_fold"])
        assert entry["val_fold"] != entry["test_fold"], "validation and test share a fold"
        assert entry["n_test"] >= 200 and entry["n_val"] > 0 and entry["n_train"] > 0
        assert entry["straddlers_dropped"] > 0, (
            "no pair straddled train and evaluation folds, which cannot happen under an "
            "entity split: the fold assignment is not scaffold-grouped")
        assert 0.3 < entry["test_positive_rate"] < 0.7
    assert seen == set(range(folds))


def test_aggregates_are_recomputable_from_the_per_fold_rows(artifact: dict) -> None:
    import statistics

    gnn = [e["gnn"]["auroc"] for e in artifact["per_fold"]]
    assert artifact["gnn_auroc"]["mean"] == pytest.approx(statistics.fmean(gnn), abs=5e-5)
    assert artifact["gnn_auroc"]["sd"] == pytest.approx(statistics.stdev(gnn), abs=5e-5)
    if artifact.get("xgb_auroc") is None:
        pytest.skip("CV ran with --skip_xgb; no paired comparison to check")
    xgb = [e["xgb"]["auroc"] for e in artifact["per_fold"]]
    diffs = [e["gnn_minus_xgb_auroc"] for e in artifact["per_fold"]]
    assert artifact["xgb_auroc"]["mean"] == pytest.approx(statistics.fmean(xgb), abs=5e-5)
    for fold_diff, g, x in zip(diffs, gnn, xgb):
        # Each stored field is rounded to 6 decimals independently, so the
        # recomputed difference can sit 1 unit in the last place away.
        assert fold_diff == pytest.approx(g - x, abs=2e-6)
    pt = artifact["paired_t"]
    assert pt["mean_diff"] == pytest.approx(statistics.fmean(diffs), abs=1e-6)
    assert pt["folds_favouring_gnn"] == sum(1 for d in diffs if d > 0)
    assert pt["df"] == artifact["folds"] - 1
    assert pt["ci95"][0] < pt["mean_diff"] < pt["ci95"][1]


def test_paired_t_statistic_matches_scipy(artifact: dict) -> None:
    stats = pytest.importorskip("scipy.stats")
    if artifact.get("paired_t") is None:
        pytest.skip("CV ran with --skip_xgb")
    gnn = [e["gnn"]["auroc"] for e in artifact["per_fold"]]
    xgb = [e["xgb"]["auroc"] for e in artifact["per_fold"]]
    t_stat, p_value = stats.ttest_rel(gnn, xgb)
    assert artifact["paired_t"]["t"] == pytest.approx(float(t_stat), abs=5e-4)
    assert artifact["paired_t"]["p_value"] == pytest.approx(float(p_value), abs=5e-6)


def test_the_two_protocols_differ_in_the_documented_direction() -> None:
    stratified, excluded = _load("stratify"), _load("exclude")
    assert stratified["ringless_families"] > 0
    assert excluded["rows_dropped"]["acyclic_excluded"] > 0, (
        "the exclude protocol dropped no ringless pair, so it is not the stricter protocol")
    assert stratified["rows_dropped"]["acyclic_excluded"] == 0
    assert excluded["rows_eligible"] < stratified["rows_eligible"]
    assert stratified["config"] == excluded["config"], (
        "the 2 protocols were run under different hyperparameters and cannot be compared")


def test_the_cv_used_the_structure_keyed_table(artifact: dict) -> None:
    # The single-partition scaffold claim it is meant to back lives on the
    # stereo-insensitive structure-keyed table, not on the raw TDC export.
    assert artifact["dataset"].endswith("tdc_drugbank_ddi_structkeyed.csv")
    assert artifact["config"]["batch_size"] == 256
    assert artifact["config"]["lr"] == pytest.approx(1e-3)
    assert artifact["config"]["hidden_dim"] == 64 and artifact["config"]["layers"] == 3
    assert artifact["config"]["max_steps"] == 0, "a capped-step smoke run was published as a CV"


def test_manuscript_macros_match_the_cv_artifacts() -> None:
    """The DOCX builder must print these folds, not a hand-copied pair of numbers."""
    import importlib.util

    builder = ROOT / "paper" / "jmir" / "build_jmir_docx.py"
    for path in ARTIFACTS.values():
        if not path.is_file():
            pytest.skip(f"{path.relative_to(ROOT)} missing; run tools/scaffold_kfold_cv.py")
    spec = importlib.util.spec_from_file_location("build_jmir_docx", builder)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    macros = module.load_extra_split_stats(ROOT)
    for prefix, protocol in (("scafCv", "stratify"), ("scafCvRing", "exclude")):
        art = _load(protocol)
        pt = art["paired_t"]
        assert macros[f"{prefix}Folds"] == str(art["folds"])
        # The manuscript discloses the reduced budget, so pin it to the artifact.
        assert macros[f"{prefix}Epochs"] == str(int(art["config"]["epochs"]))
        assert macros[f"{prefix}Patience"] == str(int(art["config"]["patience"]))
        assert macros[f"{prefix}GnnMean"] == f"{art['gnn_auroc']['mean']:.4f}"
        assert macros[f"{prefix}XgbMean"] == f"{art['xgb_auroc']['mean']:.4f}"
        assert macros[f"{prefix}Diff"] == f"{pt['mean_diff']:+.4f}"
        assert macros[f"{prefix}FoldsFav"] == str(pt["folds_favouring_gnn"])
        lo, hi = pt["ci95"]
        assert macros[f"{prefix}DiffCi"] == f"[{lo:+.4f}, {hi:+.4f}]".replace("-", "\u2212")
