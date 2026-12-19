"""Guards for `tools/aggregate_seed_runs.py`, the thing that turns runs into claims.

Audit recommendation 8 forbids publishing an entity-split number from one seed.
This aggregator is what the documents will quote, so the properties worth pinning
are the ones a reader relies on: a single seed must never be dressed up as a
distribution, the spread must be the real sample sd, and the significance verdict
against the fingerprint baseline must follow from the numbers rather than from
hope. The arithmetic is checked against values computed by hand, not against the
tool's own output.
"""

from __future__ import annotations

import importlib.util
import json
import statistics
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "aggregate_seed_runs.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("aggregate_seed_runs", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


agg = _load_tool()


def _write_run(root: Path, split: str, seed: int, auroc: float, rows: int = 3333):
    run = root / f"{split}_s{seed}"
    run.mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps({
        "split": split,
        "best_val_auroc": auroc - 0.01,
        "epochs_run": 24,
        "test_rows": rows,
        "test": {"auroc": auroc, "auprc": auroc - 0.02, "accuracy": 0.69,
                 "f1": 0.67, "precision": 0.72, "recall": 0.62},
    }))
    return run


def test_collect_ignores_directories_that_are_not_seed_runs(tmp_path):
    _write_run(tmp_path, "cold_start", 42, 0.74)
    (tmp_path / "baseline_xgb").mkdir()
    (tmp_path / "cold_start_s99").mkdir()  # no summary.json: an interrupted run
    (tmp_path / "scaffold_sXX").mkdir()

    runs = agg.collect(tmp_path)

    assert set(runs) == {"cold_start"}
    assert sorted(runs["cold_start"]) == [42]


def test_summarize_reports_the_sample_sd_and_a_widening_ci(tmp_path):
    values = [0.7408, 0.6986, 0.7830]

    out = agg.summarize(values)

    assert out["n"] == 3
    assert out["mean"] == round(statistics.fmean(values), 4)
    assert out["sd"] == round(statistics.stdev(values), 4)
    # dof = 2 -> t = 4.303, so three seeds buy a CI far wider than the sd.
    assert out["ci95_half_width"] > out["sd"]


def test_one_seed_is_never_dressed_up_as_a_distribution(tmp_path):
    out = agg.summarize([0.9493])

    assert out["n"] == 1
    assert out["sd"] == 0.0
    assert "ci95_half_width" not in out, (
        "a lone run has no confidence interval; emitting one would license "
        "exactly the single-seed claim recommendation 8 rules out")


def test_welch_needs_seeds_on_both_sides():
    assert agg.welch_t([0.74, 0.70, 0.78], [0.7243]) is None
    assert agg.welch_t([0.7408], [0.72, 0.73, 0.71]) is None


def test_welch_statistic_matches_the_hand_computation():
    gnn = [0.7408, 0.6986, 0.7830]
    xgb = [0.7243, 0.7210, 0.7260]

    out = agg.welch_t(gnn, xgb)

    mean_difference = statistics.fmean(gnn) - statistics.fmean(xgb)
    standard_error = (statistics.variance(gnn) / 3
                      + statistics.variance(xgb) / 3) ** 0.5
    assert out["difference"] == round(mean_difference, 4)
    assert out["t"] == round(mean_difference / standard_error, 3)
    assert 1.0 < out["dof"] <= 4.0


def test_a_spread_wider_than_the_gap_is_reported_as_not_significant(tmp_path):
    """The audit's actual finding, reproduced end to end through the tool."""
    for seed, auroc in ((42, 0.7408), (43, 0.6986), (44, 0.7830)):
        _write_run(tmp_path, "cold_start", seed, auroc)
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"cold_start": {"per_seed": {
        "42": {"auroc": 0.7243}, "43": {"auroc": 0.7210},
        "44": {"auroc": 0.7260}}}}))
    out_path = tmp_path / "seed_variance.json"

    runs = agg.collect(tmp_path)
    assert sorted(runs["cold_start"]) == [42, 43, 44]
    import sys
    argv = sys.argv
    sys.argv = ["aggregate_seed_runs.py", str(tmp_path),
                "--baseline", str(baseline), "--out", str(out_path)]
    try:
        agg.main()
    finally:
        sys.argv = argv

    report = json.loads(out_path.read_text())["cold_start"]
    comparison = report["vs_ecfp4_xgb"]
    assert report["auroc"]["mean"] == 0.7408
    assert comparison["significant_at_0.05"] is False
    assert abs(comparison["welch"]["t"]) < comparison["t_critical_0.05"]


def test_main_refuses_a_directory_with_no_runs(tmp_path):
    import sys
    argv = sys.argv
    sys.argv = ["aggregate_seed_runs.py", str(tmp_path)]
    try:
        with pytest.raises(SystemExit):
            agg.main()
    finally:
        sys.argv = argv


def _write_provenance_run(root: Path, seed: int, *, rdkit_version=None,
                          rows=(199496, 4840, 8873), auroc=0.6359):
    """A scaffold run that records which RDKit build cut its split."""
    run = root / f"scaffold_s{seed}"
    run.mkdir(parents=True)
    summary = {"split": "scaffold", "best_val_auroc": auroc - 0.01,
               "epochs_run": 24, "train_rows": rows[0], "val_rows": rows[1],
               "test_rows": rows[2],
               "test": {"auroc": auroc, "auprc": auroc - 0.02}}
    if rdkit_version is not None:
        summary["rdkit_version"] = rdkit_version
    (run / "summary.json").write_text(json.dumps(summary))
    return run


def _run_main(root, out_path):
    import sys
    argv = sys.argv
    sys.argv = ["aggregate_seed_runs.py", str(root), "--out", str(out_path)]
    try:
        agg.main()
    finally:
        sys.argv = argv


def test_seeds_cut_by_two_rdkit_builds_are_never_averaged(tmp_path):
    """The defect this field exists for, reproduced end to end.

    A scaffold split is RDKit's Murcko scaffold, so two builds give two test
    sets under one `--split scaffold`. Averaging them, or Welch-testing the
    average against a baseline cut by only one of them, reports a split
    difference as a model difference.
    """
    _write_provenance_run(tmp_path, 42, rdkit_version="2023.09.6")
    _write_provenance_run(tmp_path, 43, rdkit_version="2024.03.5",
                          rows=(199369, 4855, 8871))

    with pytest.raises(SystemExit) as exit_info:
        _run_main(tmp_path, tmp_path / "out.json")

    message = str(exit_info.value)
    assert "rdkit_version" in message and "test_rows" in message, message
    assert not (tmp_path / "out.json").exists(), (
        "a mismatched sweep must leave no artifact behind for a document to "
        "quote; refusing to write is the point")


def test_matching_row_counts_alone_do_not_excuse_a_build_mismatch(tmp_path):
    """Two builds can agree on the counts and still cut different pairs.

    8,873 rows from one build and 8,873 from another are not the same 8,873
    rows, so the sizes are necessary evidence and not sufficient evidence.
    """
    _write_provenance_run(tmp_path, 42, rdkit_version="2023.09.6")
    _write_provenance_run(tmp_path, 43, rdkit_version="2024.03.5")

    with pytest.raises(SystemExit, match="rdkit_version"):
        _run_main(tmp_path, tmp_path / "out.json")


def test_an_unrecorded_seed_cannot_vouch_for_a_recorded_one(tmp_path):
    """Mixed provenance: equal counts, one build known, one unknown.

    Ignoring the unknown seed would leave only the row counts, which the test
    above shows two builds can share.
    """
    _write_provenance_run(tmp_path, 42)
    _write_provenance_run(tmp_path, 43, rdkit_version="2023.09.6")

    with pytest.raises(SystemExit, match="some seeds record rdkit_version"):
        _run_main(tmp_path, tmp_path / "out.json")
    assert not (tmp_path / "out.json").exists()

def test_runs_predating_the_field_still_aggregate(tmp_path):
    """Every sweep already on disk lacks `rdkit_version`; None is not a conflict."""
    _write_provenance_run(tmp_path, 42, auroc=0.6481)
    _write_provenance_run(tmp_path, 43, auroc=0.6266)
    out_path = tmp_path / "out.json"

    _run_main(tmp_path, out_path)

    report = json.loads(out_path.read_text())["scaffold"]
    assert report["rdkit_version"] == [None], (
        "an unrecorded build must be reported as unknown rather than silently "
        "omitted, so a reader can see the provenance is missing")
    assert report["auroc"]["n"] == 2


def test_one_recorded_build_passes_through_to_the_report(tmp_path):
    _write_provenance_run(tmp_path, 42, rdkit_version="2023.09.6", auroc=0.6481)
    _write_provenance_run(tmp_path, 43, rdkit_version="2023.09.6", auroc=0.6266)
    out_path = tmp_path / "out.json"

    _run_main(tmp_path, out_path)

    assert json.loads(out_path.read_text())["scaffold"]["rdkit_version"] == \
        ["2023.09.6"]


def test_the_trainer_records_the_build_that_cut_the_split():
    """Without this line in kaggle_train.py the guard above can never fire."""
    source = (ROOT / "kaggle_train.py").read_text(encoding="utf-8")
    assert '"rdkit_version": rdkit.__version__' in source, (
        "kaggle_train.py must write rdkit_version into summary.json; the "
        "aggregator's split-provenance guard reads nothing else")
