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
