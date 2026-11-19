"""Threshold-tier validation math, on synthetic counts (no network)."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))

from validate_faers_ddi_reports import is_signal, risk_ratio, tier, tier_table, wilson  # noqa: E402


def test_tier_uses_the_api_cutoffs():
    assert [tier(s) for s in (0.1, 0.4, 0.41, 0.7, 0.71)] == ["safe", "safe", "medium", "medium", "high"]


def test_signal_needs_positive_lower_bound_and_min_cases():
    est = {"est": 1.0, "lo": 0.5, "hi": 1.5}
    assert is_signal(est, 3)
    assert not is_signal(est, 2)
    assert not is_signal({"est": 0.2, "lo": -0.1, "hi": 0.5}, 50)
    assert not is_signal(None, 0)


def test_wilson_interval_brackets_the_proportion():
    lo, hi = wilson(20, 100)
    assert lo < 0.2 < hi and 0.12 < lo and hi < 0.30
    assert wilson(0, 0) is None


def test_risk_ratio_is_one_for_equal_rates_and_none_for_empty_cells():
    rr = risk_ratio(10, 100, 20, 200)
    assert abs(rr["rr"] - 1.0) < 1e-9 and rr["lo"] < 1 < rr["hi"]
    assert risk_ratio(30, 100, 10, 100)["lo"] > 1
    assert risk_ratio(0, 100, 10, 100) is None


def test_tier_table_counts_pairs_and_reports_per_tier():
    rows = [
        {"tier": "high", "signal": True, "n_ab": 1000, "x_ab": 30},
        {"tier": "high", "signal": False, "n_ab": 1000, "x_ab": 0},
        {"tier": "safe", "signal": False, "n_ab": 500, "x_ab": 1},
    ]
    table = tier_table(rows)
    assert table["high"]["n_pairs"] == 2 and table["high"]["signal_rate"] == 0.5
    assert table["high"]["cases_per_1000_co_reports"] == 15.0
    assert table["safe"]["n_signal"] == 0
    assert table["medium"]["n_pairs"] == 0 and table["medium"]["signal_rate"] is None
