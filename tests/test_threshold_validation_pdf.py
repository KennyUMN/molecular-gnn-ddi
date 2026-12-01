"""Band statistics behind the threshold-validation PDF, on synthetic data."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "archive", "generators"))

from generate_threshold_validation_pdf import crude_faers_tiers, heldout_tiers, independent_examples  # noqa: E402


def test_heldout_tiers_counts_true_interactions_per_band():
    y = np.array([0, 0, 1, 1, 0, 1, 1, 1])
    p = np.array([0.1, 0.4, 0.2, 0.5, 0.7, 0.71, 0.9, 0.99])
    out = heldout_tiers(y, p)
    assert (out["safe"]["n"], out["safe"]["k"]) == (3, 1)
    assert (out["medium"]["n"], out["medium"]["k"]) == (2, 1)
    assert (out["high"]["n"], out["high"]["k"]) == (3, 3)
    assert out["high"]["rate"] == 1.0
    assert out["medium"]["ci"][0] < 0.5 < out["medium"]["ci"][1]


def test_heldout_tiers_handles_an_empty_band():
    out = heldout_tiers(np.array([1.0]), np.array([0.9]))
    assert out["safe"] == {"n": 0, "k": 0, "rate": None, "ci": None}


def test_crude_faers_tiers_reports_median_rate_and_share_with_cases():
    rows = [{"tier": "high", "n_both": 1000, "cases": 10},
            {"tier": "high", "n_both": 1000, "cases": 30},
            {"tier": "high", "n_both": 1000, "cases": 2},
            {"tier": "safe", "n_both": 500, "cases": 0}]
    out = crude_faers_tiers(rows)
    assert out["high"]["median_rate"] == 10
    assert abs(out["high"]["share_with_cases"] - 2 / 3) < 1e-9
    assert out["safe"]["median_rate"] == 0 and out["safe"]["share_with_cases"] == 0
    assert out["medium"] == {"n": 0, "median_rate": None, "share_with_cases": None}


def test_independent_examples_drops_pairs_sharing_a_report():
    def ex(pair, ids):
        return {"pair": pair, "sample_reports": [{"safetyreportid": i} for i in ids]}
    kept = independent_examples([ex("A + B", ["1", "2"]), ex("A + C", ["1", "3"]), ex("D + E", ["4"])])
    assert [e["pair"] for e in kept] == ["D + E"]
