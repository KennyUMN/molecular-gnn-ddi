"""The exact probability at which the user-facing label changes.

A mutation probe (AUDIT_REPORT.md §7.3) flipped `prob > HIGH_LIKELIHOOD_CUT` to
`>=` in api/app.py and the whole 263-test suite stayed green: no test pinned what
happens at exactly 0.7 or 0.4. For a product whose output is a clinical risk
label, the boundary is part of the contract, so these tests pin it exclusively:
a probability equal to a cut-off falls in the LOWER band.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from api.app import (  # noqa: E402
    HIGH_LIKELIHOOD_CUT,
    MODERATE_LIKELIHOOD_CUT,
    likelihood_band,
)

EPS = 1e-9


def test_cut_offs_are_the_documented_values() -> None:
    assert HIGH_LIKELIHOOD_CUT == 0.7
    assert MODERATE_LIKELIHOOD_CUT == 0.4


@pytest.mark.parametrize(
    "prob, expected_level",
    [
        (0.0, "Safe"),
        (MODERATE_LIKELIHOOD_CUT - EPS, "Safe"),
        (MODERATE_LIKELIHOOD_CUT, "Safe"),
        (MODERATE_LIKELIHOOD_CUT + EPS, "Medium"),
        (0.55, "Medium"),
        (HIGH_LIKELIHOOD_CUT - EPS, "Medium"),
        (HIGH_LIKELIHOOD_CUT, "Medium"),
        (HIGH_LIKELIHOOD_CUT + EPS, "High"),
        (1.0, "High"),
    ],
)
def test_band_boundaries_are_exclusive(prob: float, expected_level: str) -> None:
    """A probability exactly on a cut-off belongs to the band below it."""
    assert likelihood_band(prob)[0] == expected_level


@pytest.mark.parametrize("prob", [0.0, 0.4, 0.5, 0.7, 1.0])
def test_band_returns_three_consistent_fields(prob: float) -> None:
    level, severity, word = likelihood_band(prob)
    assert (level, word) in {
        ("Safe", "low"),
        ("Medium", "moderate"),
        ("High", "high"),
    }
    assert word in severity.lower()


def test_band_is_monotone_in_probability() -> None:
    """Higher probability never yields a less severe label."""
    rank = {"Safe": 0, "Medium": 1, "High": 2}
    probs = [i / 200 for i in range(201)]
    ranks = [rank[likelihood_band(p)[0]] for p in probs]
    assert ranks == sorted(ranks)
