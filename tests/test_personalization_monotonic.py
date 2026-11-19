"""A risk-raising adjustment must never lower the risk score.

Stage 2 converts s_mol to logit space, adds the deltas, then converts back.
The clamp in that round trip (`max(s_mol, EPS) / max(1 - s_mol, EPS)`) is not a
true inverse near p=0 and p=1, so at the top of the range the clamp loss can
exceed the delta's gain and a strictly positive total_delta came back *below*
the input probability. The magnitude is ~1e-6, but the direction is a contract
violation, so these tests pin the direction rather than the magnitude.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.personalization import PatientRiskAdjustment

# Tier 2 with an elderly patient produces demographic risk only: every delta
# is >= 0, so the result must be >= s_mol at every probability.
RAISING_PROFILE = {"tier": 2, "age": 80}

BOUNDARY_PROBABILITIES = [0.0, 1e-9, 1e-6, 0.001, 0.25, 0.5, 0.75, 0.999, 1.0 - 1e-9, 1.0]


@pytest.fixture
def engine():
    return PatientRiskAdjustment()


def _total_delta(result):
    return sum(
        result[key]
        for key in ("delta_demo", "delta_renal", "delta_pgx", "delta_cardiac", "delta_herbal")
    )


@pytest.mark.parametrize("s_mol", BOUNDARY_PROBABILITIES)
def test_positive_delta_never_lowers_risk(engine, s_mol):
    result = engine.adjust(s_mol, RAISING_PROFILE)
    assert _total_delta(result) > 0, "fixture must produce a risk-raising profile"
    assert result["risk_score"] >= s_mol


@pytest.mark.parametrize("s_mol", BOUNDARY_PROBABILITIES)
def test_risk_score_stays_a_probability(engine, s_mol):
    result = engine.adjust(s_mol, RAISING_PROFILE)
    assert 0.0 <= result["risk_score"] <= 1.0


def test_negative_delta_never_raises_risk(engine):
    """A protective adjustment must not increase risk at the bottom of the range."""
    protective = PatientRiskAdjustment(DELTA_AGE_65=-0.5)
    for s_mol in BOUNDARY_PROBABILITIES:
        result = protective.adjust(s_mol, RAISING_PROFILE)
        assert _total_delta(result) < 0
        assert result["risk_score"] <= s_mol


def test_zero_delta_is_exact_identity(engine):
    """Tier 1 and zero-delta paths must return s_mol untouched."""
    for s_mol in BOUNDARY_PROBABILITIES:
        assert engine.adjust(s_mol, {"tier": 1})["risk_score"] == s_mol


def test_adjustment_is_monotonic_in_s_mol(engine):
    """A higher molecular probability must never yield a lower adjusted risk."""
    scores = [engine.adjust(p, RAISING_PROFILE)["risk_score"] for p in BOUNDARY_PROBABILITIES]
    assert scores == sorted(scores)
