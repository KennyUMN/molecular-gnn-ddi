"""Stage 2 must use every documented input and reject unusable numbers."""
import math

import pytest

from src.personalization import PatientRiskAdjustment

S_MOL = 0.42
NAN = float("nan")


@pytest.fixture
def adjuster():
    return PatientRiskAdjustment()


def test_cardiac_risk_alias_matches_has_qtc_risk(adjuster):
    by_alias = adjuster.adjust(S_MOL, {"cardiac_risk": True})
    by_flag = adjuster.adjust(S_MOL, {"has_qtc_risk": True})
    assert by_alias["tier_used"] == 3
    assert by_alias["delta_cardiac"] == adjuster.DELTA_CARDIAC_QTC
    assert by_alias["risk_score"] == by_flag["risk_score"]


def test_cardiac_risk_is_not_dropped_next_to_demographics(adjuster):
    result = adjuster.adjust(S_MOL, {"cardiac_risk": True, "age": 70})
    assert result["tier_used"] == 3
    assert result["delta_cardiac"] == adjuster.DELTA_CARDIAC_QTC


@pytest.mark.parametrize("field", ["egfr", "age", "baseline_qtc"])
@pytest.mark.parametrize("bad", [NAN, math.inf, -math.inf])
def test_non_finite_patient_number_is_rejected(adjuster, field, bad):
    with pytest.raises(ValueError, match=field):
        adjuster.adjust(S_MOL, {field: bad})


@pytest.mark.parametrize("bad", [NAN, math.inf, 1.7, -0.2])
def test_molecular_probability_must_be_a_probability(adjuster, bad):
    with pytest.raises(ValueError, match="s_mol"):
        adjuster.adjust(bad, {"age": 70})


def test_boundary_probabilities_stay_valid(adjuster):
    for s_mol in (0.0, 1.0):
        risk = adjuster.adjust(s_mol, {"age": 70, "egfr": 10})["risk_score"]
        assert 0.0 <= risk <= 1.0
