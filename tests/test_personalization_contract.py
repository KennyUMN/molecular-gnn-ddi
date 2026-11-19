"""Constructor overrides and herbal provenance (audit findings CFG-01, HRB-01).

CFG-01: PatientRiskAdjustment(**overrides) used `hasattr` as the filter, so a
typo ('DELTA_CARDIAC' instead of 'DELTA_CARDIAC_QTC') was dropped in silence and
the caller kept the default weight believing it had been overridden.

HRB-01: any herb name of at least MIN_HERBAL_NAME_LEN characters that is absent
from the herbal DB still receives DELTA_HERBAL_DEFAULT. The penalty is a policy
default, not evidence, so the result must say which herbs were unmatched.
"""
import pytest

from src.personalization import PatientRiskAdjustment


def test_known_attribute_override_is_applied():
    adjuster = PatientRiskAdjustment(DELTA_CARDIAC_QTC=0.5)
    assert adjuster.DELTA_CARDIAC_QTC == 0.5


def test_unknown_override_key_raises():
    with pytest.raises(ValueError) as excinfo:
        PatientRiskAdjustment(DELTA_CARDIAC=0.5)
    assert "DELTA_CARDIAC" in str(excinfo.value)


def test_unknown_override_error_names_every_bad_key():
    with pytest.raises(ValueError) as excinfo:
        PatientRiskAdjustment(NOPE=1, ALSO_NOPE=2)
    message = str(excinfo.value)
    assert "NOPE" in message and "ALSO_NOPE" in message


def test_method_names_cannot_be_overridden():
    with pytest.raises(ValueError):
        PatientRiskAdjustment(adjust=lambda *a, **k: None)


def test_unknown_herb_is_reported_as_unmatched():
    result = PatientRiskAdjustment().adjust(0.5, {"herbal_supplements": ["definitelynotanherb"]})
    assert result["delta_herbal"] > 0
    assert result["detail"]["herbal_unmatched"] == ["definitelynotanherb"]


def test_known_herb_is_not_reported_as_unmatched():
    result = PatientRiskAdjustment().adjust(0.5, {"herbal_supplements": ["kunyit"]})
    assert "herbal_unmatched" not in result["detail"]


def test_herbal_penalty_is_capped():
    many = [f"unknownherb{i}" for i in range(20)]
    result = PatientRiskAdjustment().adjust(0.5, {"herbal_supplements": many})
    assert result["delta_herbal"] == pytest.approx(PatientRiskAdjustment.DELTA_HERBAL_MAX)
