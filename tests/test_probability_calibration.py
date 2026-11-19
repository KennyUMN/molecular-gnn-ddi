"""The stored calibration must be usable without the fitting environment.

`data/fit_probability_calibration.py` fits on the validation split and measures
on test (AUDIT_REPORT.md section 7.5). Deployment will not re-fit; it will read
`runs_kaggle/calibration_from_validation.json` and apply two numbers. These
tests pin that the artifact carries what deployment needs, and pin the finding
that matters: calibration does not rescue the "Safe" band on unseen drugs.
"""
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CALIBRATION = ROOT / "runs_kaggle" / "calibration_from_validation.json"
ENTITY_SPLITS = ("cold_start", "scaffold")

pytestmark = pytest.mark.skipif(
    not CALIBRATION.exists(),
    reason="run data/fit_probability_calibration.py first",
)


@pytest.fixture(scope="module")
def splits():
    return json.loads(CALIBRATION.read_text(encoding="utf-8"))["splits"]


def test_every_split_stores_deployable_platt_coefficients(splits):
    for name, data in splits.items():
        coefficients = data["platt_coefficients"]
        assert set(coefficients) == {"a", "b"}, name
        assert math.isfinite(coefficients["a"]), name
        assert coefficients["a"] > 0, (
            f"{name}: a negative slope would invert the ranking"
        )


def test_platt_coefficients_reproduce_a_probability_in_range(splits):
    for name, data in splits.items():
        a, b = data["platt_coefficients"]["a"], data["platt_coefficients"]["b"]
        previous = -1.0
        for step in range(101):
            calibrated = 1.0 / (1.0 + math.exp(-(a * (step / 100.0) + b)))
            assert 0.0 <= calibrated <= 1.0, name
            assert calibrated >= previous, f"{name}: not monotone at {step}"
            previous = calibrated


def test_platt_preserves_auroc_exactly(splits):
    """A monotone two-parameter map cannot reorder pairs, so AUROC must hold."""
    for name, data in splits.items():
        assert data["platt_fitted_on_val"]["auroc"] == pytest.approx(
            data["raw"]["auroc"], abs=1e-12), name


def test_calibration_reduces_expected_calibration_error_out_of_sample(splits):
    for name, data in splits.items():
        best = min(data["isotonic_fitted_on_val"]["ece_10bin"],
                   data["platt_fitted_on_val"]["ece_10bin"])
        assert best < data["raw"]["ece_10bin"], name


def test_scaffold_raw_brier_is_worse_than_a_constant_but_platt_is_not(splits):
    scaffold = splits["scaffold"]
    constant = scaffold["raw"]["brier_of_constant_base_rate"]
    assert scaffold["raw"]["brier"] > constant, (
        "section 7.5 rests on raw scaffold losing to the base rate"
    )
    assert scaffold["platt_fitted_on_val"]["brier"] < constant


@pytest.mark.parametrize("split", ENTITY_SPLITS)
@pytest.mark.parametrize("variant", ["raw", "isotonic_fitted_on_val",
                                     "platt_fitted_on_val"])
def test_calibration_does_not_rescue_the_safe_band(splits, split, variant):
    """The headline of section 7.5: aggregate honesty is not separability."""
    rate = splits[split][variant]["bands"]["Safe"]["actual_positive_rate"]
    assert 0.25 < rate < 0.40, (
        f"{split}/{variant}: 'Safe' positive rate {rate:.3f} moved out of the "
        "31-34% range the report documents; rewrite section 7.5 before "
        "loosening this bound"
    )
