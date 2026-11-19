"""The API must serve the calibrator that section 7.5 measured.

Section 7.5 fitted Platt and isotonic calibrators on each split's validation
set and measured them on test. Platt was recommended per split because it is a
monotone two-parameter map, so AUROC is preserved exactly (cold-start 0.7590
and scaffold 0.6605 did not move) while isotonic cost 0.0034 and 0.0020 with a
validation n of only 2,534 and 4,560.

Item 13 stayed a recommendation rather than deployed code for one reason: a
calibrator is per split, and nothing in the serving path knew which split a
request belonged to. Section 8.5 added the regime detector and section 8.6
routed on it, so that blocker is gone -- a transductive request is a random
split request, and a request with an unseen drug is a cold-start one.

These tests also pin the deliberate limit of the fix. The likelihood band is
left on the raw probability, because section 7.5 measured that the "Safe" band
holds 31-34 percent true positives on both entity splits under raw, isotonic
and Platt alike. Calibration buys honest aggregate probabilities, not
separability, and recutting every published band for no measured separability
gain would be churn.
"""
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from _artifacts import skip_unless_model_backend  # noqa: E402

CALIBRATION_PATH = ROOT / "runs_kaggle" / "calibration_from_validation.json"

TRAINED_PAIR = ("CC(=O)Oc1ccccc1C(=O)O",
                "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O")
UNTRAINED_SMILES = "CC(C)(C)OC(=O)N1CCC(CC1)C#N"


def _coefficients(split):
    data = json.loads(CALIBRATION_PATH.read_text())["splits"]
    return data[split]["platt_coefficients"]


class TestCalibratorLoading:
    def test_each_regime_maps_to_a_split_with_coefficients(self):
        from api.app import REGIME_TO_CALIBRATION_SPLIT, load_calibrators

        calibrators = load_calibrators()
        assert set(REGIME_TO_CALIBRATION_SPLIT) == {
            "transductive", "partially_inductive", "inductive"}
        for regime, split in REGIME_TO_CALIBRATION_SPLIT.items():
            assert split in calibrators, f"{regime} -> {split} has no calibrator"
            assert calibrators[split]["a"] > 0, (
                "a non-positive slope would invert the ranking and destroy the "
                "AUROC that Platt is chosen to preserve"
            )

    def test_an_unseen_drug_is_calibrated_as_cold_start_not_random(self):
        from api.app import REGIME_TO_CALIBRATION_SPLIT

        assert REGIME_TO_CALIBRATION_SPLIT["inductive"] == "cold_start"
        assert REGIME_TO_CALIBRATION_SPLIT["partially_inductive"] == "cold_start"
        assert REGIME_TO_CALIBRATION_SPLIT["transductive"] == "random"

    def test_coefficients_come_from_the_measured_artifact(self):
        from api.app import load_calibrators

        calibrators = load_calibrators()
        for split in ("random", "cold_start", "scaffold"):
            expected = _coefficients(split)
            assert calibrators[split]["a"] == pytest.approx(expected["a"])
            assert calibrators[split]["b"] == pytest.approx(expected["b"])


class TestCalibrationMap:
    def test_the_map_is_the_platt_sigmoid(self):
        from api.app import calibrate_probability

        coefficients = _coefficients("cold_start")
        for raw in (0.0, 0.17, 0.4, 0.5, 0.83, 1.0):
            expected = 1.0 / (1.0 + math.exp(
                -(coefficients["a"] * raw + coefficients["b"])))
            assert calibrate_probability(raw, "inductive") == pytest.approx(
                expected, abs=1e-12)

    def test_the_map_is_strictly_monotone_so_auroc_is_preserved(self):
        from api.app import calibrate_probability

        for regime in ("transductive", "inductive"):
            values = [calibrate_probability(i / 200.0, regime)
                      for i in range(201)]
            assert all(b > a for a, b in zip(values, values[1:])), regime
            assert all(0.0 <= v <= 1.0 for v in values)

    def test_an_unknown_regime_returns_none_instead_of_guessing(self):
        from api.app import calibrate_probability

        assert calibrate_probability(0.5, "unknown") is None
        assert calibrate_probability(0.5, "not_a_regime") is None


class TestResponseFields:
    def _predict(self, *smiles):
        from api.app import build_prediction

        result = build_prediction(*smiles)
        skip_unless_model_backend(result)
        return result

    def test_the_response_carries_the_calibrated_probability(self):
        result = self._predict(*TRAINED_PAIR)
        block = result["calibration"]
        assert block["method"] == "platt"
        assert block["fitted_on"] == "random"
        assert 0.0 <= block["calibrated_probability"] <= 1.0

    def test_an_inductive_response_is_calibrated_on_cold_start(self):
        # Whether the number comes from Platt or from seed bagging, the split
        # it was fitted and measured on must be the cold-start one, never the
        # random one that section 8.4 showed is mostly memorisation.
        result = self._predict(TRAINED_PAIR[0], UNTRAINED_SMILES)
        assert result["calibration"]["fitted_on"] == "cold_start"

    def test_the_calibrated_value_matches_the_reported_raw_value(self):
        from api.app import calibrate_probability

        # The transductive pair, because section 8.7 measured that the bagged
        # path is better left uncalibrated and so reports its own mean.
        result = self._predict(*TRAINED_PAIR)
        raw = result["molecular_ddi_probability"]
        expected = calibrate_probability(raw, result["regime"]["regime"],
                                         backend=result["stage1_backend"])
        assert result["calibration"]["calibrated_probability"] == pytest.approx(
            round(expected, 4), abs=1e-4)

    def test_the_band_still_follows_the_raw_probability(self):
        from src.utils import likelihood_band

        result = self._predict(*TRAINED_PAIR)
        assert result["risk_level"] == likelihood_band(
            result["personalized_risk_score"])[0], (
            "section 7.5 measured no separability gain from calibration, so "
            "recutting the bands would restate every published number for "
            "nothing"
        )

    def test_the_block_says_why_the_band_is_not_recut(self):
        result = self._predict(*TRAINED_PAIR)
        note = result["calibration"]["note"].lower()
        assert "band" in note or "pita" in note
