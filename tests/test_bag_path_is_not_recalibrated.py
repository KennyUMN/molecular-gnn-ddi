"""The ensemble path must not be run through a single-seed calibrator.

Section 7.6 wired the Platt calibrator of 7.5 into the API, with the split
chosen by the regime detector. Section 8.7 then measured that this was the
wrong map for the path 8.6 actually serves: 7.5 fitted its cold-start
coefficients on the seed-42 checkpoint, while 8.6 answers unseen-drug pairs
with the 3-seed bag.

Averaging three disagreeing seeds pulls probabilities toward the middle, and
that shrinkage is itself a calibration. Measured on the cold-start test set
(runs_kaggle/calibration_bag3.json, fitted on validation, n_test 3,333):

    seed 42 raw                 brier 0.2248  ece 0.1408  auroc 0.7590
    seed 42 + Platt             brier 0.2089  ece 0.0803  auroc 0.7590
    3-seed bag raw              brier 0.1995  ece 0.0623  auroc 0.7722
    bag + seed-42 Platt         brier 0.2015  ece 0.0756  auroc 0.7722
    bag + its own Platt         brier 0.2011  ece 0.0715  auroc 0.7722

The bag raw beats every calibrated variant of itself. Bagging buys more
calibration than calibration does, and stacking a calibrator on top undoes
part of the gain. So the ensemble path reports raw and says why.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from _artifacts import skip_unless_model_backend  # noqa: E402

BAG_PATH = ROOT / "runs_kaggle" / "calibration_bag3.json"

TRAINED_PAIR = ("CC(=O)Oc1ccccc1C(=O)O",
                "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O")
UNTRAINED_SMILES = "CC(C)(C)OC(=O)N1CCC(CC1)C#N"


@pytest.fixture(scope="module")
def bag():
    return json.loads(BAG_PATH.read_text())


class TestMeasurement:
    def test_the_bag_is_better_calibrated_raw_than_the_single_seed(self, bag):
        assert bag["bag_raw"]["ece_10bin"] < bag["seed42_raw"]["ece_10bin"]
        assert bag["bag_raw"]["brier"] < bag["seed42_raw"]["brier"]

    def test_calibrating_the_bag_does_not_improve_it(self, bag):
        raw = bag["bag_raw"]["ece_10bin"]
        assert bag["bag_platt_fitted_on_val"]["ece_10bin"] > raw
        assert bag["bag_isotonic_fitted_on_val"]["ece_10bin"] > raw
        assert bag["bag_under_seed42_calibrator"]["ece_10bin"] > raw, (
            "this is the specific regression 8.7 fixes: the shipped 7.6 code "
            "applied the seed-42 map to the bag"
        )

    def test_bagging_beats_calibrating_a_single_seed(self, bag):
        assert bag["bag_raw"]["brier"] < bag["seed42_raw"]["brier"]
        assert bag["bag_raw"]["ece_10bin"] < 0.0803, (
            "0.0803 is the ECE that Platt achieved on seed 42 in section 7.5"
        )

    def test_the_members_actually_disagree(self, bag):
        assert bag["member_test_std_mean"] > 0.01, (
            "zero spread would mean the same weights were loaded three times, "
            "and then the bag could not calibrate anything"
        )

    def test_bagging_also_raises_auroc(self, bag):
        assert bag["bag_raw"]["auroc"] > bag["seed42_raw"]["auroc"]


class TestServingPath:
    def _predict(self, *smiles):
        from api.app import build_prediction

        result = build_prediction(*smiles)
        skip_unless_model_backend(result)
        return result

    def test_the_bag_path_is_served_uncalibrated(self):
        result = self._predict(TRAINED_PAIR[0], UNTRAINED_SMILES)
        assert result["stage1_backend"] == "gnn_fp32_cold_start_bag3"
        block = result["calibration"]
        assert block["method"] == "seed_bagging"
        assert block["calibrated_probability"] == pytest.approx(
            result["molecular_ddi_probability"], abs=1e-9), (
            "the bag's own mean IS the calibrated number"
        )

    def test_the_bag_block_cites_its_measurement(self):
        result = self._predict(TRAINED_PAIR[0], UNTRAINED_SMILES)
        note = result["calibration"]["note"]
        assert "0,0623" in note or "0.0623" in note
        assert "8.7" in note

    def test_the_single_seed_path_is_still_platt_calibrated(self):
        result = self._predict(*TRAINED_PAIR)
        assert result["stage1_backend"] == "gnn_fp32"
        block = result["calibration"]
        assert block["method"] == "platt"
        assert block["fitted_on"] == "random"

    def test_the_helper_refuses_to_calibrate_a_bagged_backend(self):
        from api.app import calibrate_probability

        assert calibrate_probability(0.5, "inductive",
                                     backend="gnn_fp32_cold_start_bag3") is None
        assert calibrate_probability(0.5, "inductive",
                                     backend="gnn_fp32") is not None
