"""Whether to calibrate a seed bag is a measured question, not a rule.

Section 8.7 measured that on the cold-start split the 3-seed bag is better
calibrated raw than under any calibrator, and concluded that the shrinkage
between disagreeing seeds *is* the calibration. Running the same script on the
scaffold split reverses that conclusion:

                             cold_start test (n=3,333)   scaffold test (n=10,979)
    seed 42 raw ECE                  0.1408                      0.1537
    3-seed bag raw ECE               0.0623                      0.1142
    bag + its own Platt ECE          0.0715  (worse)              0.0244  (better)

On both splits bagging raises AUROC (0.7590 -> 0.7722, 0.6605 -> 0.6983). But
only on cold-start does it also finish the calibration job. On scaffold the bag
keeps a systematic bias that Platt removes, cutting ECE 4.7x.

So the API's per-regime choice must be justified per split, and the general
claim "never calibrate an ensemble" is wrong. These tests pin both halves so
that neither measurement can quietly be generalised into the other.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

COLD_PATH = ROOT / "runs_kaggle" / "calibration_bag3.json"
SCAFFOLD_PATH = ROOT / "runs_kaggle" / "calibration_bag3_scaffold.json"


@pytest.fixture(scope="module")
def cold():
    return json.loads(COLD_PATH.read_text())


@pytest.fixture(scope="module")
def scaffold():
    return json.loads(SCAFFOLD_PATH.read_text())


class TestWhatHoldsOnBothSplits:
    @pytest.mark.parametrize("fixture_name", ["cold", "scaffold"])
    def test_bagging_raises_auroc(self, fixture_name, request):
        report = request.getfixturevalue(fixture_name)
        assert report["bag_raw"]["auroc"] > report["seed42_raw"]["auroc"]

    @pytest.mark.parametrize("fixture_name", ["cold", "scaffold"])
    def test_bagging_improves_raw_calibration(self, fixture_name, request):
        report = request.getfixturevalue(fixture_name)
        assert report["bag_raw"]["ece_10bin"] < report["seed42_raw"]["ece_10bin"]
        assert report["bag_raw"]["brier"] < report["seed42_raw"]["brier"]

    @pytest.mark.parametrize("fixture_name", ["cold", "scaffold"])
    def test_platt_on_the_bag_preserves_ranking(self, fixture_name, request):
        report = request.getfixturevalue(fixture_name)
        assert report["bag_platt_fitted_on_val"]["auroc"] == pytest.approx(
            report["bag_raw"]["auroc"], abs=1e-12), (
            "Platt is monotone, so it must not move AUROC at all"
        )

    @pytest.mark.parametrize("fixture_name", ["cold", "scaffold"])
    def test_the_members_disagree(self, fixture_name, request):
        report = request.getfixturevalue(fixture_name)
        assert report["member_test_std_mean"] > 0.01


class TestWhereTheSplitsDisagree:
    def test_cold_start_bag_needs_no_calibrator(self, cold):
        assert cold["bag_platt_fitted_on_val"]["ece_10bin"] > \
            cold["bag_raw"]["ece_10bin"]

    def test_scaffold_bag_does_need_one(self, scaffold):
        assert scaffold["bag_platt_fitted_on_val"]["ece_10bin"] < \
            scaffold["bag_raw"]["ece_10bin"]
        assert scaffold["bag_platt_fitted_on_val"]["ece_10bin"] < \
            scaffold["bag_raw"]["ece_10bin"] / 3.0, (
            "the gain is large, not marginal: 0.1142 -> 0.0244"
        )

    def test_the_two_splits_really_do_point_opposite_ways(self, cold,
                                                          scaffold):
        cold_delta = (cold["bag_platt_fitted_on_val"]["ece_10bin"]
                      - cold["bag_raw"]["ece_10bin"])
        scaffold_delta = (scaffold["bag_platt_fitted_on_val"]["ece_10bin"]
                          - scaffold["bag_raw"]["ece_10bin"])
        assert cold_delta > 0 > scaffold_delta, (
            "this sign disagreement is the whole finding of section 8.8; if it "
            "ever vanishes, the per-split justification in api/app.py and the "
            "narrowed claim in section 8.7 both need re-reading"
        )


class TestTheReportDoesNotOvergeneralise:
    def test_section_8_7_is_narrowed_to_cold_start(self):
        report = (ROOT / "AUDIT_REPORT.md").read_text()
        assert "### 8.8" in report, (
            "section 8.8 is the correction that keeps 8.7 from reading as a "
            "general rule about ensembles"
        )
        start = report.index("### 8.8")
        section = report[start:start + 6000]
        assert "scaffold" in section
        assert "0,0244" in section or "0.0244" in section

    def test_the_served_choice_names_the_split_it_was_measured_on(self):
        source = (ROOT / "api" / "app.py").read_text()
        assert "BAGGED_BACKENDS" in source
        index = source.index("BAGGED_BACKENDS")
        preamble = source[max(0, index - 1200):index]
        assert "cold-start" in preamble or "cold_start" in preamble, (
            "the comment must say which split the decision was measured on, "
            "because section 8.8 shows the opposite holds on scaffold"
        )
