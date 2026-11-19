"""Audit 8.9 follow-up: the INT8 artifact we ship must stay faithful.

Before the 8.9 re-export the INT8 file would not even load, so nothing had ever
measured what quantisation costs on real molecules. Parity on a single
`torch.randn` dummy pair does not answer that: INT8 error depends on the actual
activation distribution, so the budget has to be pinned against real pairs.

Scope warning, repeated here because the numbers look better than the project's
headline figures: these are the SERVED random checkpoint scored on samples of
all three test sets, and audit 8.4 measured that 89.8% of entity-split test
pairs sit in that model's own train/val. This file pins QUANTISATION FIDELITY,
never generalisation. The honest unseen-drug figures remain 0.7590 (cold_start)
and 0.6605 (scaffold).
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "runs_kaggle/shipped_onnx_real_scores.json"

# FP32 ONNX must differ from PyTorch only by float32 rounding. Measured
# 1.73e-06 to 2.32e-06; a graph exported from another checkpoint would land
# orders of magnitude above this.
FP32_PARITY_TOLERANCE = 1e-05

# INT8 budgets, set just above the measured worst case (max |delta| 0.0418 on
# cold_start, mean 0.0046) so a real quantisation regression fails while
# re-running the same export does not.
INT8_MAX_DELTA_BUDGET = 0.06
INT8_MEAN_DELTA_BUDGET = 0.01

# Worst measured flip rate is 0.0075 (3 of 400 pairs) at threshold 0.5.
INT8_FLIP_RATE_BUDGET = 0.02

SPLITS = ("random", "cold_start", "scaffold")


@pytest.fixture(scope="module")
def scores():
    if not SCORES.exists():
        pytest.skip(f"{SCORES.name} absent; run the scoring script first")
    return json.loads(SCORES.read_text())


class TestTheMeasurementIsRealEnoughToTrust:
    def test_it_names_the_checkpoint_it_came_from(self, scores):
        assert scores["source_checkpoint"] == "runs_kaggle/random/best_model.pt"

    def test_it_scored_enough_pairs_to_mean_something(self, scores):
        assert scores["n_pairs_per_split"] >= 200
        for split in SPLITS:
            assert scores["splits"][split]["n"] >= 200

    def test_it_covers_every_split(self, scores):
        assert set(scores["splits"]) == set(SPLITS)


class TestTheFp32GraphIsTheServedModel:
    @pytest.mark.parametrize("split", SPLITS)
    def test_parity_is_float32_rounding_not_a_different_model(self, scores, split):
        delta = scores["splits"][split]["max_abs_delta_fp32_vs_pytorch"]
        assert delta < FP32_PARITY_TOLERANCE, (
            f"{split}: FP32 ONNX differs from PyTorch by {delta}, far above "
            "float32 rounding — the graph was exported from other weights"
        )

    @pytest.mark.parametrize("split", SPLITS)
    def test_fp32_auroc_equals_pytorch_auroc(self, scores, split):
        entry = scores["splits"][split]
        assert entry["fp32"]["auroc"] == pytest.approx(
            entry["pytorch"]["auroc"], abs=1e-04)


class TestQuantisationStaysWithinBudget:
    @pytest.mark.parametrize("split", SPLITS)
    def test_max_delta(self, scores, split):
        delta = scores["splits"][split]["max_abs_delta_int8_vs_fp32"]
        assert delta < INT8_MAX_DELTA_BUDGET, f"{split}: INT8 max drift {delta}"

    @pytest.mark.parametrize("split", SPLITS)
    def test_mean_delta(self, scores, split):
        delta = scores["splits"][split]["mean_abs_delta_int8_vs_fp32"]
        assert delta < INT8_MEAN_DELTA_BUDGET, f"{split}: INT8 mean drift {delta}"

    @pytest.mark.parametrize("split", SPLITS)
    def test_label_flips_are_rare_at_every_published_threshold(self, scores, split):
        flips = scores["splits"][split]["int8_flip_rate"]
        assert set(flips) == {"0.4", "0.5", "0.7"}, (
            "the three thresholds the product publishes as band edges must all "
            "be measured, not just 0.5")
        for threshold, rate in flips.items():
            assert rate < INT8_FLIP_RATE_BUDGET, (
                f"{split} @ {threshold}: {rate} of pairs change label under INT8")

    @pytest.mark.parametrize("split", SPLITS)
    def test_int8_auroc_tracks_fp32(self, scores, split):
        entry = scores["splits"][split]
        assert entry["int8"]["auroc"] == pytest.approx(
            entry["fp32"]["auroc"], abs=0.01)


class TestTheScopeCaveatSurvivesInTheArtifact:
    """A fidelity number this high invites being quoted as generalisation.

    The artifact itself has to carry the warning, because the JSON outlives any
    paragraph of the report and will be read on its own.
    """

    def test_the_artifact_explains_what_it_is_not(self, scores):
        why = scores["why"].lower()
        assert "quantis" in why or "fidelity" in why or "kuantisasi" in why

    def test_the_report_marks_the_table_as_fidelity_not_generalisation(self):
        report = (ROOT / "AUDIT_REPORT.md").read_text()
        assert "kesetiaan\n**kuantisasi**" in report or "kesetiaan**" in report \
            or "kesetiaan" in report, "8.9 must say the table measures fidelity"
        assert "0,7590" in report and "0,6605" in report
