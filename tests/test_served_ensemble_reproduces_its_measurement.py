"""The ensemble the API serves must score what the audit measured.

Audit 8.7 recorded the failure this file guards against: section 7.6 shipped
with every test green and was still wrong, because its tests proved a
calibrator was applied *correctly* rather than that the *correct* calibrator
was applied. tests/test_api_routes_unseen_drugs_to_ensemble.py has the same
shape of exposure — it pins the three checkpoint paths, that they are distinct,
that they exist, and that a call returns a mean plus its members, and never
scores any of it. A bag loaded from the right files still serves a degraded
probability if the request path featurises a pair differently from training,
and no structural assertion would notice.

data/score_served_ensemble_path.py closes that by calling the serving function
itself on all 3,333 cold-start test pairs, one call per pair as a request
would. These tests pin its verdict.
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCORES = ROOT / "runs_kaggle" / "served_ensemble_path_scores.json"
SCRIPT = ROOT / "data" / "score_served_ensemble_path.py"

# Audit 8.7's batched figure for this bag on this test set.
PUBLISHED_BAG_AUROC = 0.7722
# Same weights, same pairs, same featuriser: only float noise is allowed.
SERVING_TOLERANCE = 0.002
EXPECTED_TEST_PAIRS = 3333


@pytest.fixture(scope="module")
def scores():
    assert SCORES.exists(), (
        f"{SCORES.name} is missing; regenerate it with "
        "`.venv/bin/python data/score_served_ensemble_path.py`"
    )
    return json.loads(SCORES.read_text(encoding="utf-8"))


def test_the_measurement_script_is_in_the_repository():
    """The measurement has to be re-runnable, not a one-off in a scratchpad."""
    assert SCRIPT.exists()
    body = SCRIPT.read_text(encoding="utf-8")
    assert "cold_start_ensemble_probability" in body, (
        "the script must score the API's own serving function; scoring a "
        "locally rebuilt bag would prove nothing about what is served"
    )


def test_every_test_pair_was_scored_through_the_serving_function(scores):
    assert scores["n_requested"] == EXPECTED_TEST_PAIRS
    assert scores["n_scored"] == EXPECTED_TEST_PAIRS, (
        "the serving function silently returns (None, []) on failure, so a "
        "short count means requests were falling back without saying so"
    )
    assert scores["serving_failures"] == 0


def test_the_served_bag_reproduces_the_published_auroc(scores):
    gap = abs(scores["bag_auroc"] - PUBLISHED_BAG_AUROC)
    assert gap <= SERVING_TOLERANCE, (
        f"the served bag scores {scores['bag_auroc']:.4f} but audit 8.7 "
        f"measured {PUBLISHED_BAG_AUROC}; a gap this size means the request "
        "path is not the path that was measured"
    )


def test_bagging_still_beats_every_member_on_the_served_path(scores):
    """The reason the bag is served at all has to hold where it is served."""
    assert scores["bag_beats_every_member"] is True
    assert scores["bag_auroc"] > max(scores["member_aurocs"])
    assert len(scores["member_aurocs"]) == 3


def test_members_still_disagree_enough_to_be_worth_averaging(scores):
    """Audit 8.7: the 0.1076 member spread IS the calibration the bag buys.

    Collapse it and the bag degenerates into one model with extra latency, and
    the decision in section 8.7 not to stack a calibrator on top stops being
    justified.
    """
    assert scores["mean_member_std"] > 0.05, (
        "members have converged; re-measure whether bagging still earns its "
        "place before continuing to serve it uncalibrated"
    )


def test_the_subsample_trap_is_recorded(scores):
    """A sampled comparison of this path is not evidence, and must say so."""
    warning = scores.get("subsample_warning", "")
    assert "0.7278" in warning and "sample" in warning, (
        "the artifact must keep the record that a 600-pair sample of this "
        "test set scored 0.7278 both through the API and batched, so a future "
        "reader does not read a sampled gap as a serving defect"
    )
