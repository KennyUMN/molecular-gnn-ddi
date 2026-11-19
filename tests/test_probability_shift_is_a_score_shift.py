"""The entity-split probability gap is the model's bias, not the data's prior.

Audit 8.11 found the F1-optimal cut at 0.16 (cold-start) and 0.18 (scaffold).
A low cut has an innocent reading — if those test sets simply hold fewer
positives, a low cut just corrects an honest prior and nothing is wrong with
the model. Audit 8.12 measured which reading is true and it is the other one:
the model's scores collapse on structurally unfamiliar molecules far more than
the labels do.

These tests pin that separation, because it is what makes the 8.11 threshold
finding a defect rather than a distribution fact, and what explains audit 7.5's
result that no calibrator rescues the "Safe" band.
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SHIFT = ROOT / "runs_kaggle" / "probability_shift.json"
SCRIPT = ROOT / "data" / "probe_probability_shift.py"
ENTITY_SPLITS = ("cold_start", "scaffold")
# src/utils.py MODERATE_LIKELIHOOD_CUT: at or below this a pair is "Safe".
SAFE_BAND_CEILING = 0.4


@pytest.fixture(scope="module")
def shift():
    assert SHIFT.exists(), (
        f"{SHIFT.name} is missing; regenerate it with "
        "`.venv/bin/python data/probe_probability_shift.py`"
    )
    return json.loads(SHIFT.read_text(encoding="utf-8"))["splits"]


def test_the_probe_is_in_the_repository():
    assert SCRIPT.exists()
    body = SCRIPT.read_text(encoding="utf-8")
    assert "mean_probability_on_positives" in body, (
        "the probe must report the score on true positives; a mean over all "
        "pairs cannot tell a score shift from a label shift"
    )


def test_nothing_shifts_on_the_random_split(shift):
    """The control. Random keeps every drug in training, so scores hold."""
    entry = shift["random"]
    assert abs(entry["score_drift_train_to_test"]) < 0.02
    assert entry["verdict"] == "label shift explains it"


@pytest.mark.parametrize("split", ENTITY_SPLITS)
def test_scores_shift_further_than_labels(shift, split):
    """The finding: unfamiliar molecules are pushed toward the negative class."""
    entry = shift[split]
    assert entry["verdict"] == "score shift dominates", entry["verdict"]
    assert abs(entry["score_drift_train_to_test"]) > abs(
        entry["label_drift_train_to_test"]
    ), (
        f"{split}: scores no longer drift further than labels, so the low "
        "optimal cut of section 8.11 would now be an honest prior correction "
        "rather than a model bias; both sections need re-reading"
    )


@pytest.mark.parametrize("split", ENTITY_SPLITS)
def test_the_model_under_predicts_on_unseen_drugs(shift, split):
    """Signed on purpose: the direction is the whole point."""
    entry = shift[split]["test"]
    assert entry["mean_probability_minus_base_rate"] < 0, (
        f"{split}: the model now predicts MORE positives than exist on test; "
        "the 8.11 cut below 0.5 and this section's explanation both invert"
    )


def test_the_average_true_scaffold_interaction_lands_in_the_safe_band(shift):
    """The clinical reading of the score shift, and the sharpest form of it.

    On unseen scaffolds the mean probability assigned to pairs that really do
    interact is below the 0.4 cut, so the shipped band logic labels the average
    genuine interaction "Safe". Audit 7.5 showed no calibrator fixes this
    because it is separability, not calibration.
    """
    positives = shift["scaffold"]["test"]["mean_probability_on_positives"]
    assert positives < SAFE_BAND_CEILING, (
        f"scaffold true positives now average {positives:.4f}, at or above "
        "the Safe ceiling; if the model has improved this far, README "
        "limitation 3 and audit 8.12 overstate the risk and must be softened"
    )
    train_positives = shift["scaffold"]["train"]["mean_probability_on_positives"]
    assert train_positives > positives + 0.2, (
        "the gap between how confidently the model scores familiar and "
        "unfamiliar true interactions has closed; re-measure the section"
    )


@pytest.mark.parametrize("split", ENTITY_SPLITS)
def test_positives_still_outscore_negatives_on_unseen_drugs(shift, split):
    """The shift is a translation, not a loss of all ordering.

    It has to be, or the AUROC of 0.7590 and 0.6605 could not exist. Pinning
    it stops the section being read as "the model is random on unseen drugs".
    """
    entry = shift[split]["test"]
    assert (
        entry["mean_probability_on_positives"]
        > entry["mean_probability_on_negatives"]
    )
