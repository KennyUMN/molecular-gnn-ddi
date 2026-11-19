"""The fixed 0.5 cut must stay measured, not assumed.

`src/utils.py:59` defaults to `threshold=0.5` and every production call site
takes the default. These tests pin what audit 8.11 measured about that choice
so it cannot quietly become a claim again: 0.5 is nearly optimal on the random
split and costs up to 0.094 F1 on the entity splits, where audit 7.5 already
showed probabilities are miscalibrated.

The tests deliberately do NOT demand that the code switch to a tuned cut. A
tuned cut buys F1 and spends accuracy, and which of those a clinical screening
tool should favour is a product decision the audit does not get to make. What
they demand is that the trade is on the record with numbers.
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCORES = ROOT / "runs_kaggle" / "decision_threshold.json"
SCRIPT = ROOT / "data" / "fit_decision_threshold.py"
ENTITY_SPLITS = ("cold_start", "scaffold")


@pytest.fixture(scope="module")
def report():
    assert SCORES.exists(), (
        f"{SCORES.name} is missing; regenerate it with "
        "`.venv/bin/python data/fit_decision_threshold.py`"
    )
    return json.loads(SCORES.read_text(encoding="utf-8"))


def test_the_measurement_script_is_in_the_repository():
    assert SCRIPT.exists()
    body = SCRIPT.read_text(encoding="utf-8")
    assert "_, val, test = split_dataset" in body, (
        "the cut has to be fitted on validation and applied to test; fitting "
        "it on test would report an oracle and call it a result"
    )


def test_every_split_was_measured(report):
    for split in ("random", "cold_start", "scaffold"):
        entry = report["splits"][split]
        assert "error" not in entry, entry
        assert entry["n_val"] > 0 and entry["n_test"] > 0


def test_the_fixed_cut_is_still_the_one_the_code_uses(report):
    """A tuned cut would make these numbers describe nothing shipped."""
    from src.utils import calculate_metrics
    import inspect

    default = inspect.signature(calculate_metrics).parameters["threshold"].default
    assert default == report["fixed_threshold"] == 0.5, (
        "src/utils.py changed its default threshold; re-run "
        "data/fit_decision_threshold.py so the report describes the code"
    )


def test_half_is_the_right_cut_on_the_calibrated_split(report):
    """Random is calibrated (ECE 0.0316), so 0.5 should cost nearly nothing."""
    gain = report["splits"]["random"]["f1_gain_from_tuning"]
    assert gain < 0.01, (
        f"tuning now buys {gain:.4f} F1 on the random split; if 0.5 has "
        "stopped being near-optimal there, the calibration finding of "
        "section 7.5 needs re-measuring too"
    )


@pytest.mark.parametrize("split", ENTITY_SPLITS)
def test_half_is_the_wrong_cut_on_the_entity_splits(report, split):
    """The finding itself: published F1 understates the entity-split model."""
    entry = report["splits"][split]
    assert entry["f1_gain_from_tuning"] > 0.04, (
        f"{split}: tuning the cut on validation buys only "
        f"{entry['f1_gain_from_tuning']:.4f} F1 now; the section 8.11 finding "
        "no longer holds and the report must be corrected"
    )
    assert entry["validation_tuned"]["threshold"] < 0.3, (
        "the useful cut was well below 0.5 because the model under-predicts "
        "probability on unseen drugs; a cut near 0.5 would mean that stopped"
    )


@pytest.mark.parametrize("split", ENTITY_SPLITS)
def test_the_f1_gain_is_paid_for_in_accuracy(report, split):
    """Neither half of the trade may be reported without the other."""
    entry = report["splits"][split]
    assert entry["accuracy_gain_from_tuning"] < 0, (
        "tuning for F1 moved accuracy up as well; that would be a free win "
        "and the report's trade-off framing would be wrong"
    )


@pytest.mark.parametrize("split", ENTITY_SPLITS)
def test_the_validation_cut_nearly_matches_the_oracle(report, split):
    """Fitted on validation, it transfers — which is what makes it usable."""
    left = report["splits"][split]["f1_left_on_the_table_by_the_oracle"]
    assert 0 <= left < 0.05, (
        f"{split}: the validation-fitted cut now gives away {left:.4f} F1 "
        "against the test oracle, so it no longer transfers and recommending "
        "it would be unsupported"
    )


@pytest.mark.parametrize("split", ENTITY_SPLITS)
def test_validation_and_test_base_rates_differ_on_entity_splits(report, split):
    """The structural reason a val-fitted cut is not guaranteed to transfer.

    Entity splits partition drugs, not pairs, so the two sets carry different
    positive rates. Early stopping and threshold choice both read validation,
    so the size of this gap is worth keeping visible.
    """
    entry = report["splits"][split]
    gap = abs(entry["positive_rate_val"] - entry["positive_rate_test"])
    assert gap > 0.1, (
        f"{split}: the val/test base-rate gap is now {gap:.4f}; if the splits "
        "have become comparable, the caveat in section 8.11 can be softened"
    )
