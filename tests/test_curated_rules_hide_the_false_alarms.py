"""What the 16 curated rules do for the demo, measured rather than assumed.

Audit 7.7. `api/app.py:187 find_clinical_rule` is consulted before the model,
so for 14 of the demo's 190 pairs the number on screen was typed by a human.
The table is honest about provenance — `CURATED_SOURCE` says "not a model
output" and travels in the response — but the measurement found something the
provenance label does not convey.

The model agrees with the curated table on the dangerous pairs (gaps of 0.03 to
0.10 on the Major and Contraindicated entries). Every disagreement is on a pair
the author annotated as SAFE, and in every case the model scores it High. So
the curated table is not only a citation layer; on the demo's own drugs it
functions as a false-alarm suppressor for precisely the pairs the model gets
wrong, and removing it would turn routine combinations such as
paracetamol+ibuprofen into High-likelihood alerts.

These tests pin that asymmetry, because it is the demo-visible face of the
degree shortcut measured in audit section 1: the curated-safe pairs are pairs
of high-degree hub drugs, and uniform negative sampling taught the model that
hub drugs interact with everything.
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
COVERAGE = ROOT / "runs_kaggle" / "curated_rule_coverage.json"
SCRIPT = ROOT / "data" / "probe_curated_rule_coverage.py"
# src/utils.py MODERATE_LIKELIHOOD_CUT: at or below this a pair reads "Safe".
SAFE_BAND_CEILING = 0.4


@pytest.fixture(scope="module")
def coverage():
    assert COVERAGE.exists(), (
        f"{COVERAGE.name} is missing; regenerate it with "
        "`.venv/bin/python data/probe_curated_rule_coverage.py`"
    )
    return json.loads(COVERAGE.read_text(encoding="utf-8"))


def test_the_probe_is_in_the_repository():
    assert SCRIPT.exists()


def test_the_model_answers_most_of_the_demo(coverage):
    """Guards against the opposite misreading: the demo is not a lookup table."""
    assert coverage["demo_pairs"] == 190
    assert coverage["share_answered_by_the_model"] > 0.9, (
        "curated rules now cover more than a tenth of the demo's pairs; the "
        "claim that the demo is model-driven needs re-checking"
    )


def test_the_probe_never_compares_a_rule_with_itself(coverage):
    """stage1_predict falls back to the curated rule when the model fails.

    If that fallback were counted as a model answer the gap would be zero by
    construction and the section's finding would be an artefact.
    """
    for row in coverage["rows"]:
        if "model_prob" in row:
            assert row["backend"].startswith("gnn"), row


def test_the_model_agrees_on_the_dangerous_pairs(coverage):
    """The reassuring half, and the reason the disagreement is interpretable."""
    severe = [
        row for row in coverage["rows"]
        if "model_prob" in row
        and row["curated_prob"] >= 0.8
    ]
    assert len(severe) >= 7
    for row in severe:
        assert row["same_band"], row
        assert abs(row["gap_model_minus_curated"]) < 0.3, row


def test_every_disagreement_is_a_false_alarm_on_a_curated_safe_pair(coverage):
    """The finding. Direction matters more than count.

    A disagreement where the model were LOWER than a curated dangerous pair
    would be a missed interaction, a different and worse defect. The measured
    disagreements all run the other way.
    """
    disagreements = [
        row for row in coverage["rows"]
        if "model_prob" in row
        and not row["same_band"]
    ]
    assert disagreements, (
        "the model now agrees with every curated band; audit 7.7 and its "
        "claim that the rules suppress false alarms must be re-measured"
    )
    for row in disagreements:
        assert row["curated_prob"] < SAFE_BAND_CEILING + 0.2, row
        assert row["gap_model_minus_curated"] > 0, (
            f"{row['pair']}: a disagreement now runs downward, meaning the "
            "model UNDER-scores a curated interaction. That is a missed "
            "interaction rather than a false alarm and needs its own section."
        )


def test_the_routine_analgesic_combinations_are_the_worst_cases(coverage):
    """Named deliberately: these are the pairs a reviewer is most likely to try."""
    by_pair = {
        tuple(sorted(row["pair"])): row
        for row in coverage["rows"] if "model_prob" in row
    }
    for pair in (("Aspirin", "Paracetamol"), ("Ibuprofen", "Paracetamol")):
        row = by_pair[pair]
        assert row["curated_prob"] < SAFE_BAND_CEILING
        assert row["model_prob"] > 0.7, (
            f"{pair}: the model no longer raises a High alert on a routine "
            "combination; the degree-shortcut symptom of audit 7.7 has moved"
        )


def test_two_curated_rules_are_unreachable_from_the_demo_drug_list(coverage):
    """Atorvastatin, Amoxicillin and Clavulanate are absent from drugs_database.json.

    Not dead code — a client that posts the name with its own structure still
    hits the rule — but unreachable from the dropdown the demo ships.
    """
    assert coverage["rules_in_table"] - coverage["pairs_answered_by_a_rule"] == 2
