"""Guard the FAERS drug-level bootstrap claim against its artifact.

Review found the manuscript asserting that both FAERS intervals "stayed below"
the AUROC yardstick under drug-level resampling, while the PharmaGNN
'Drug interaction' interval in runs_local/external_gate_cis.json reaches above
it. This pins the stated count to the artifact so the claim cannot drift again.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE_CIS = ROOT / "runs_local" / "external_gate_cis.json"
NUMBERS = ROOT / "paper" / "jmir" / "numbers.tex"
BUILDER = ROOT / "paper" / "jmir" / "build_jmir_docx.py"

FAERS_ARMS = [
    ("faers_fatal_interaction_or", "model_drug_bootstrap"),
    ("faers_fatal_interaction_or", "drugbank_known_drug_bootstrap"),
    ("faers_interaction_reports", "model_drug_bootstrap"),
    ("faers_interaction_reports", "drugbank_known_drug_bootstrap"),
]


def _yardstick() -> float:
    match = re.search(r"\\newcommand\{\\gateYardstickMin\}\{([0-9.]+)\}", NUMBERS.read_text(encoding="utf-8"))
    assert match, "gateYardstickMin macro not found in numbers.tex"
    return float(match.group(1))


@pytest.fixture(scope="module")
def gates() -> dict:
    if not GATE_CIS.exists():
        pytest.skip("external_gate_cis.json not built")
    return json.loads(GATE_CIS.read_text(encoding="utf-8"))["gates"]


def test_faers_drug_bootstrap_count_in_prose_matches_the_artifact(gates: dict) -> None:
    yardstick = _yardstick()
    below = sum(
        1
        for gate, arm in FAERS_ARMS
        if gates[gate]["unseen_drug"][arm]["ci95"][1] < yardstick
    )
    source = BUILDER.read_text(encoding="utf-8")
    claim = f"{below} of those {len(FAERS_ARMS)} intervals stayed below it when whole drugs"
    assert claim in source, (
        f"{below} of {len(FAERS_ARMS)} FAERS drug-level intervals sit below AUROC "
        f"{yardstick}, but the manuscript does not say so"
    )


def test_the_exceeding_faers_arm_is_named_as_the_exception(gates: dict) -> None:
    yardstick = _yardstick()
    exceeding = [
        (gate, arm)
        for gate, arm in FAERS_ARMS
        if gates[gate]["unseen_drug"][arm]["ci95"][1] >= yardstick
    ]
    source = BUILDER.read_text(encoding="utf-8")
    if not exceeding:
        pytest.skip("no FAERS drug-level interval reaches the yardstick")
    assert exceeding == [("faers_interaction_reports", "model_drug_bootstrap")], exceeding
    assert "crosses the yardstick at its upper bound" in source
    # The macro name also appears in the macro *definition*, so pin it to the
    # sentence that names the exception rather than to the file as a whole.
    exception = source[source.index("the 1 exception is") : source.index("crosses the yardstick")]
    assert "faersIntUnseenModelDrugCi" in exception, (
        "the exception sentence no longer prints the exceeding arm's own interval"
    )


def test_table_seven_footnote_does_not_contradict_the_text(gates: dict) -> None:
    """The footnote used to say drug-level resampling leaves every verdict
    unchanged, which stopped being true once one arm reached the yardstick."""
    source = BUILDER.read_text(encoding="utf-8")
    yardstick = _yardstick()
    reaching = [
        (gate, arm)
        for gate, arm in FAERS_ARMS
        if gates[gate]["unseen_drug"][arm]["ci95"][1] >= yardstick
    ]
    if not reaching:
        pytest.skip("no FAERS drug-level interval reaches the yardstick")
    assert "are roughly twice as wide and leave every verdict unchanged." not in source, (
        "Table 7's footnote claims drug-level resampling changes nothing, but "
        f"{reaching} reaches the yardstick"
    )
    assert "reaches the yardstick at its upper bound" in source
