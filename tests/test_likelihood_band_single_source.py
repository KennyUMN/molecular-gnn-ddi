"""One probability must map to one band name, everywhere in the codebase.

`api/app.py` and `src/explain.py` each carried their own copy of the 0.7/0.4
threshold logic, and they disagreed: the API called the lowest band "Safe" while
the explainer called it "Low". Two names for the same number is how a client ends
up with a band it cannot render, and two copies of a threshold is how one gets
recalibrated without the other. `src/utils.py` now owns the mapping and both
callers import it.
"""
import ast
import re
from pathlib import Path

import pytest

from src.utils import (HIGH_LIKELIHOOD_CUT, MODERATE_LIKELIHOOD_CUT,
                       likelihood_band)

ROOT = Path(__file__).resolve().parent.parent
BANDS = ("Safe", "Medium", "High")


@pytest.mark.parametrize("prob,expected", [
    (0.0, "Safe"),
    (0.3999, "Safe"),
    (MODERATE_LIKELIHOOD_CUT, "Safe"),      # boundary is exclusive
    (0.4001, "Medium"),
    (0.55, "Medium"),
    (HIGH_LIKELIHOOD_CUT, "Medium"),        # boundary is exclusive
    (0.7001, "High"),
    (1.0, "High"),
])
def test_band_name_for_probability(prob, expected):
    assert likelihood_band(prob)[0] == expected


def test_band_returns_level_severity_and_word():
    level, severity, word = likelihood_band(0.9)
    assert level == "High"
    assert "likelihood" in severity.lower()
    assert word == "high"


def test_band_is_monotonic_over_the_unit_interval():
    rank = {name: index for index, name in enumerate(BANDS)}
    previous = -1
    for step in range(201):
        current = rank[likelihood_band(step / 200.0)[0]]
        assert current >= previous, f"band fell back at p={step / 200.0}"
        previous = current


def test_api_and_explain_import_the_shared_band_instead_of_redefining_it():
    for relative in ("api/app.py", "src/explain.py"):
        source = (ROOT / relative).read_text(encoding="utf-8")
        tree = ast.parse(source)
        defined = [node.name for node in ast.walk(tree)
                   if isinstance(node, ast.FunctionDef)]
        assert "likelihood_band" not in defined, (
            f"{relative} defines its own likelihood_band; import it from "
            "src.utils so the thresholds cannot drift apart"
        )
        assert re.search(r"likelihood_band", source), (
            f"{relative} no longer references likelihood_band at all"
        )


def test_no_module_hardcodes_the_band_thresholds_inline():
    """A bare `> 0.7 ... else "Low"` ladder is the pattern that drifted."""
    offenders = []
    for path in list((ROOT / "src").glob("*.py")) + [ROOT / "api" / "app.py"]:
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r'>\s*0\.7[^\n]*"(?:Medium|Low|Safe)"', text):
            line = text[: match.start()].count("\n") + 1
            offenders.append(f"{path.relative_to(ROOT)}:{line}")
    assert not offenders, (
        "inline band ladder found at " + ", ".join(offenders)
        + "; call src.utils.likelihood_band instead"
    )
