"""The sign-hold guard in Stage 2 is load-bearing, but only near the rails.

src/personalization.py applies the patient deltas in logit space:

    logit = math.log(max(s_mol, self.EPS) / max(1.0 - s_mol, self.EPS))

and then holds the sign of the adjustment:

    if total_delta > 0.0:  risk = max(risk, s_mol)
    elif total_delta < 0.0: risk = min(risk, s_mol)

The comment justifies that hold by saying the EPS clamp is not a true inverse
near p=0 and p=1, so without it a raising delta could lower the score. A sweep
of 244,560 reachable (s_mol, delta) pairs (probabilities on a 0.001 grid plus
1e-1..1e-12 from both rails, deltas from -1.20 to +1.20) measured exactly when
that happens:

  * 840 pairs flip direction for raising deltas and 840 for protective ones,
    so the guard is NOT dead code;
  * every s_mol that triggers it lies within EPS = 1e-6 of a rail (0.0, 1e-12
    .. 1e-07, and the mirror values near 1.0);
  * the largest violation it absorbs is 9.9004885e-07, i.e. bounded by EPS.

That is the useful shape of the finding: the guard is real but its reach is an
EPS-wide neighbourhood of the rails, so it can never mask a meaningful
mis-adjustment in the middle of the range. These tests pin both halves, so the
guard cannot be deleted as dead code and cannot be presented as a broad
correctness mechanism either.
"""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.personalization import PatientRiskAdjustment  # noqa: E402

# A raising delta can only lose ground at the UPPER rail, where the clamped
# logit is capped below the true one; a protective delta can only gain ground at
# the lower rail. The probe measured both, and getting them the wrong way round
# was the first draft's mistake.
UPPER_RAIL_TRIGGERS = [1.0, 1 - 1e-12, 1 - 1e-09, 1 - 1e-07]
LOWER_RAIL_TRIGGERS = [0.0, 1e-12, 1e-09, 1e-07]
MIDDLE_PROBABILITIES = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]


def _raw_logit_roundtrip(s_mol, total_delta, eps):
    """The adjustment as it would be without the sign hold."""
    logit = math.log(max(s_mol, eps) / max(1.0 - s_mol, eps))
    return 1.0 / (1.0 + math.exp(-(logit + total_delta)))


@pytest.fixture(scope="module")
def engine():
    return PatientRiskAdjustment()


class TestTheGuardIsReachable:
    @pytest.mark.parametrize("s_mol", UPPER_RAIL_TRIGGERS)
    def test_a_raising_delta_can_lower_the_score_without_the_hold(
            self, s_mol, engine):
        raw = _raw_logit_roundtrip(s_mol, 0.01, engine.EPS)
        assert raw < s_mol, (
            "near the upper rail the clamped logit does not round-trip, which "
            "is exactly what the sign hold exists to absorb"
        )

    @pytest.mark.parametrize("s_mol", LOWER_RAIL_TRIGGERS)
    def test_a_protective_delta_can_raise_the_score_without_the_hold(
            self, s_mol, engine):
        raw = _raw_logit_roundtrip(s_mol, -0.01, engine.EPS)
        assert raw > s_mol

    def test_the_guard_is_not_dead_code(self, engine):
        flips = 0
        for s_mol in UPPER_RAIL_TRIGGERS:
            for delta in (0.01, 0.2, 1.0):
                if _raw_logit_roundtrip(s_mol, delta, engine.EPS) < s_mol:
                    flips += 1
        assert flips > 0, (
            "if this ever reaches zero the guard has become unreachable and "
            "should be deleted rather than left as decoration"
        )


class TestTheGuardsReachIsBoundedByEps:
    def test_only_rail_neighbourhoods_trigger_it(self, engine):
        eps = engine.EPS
        triggered = []
        probabilities = ([index / 1000.0 for index in range(0, 1001)]
                         + [10.0 ** -k for k in range(1, 13)]
                         + [1.0 - 10.0 ** -k for k in range(1, 13)])
        for s_mol in sorted(set(probabilities)):
            for delta in (-1.0, -0.2, -0.01, 0.01, 0.2, 1.0):
                raw = _raw_logit_roundtrip(s_mol, delta, eps)
                if (delta > 0 and raw < s_mol) or (delta < 0 and raw > s_mol):
                    triggered.append(s_mol)
                    break
        assert triggered, "the sweep must find the guard reachable"
        assert all(value <= eps or value >= 1.0 - eps for value in triggered), (
            f"the guard must only reach an EPS-wide rail neighbourhood; "
            f"found {sorted(set(triggered))[:5]} outside it"
        )

    def test_the_violation_it_absorbs_is_at_most_eps(self, engine):
        eps = engine.EPS
        worst = 0.0
        for s_mol in UPPER_RAIL_TRIGGERS:
            for delta in (0.01, 0.2, 1.0):
                raw = _raw_logit_roundtrip(s_mol, delta, eps)
                worst = max(worst, s_mol - raw)
        assert 0.0 < worst <= eps, (
            f"worst absorbed violation {worst} must stay bounded by EPS={eps}; "
            "a larger one would mean the hold is masking a real error"
        )

    @pytest.mark.parametrize("s_mol", MIDDLE_PROBABILITIES)
    @pytest.mark.parametrize("delta", [-1.0, -0.2, -0.01, 0.01, 0.2, 1.0])
    def test_the_middle_of_the_range_never_needs_the_hold(
            self, s_mol, delta, engine):
        raw = _raw_logit_roundtrip(s_mol, delta, engine.EPS)
        if delta > 0:
            assert raw > s_mol
        else:
            assert raw < s_mol


class TestTheServedEngineHonoursTheSign:
    @pytest.mark.parametrize("s_mol", LOWER_RAIL_TRIGGERS
                             + MIDDLE_PROBABILITIES)
    def test_a_raising_profile_never_lowers_the_score(self, s_mol, engine):
        result = engine.adjust(s_mol, {"age": 82, "egfr": 25.0})
        assert result["risk_score"] >= s_mol

    @pytest.mark.parametrize("s_mol", MIDDLE_PROBABILITIES)
    def test_an_empty_profile_leaves_the_score_alone(self, s_mol, engine):
        result = engine.adjust(s_mol, {})
        assert result["risk_score"] == pytest.approx(s_mol, abs=1e-9)
