"""FAERS validation math, on synthetic counts (no network)."""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from validate_faers import interaction, is_signal, lookup, strata  # noqa: E402


def test_strata_partitions_reports():
    cells = strata(n_ab=100, d_ab=20, n_a=1000, d_a=100, n_b=500, d_b=50, n_all=100000, d_all=5000)
    assert cells == [20, 80, 80, 820, 30, 370, 4870, 93730]
    assert sum(cells) == 100000


def test_interaction_is_zero_without_synergy():
    # each drug doubles the odds, both together = product: no interaction
    cells = [400, 1000, 200, 1000, 200, 1000, 100, 1000]
    assert interaction(cells)["est"] == 0.0 or abs(interaction(cells)["est"]) < 1e-12


def test_interaction_detects_synergy_and_ignores_high_death_drug():
    synergy = interaction([800, 1000, 200, 1000, 200, 1000, 100, 1000])
    assert synergy["est"] == math.log(2) or abs(synergy["est"] - math.log(2)) < 1e-12
    assert synergy["lo"] > 0 and is_signal(synergy, d_ab=800)
    # A is deadly on its own; both = A's risk: no interaction signal
    deadly_a = interaction([500, 1000, 500, 1000, 100, 1000, 100, 1000])
    assert abs(deadly_a["est"]) < 1e-12 and not is_signal(deadly_a, d_ab=500)


def test_signal_needs_min_deaths_and_cells():
    est = {"est": 1.0, "lo": 0.5, "hi": 1.5}
    assert not is_signal(est, d_ab=2)
    assert not is_signal(None, d_ab=50)
    assert interaction([0, 10, 5, 5, 5, 5, 5, 5]) is None


def test_lookup_treats_absent_partner_in_full_list_as_censored():
    assert lookup({"ASPIRIN": 7}, full=True, term="ASPIRIN") == 7
    assert lookup({"ASPIRIN": 7}, full=True, term="WARFARIN") is None
    assert lookup({"ASPIRIN": 7}, full=False, term="WARFARIN") == 0
