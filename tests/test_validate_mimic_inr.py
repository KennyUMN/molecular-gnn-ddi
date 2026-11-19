"""Warfarin-INR check helpers on synthetic data (no MIMIC rows)."""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
import validate_mimic_inr as v  # noqa: E402


def test_name_matcher_whole_words_and_combos():
    m = v.name_matcher({"trimethoprim", "warfarin", "aspirin", "valproic acid"})
    got = v.map_drug_strings(["Sulfameth/Trimethoprim DS", "Warfarin", "Aspirin EC", "Valproic Acid", "Aspirinx"], m)
    assert got["Sulfameth/Trimethoprim DS"] == {"trimethoprim"}
    assert got["Warfarin"] == {"warfarin"} and got["Aspirin EC"] == {"aspirin"}
    assert got["Valproic Acid"] == {"valproic acid"} and got["Aspirinx"] == set()


def test_find_events_requires_run_in_and_active_warfarin():
    t = pd.Timestamp("2150-01-01")
    h = pd.Timedelta(hours=1)
    rx = pd.DataFrame([
        (1, "warfarin", t, t + 200 * h),
        (1, "fluconazole", t + 100 * h, t + 120 * h),   # ok: 100h run-in, warfarin active
        (1, "aspirin", t + 10 * h, t + 20 * h),          # too early
        (2, "warfarin", t, t + 80 * h),
        (2, "fluconazole", t + 90 * h, t + 95 * h),      # warfarin already stopped
    ], columns=["hadm_id", "name", "start", "stop"])
    ev = v.find_events(rx)
    assert ev[["hadm_id", "name"]].values.tolist() == [[1, "fluconazole"]]


def test_outcome_uses_last_pre_and_max_post():
    t0 = np.datetime64("2150-01-05T00:00")
    times = np.array(["2150-01-03T00:00", "2150-01-04T12:00", "2150-01-06T00:00", "2150-01-08T00:00",
                      "2150-01-20T00:00"], dtype="datetime64[m]")
    values = np.array([1.0, 2.0, 3.0, 4.0, 9.0])
    assert math.isclose(v.outcome(times, values, t0), math.log(4.0 / 2.0))
    assert v.outcome(times[2:], values[2:], t0) is None


def test_partner_effects_min_events_and_sign():
    ev = pd.DataFrame({"name": ["a"] * 40 + ["b"] * 40 + ["c"] * 5,
                       "y": [0.5] * 20 + [0.7] * 20 + [0.0] * 20 + [0.1] * 20 + [0.0] * 5})
    eff = v.partner_effects(ev)
    assert set(eff) == {"a", "b"}
    assert eff["a"]["lo"] > 0 and eff["b"]["hi"] < 0


def test_yardstick_gate():
    assert v.yardstick([1, 1, 1, 0, 0, 0], [0.5, 0.4, 0.3, 0.0, -0.1, 0.1])["passed"] is False  # n too small for p
    big = v.yardstick([1] * 20 + [0] * 20, list(np.linspace(0.3, 0.6, 20)) + list(np.linspace(-0.2, 0.1, 20)))
    assert big["passed"] and big["auroc_known_vs_excess"] == 1.0
    assert v.yardstick([0] * 5, [0.1] * 5)["passed"] is False
