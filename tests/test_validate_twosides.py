"""TWOSIDES reduction logic on synthetic rows (no network)."""
import math
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from validate_twosides import reduce_chunk, strong  # noqa: E402


def test_prr_error_is_se_of_log_prr():
    a, b, c, d = 7, 149, 24, 1536  # first TWOSIDES row
    se = math.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d))
    assert abs(se - 0.421275) < 1e-5


def test_strong_signal_rule():
    f = pd.DataFrame({"A": [20, 3, 20, 20], "PRR": [5.0, 5.0, 1.5, 2.5], "PRR_error": [0.2, 0.2, 0.1, 0.4]})
    assert strong(f).tolist() == [True, False, False, False]


def test_reduce_chunk_orders_pairs_and_counts_signals():
    chunk = pd.DataFrame({
        "drug_1_concept_name": ["Warfarin", "aspirin", "Warfarin", "Unknown"],
        "drug_2_concept_name": ["Aspirin", "WARFARIN", "Warfarin", "aspirin"],
        "A": [20, 2, 9, 9], "B": [180, 198, 1, 1], "PRR": [5.0, 0.5, 9.0, 9.0], "PRR_error": [0.2, 0.9, 0.1, 0.1],
    })
    out = reduce_chunk(chunk, {"warfarin": "DB00682", "aspirin": "DB00945"})
    assert list(out.index) == [("aspirin", "warfarin")]
    row = out.loc[("aspirin", "warfarin")]
    assert row["n_events"] == 2 and row["n_strong"] == 1 and row["reports"] == 200


def test_reduce_chunk_skips_malformed_numbers():
    chunk = pd.DataFrame({
        "drug_1_concept_name": ["Warfarin", "Warfarin"], "drug_2_concept_name": ["Aspirin", "Aspirin"],
        "A": ["20", "x"], "B": ["180", "1"], "PRR": ["5.0", "9"], "PRR_error": ["0.2", "0.1"],
    })
    before = reduce_chunk.malformed
    out = reduce_chunk(chunk, {"warfarin": "DB00682", "aspirin": "DB00945"})
    assert reduce_chunk.malformed == before + 1
    assert out.loc[("aspirin", "warfarin")]["n_events"] == 1
