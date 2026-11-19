"""`reporting_metrics` must hand generators a spread, not a lone seed.

Priority item 8 forbids publishing an entity-split number from one run. Every
PDF and deck generator in this repository reads its numbers through
`reporting_metrics`, so that module is where the rule can be enforced once
instead of in each generator. These tests pin the contract the generators rely
on: the sweep loads, it carries a seed count, the formatter marks a lone run as
such, and the loader fails loudly rather than falling back to a single-seed
artifact.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

import sys  # noqa: E402

sys.path.insert(0, str(ROOT))

import reporting_metrics as rm  # noqa: E402

SPLITS = ("random", "cold_start", "scaffold")


@pytest.mark.skipif(not Path(rm.SEED_VARIANCE_PATH).exists(),
                    reason="runs_kaggle/seed_variance.json not generated yet; "
                           "run tools/aggregate_seed_runs.py")
def test_the_sweep_carries_a_spread_and_a_seed_count_for_every_split():
    variance = rm.load_seed_variance()
    for split in SPLITS:
        auroc = variance[split]["auroc"]
        assert {"mean", "sd", "n"} <= set(auroc), f"{split} lacks mean/sd/n"
        assert auroc["n"] >= 3, f"{split} has only {auroc['n']} seeds"
    for split in ("cold_start", "scaffold"):
        assert variance[split]["auroc"]["n"] >= 5, (
            f"{split} must carry at least five seeds (priority item 8), has "
            f"{variance[split]['auroc']['n']}")


@pytest.mark.skipif(not Path(rm.STRUCTURE_KEYED_VARIANCE_PATH).exists(),
                    reason="the structure-keyed sweep is not in this tree")
def test_the_structure_keyed_sweep_is_opt_in_and_distinct():
    default = rm.load_seed_variance()
    rebuilt = rm.load_seed_variance(structure_keyed=True)
    assert default["cold_start"]["auroc"]["mean"] != rebuilt["cold_start"]["auroc"]["mean"], (
        "the two tables must not resolve to the same file; the rebuilt table is "
        "a different task and is not the project's headline")
    assert rebuilt["cold_start"]["test_rows"] == [3469]
    assert default["cold_start"]["test_rows"] == [3333]


def test_format_mean_sd_marks_a_single_run():
    assert rm.format_mean_sd({"mean": 0.9493, "sd": 0.0, "n": 1}) == (
        "0.9493 +- 0.0000 (1 seed)")
    assert rm.format_mean_sd({"mean": 0.7340, "sd": 0.0187, "n": 5}) == (
        "0.7340 +- 0.0187")
    assert rm.format_mean_sd({"mean": 0.6670, "sd": 0.018, "n": 5},
                             percent=True) == "66.70% +- 1.80"


def test_the_loader_raises_instead_of_falling_back(tmp_path, monkeypatch):
    """A generator must not silently print single-seed numbers."""
    monkeypatch.setattr(rm, "SEED_VARIANCE_PATH", str(tmp_path / "absent.json"))
    with pytest.raises(OSError):
        rm.load_seed_variance()


@pytest.mark.skipif(not Path(rm.SEED_VARIANCE_PATH).exists(),
                    reason="runs_kaggle/seed_variance.json not generated yet")
def test_split_metrics_stays_single_seed_on_purpose():
    """The two loaders answer different questions and must not be merged.

    `load_split_metrics` feeds artifact-level figures (ONNX size, latency,
    calibration fitted against the served checkpoint) that belong to one
    checkpoint; a mean over seeds would be wrong for them.
    """
    single = rm.load_split_metrics()
    swept = rm.load_seed_variance()
    for split in SPLITS:
        assert isinstance(single[split]["auroc"], float)
        assert isinstance(swept[split]["auroc"], dict)
    docstring = rm.load_split_metrics.__doc__ or ""
    assert "AUROC" in docstring


def test_the_module_docstring_points_architecture_claims_at_the_sweep():
    doc = rm.__doc__ or ""
    assert "load_seed_variance" in doc, (
        "a generator author reading this module must be told where "
        "architecture-level numbers come from")
    assert "0.7408" not in doc, (
        "the three-seed cold-start mean was superseded by the five-seed sweep; "
        "leaving it in the guidance invites a generator to quote it")
