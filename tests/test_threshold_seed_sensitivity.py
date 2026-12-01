"""The manuscript's risk-band seed-sensitivity numbers must come from the artifact.

The served MIMIC-IV risk bands (`Medium`, `High`) are the validation p50 and p90
of one selected seed, so the manuscript states how far those cut-offs move
across seeds. Every number in that sentence is recomputed here from
`data/mimic_multimodal_results.json`, which is the only place the per-seed
quantiles exist. A hand-transcribed value that drifts from the artifact -- or a
re-run that changes the spread -- fails here instead of shipping to a reviewer.
"""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "data" / "mimic_multimodal_results.json"
NUMBERS = ROOT / "paper" / "scientific_reports" / "numbers.tex"

# The arm whose head is actually served by api/app.py.
SERVED_ARM = "hybrid_gated"
# Quantile keys and the band each one defines, as train_multimodal.py assigns them.
BANDS = {"medium": "p50", "high": "p90"}


def _macro(name):
    pattern = re.compile(r"\\newcommand\{\\" + name + r"\}\{([^}]*)\}")
    match = pattern.search(NUMBERS.read_text(encoding="utf-8"))
    assert match, f"{NUMBERS.name} no longer defines \\{name}"
    return match.group(1)


@pytest.fixture(scope="module")
def per_seed_quantiles():
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    runs = payload["per_seed_runs"][SERVED_ARM]
    assert len(runs) >= 2, "seed spread needs at least two seeds"
    return {
        quantile: [run["val_prob_quantiles"][quantile] for run in runs]
        for quantile in BANDS.values()
    }


def test_the_manuscript_states_the_number_of_seeds_the_artifact_holds(per_seed_quantiles):
    claimed = int(_macro("mimicBandSeeds"))
    assert claimed == len(per_seed_quantiles["p50"])


@pytest.mark.parametrize("band,quantile", sorted(BANDS.items()))
def test_band_spread_macros_match_the_per_seed_artifact(band, quantile, per_seed_quantiles):
    values = per_seed_quantiles[quantile]
    suffix = band.capitalize()
    expected = {
        "Mean": statistics.mean(values),
        "Sd": statistics.stdev(values),
        "Range": max(values) - min(values),
    }
    for key, value in expected.items():
        claimed = float(_macro(f"mimicBand{suffix}{key}"))
        assert claimed == pytest.approx(value, abs=5e-5), (
            f"\\mimicBand{suffix}{key} claims {claimed} but the artifact gives "
            f"{value:.4f} for {quantile} across seeds {values}"
        )


@pytest.mark.parametrize("band,quantile", sorted(BANDS.items()))
def test_the_served_threshold_is_the_selected_seed_and_the_paper_says_which_end(
    band, quantile, per_seed_quantiles
):
    """The paper claims the shipped bands are the least alarming of the seeds."""
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    served = payload["selected_best_hybrid"]["risk_thresholds"][band]
    values = per_seed_quantiles[quantile]

    claimed = float(_macro(f"mimicBand{band.capitalize()}Served"))
    assert claimed == pytest.approx(served, abs=5e-5)
    assert served == pytest.approx(max(values), abs=5e-5), (
        "the manuscript states the deployed seed sits at the upper end of the "
        f"range; {band} is served at {served} but the seeds span {values}"
    )


def test_the_api_serves_the_thresholds_the_paper_quotes():
    """A checkpoint retrained without updating the paper must fail here."""
    torch = pytest.importorskip("torch")
    checkpoint = ROOT / "runs_multimodal" / "best_hybrid_model.pt"
    if not checkpoint.exists():
        pytest.skip("hybrid checkpoint is gitignored and absent in this tree")

    thresholds = torch.load(checkpoint, map_location="cpu",
                            weights_only=False).get("risk_thresholds") or {}
    for band in BANDS:
        claimed = float(_macro(f"mimicBand{band.capitalize()}Served"))
        assert claimed == pytest.approx(float(thresholds[band]), abs=5e-5), (
            f"the checkpoint serves {band} at {thresholds[band]} but the "
            f"manuscript quotes {claimed}"
        )
