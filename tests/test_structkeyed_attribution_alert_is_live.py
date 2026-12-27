"""The structure-keyed attribution audit must still describe the checkpoint it scored.

`runs_local/attribution_alert_structkeyed_scaffold.json` backs the sentence in
Explainability Evaluation that answers whether the attribution-versus-CYP450
dissociation is a property of the superseded twin-clean build. The manuscript
prints its hit rate, chance rate, and lift, so a stale artifact publishes a
conclusion about a checkpoint that no longer exists in that form.

Checked here: the artifact is younger than the data and the checkpoint behind
it, it was produced on the structure-keyed table with the local scaffold seed-42
checkpoint, its molecule counts add up, and its reported lift is exactly the
difference between the hit rate and the chance rate it also reports.

The attribution sweep itself costs minutes of RDKit and gradient work and is not
repeated here; regenerate the artifact with the command in REGENERATE.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from _artifacts import checkout_write_skew

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT = ROOT / "runs_local" / "attribution_alert_structkeyed_scaffold.json"
DATA = ROOT / "data" / "tdc_drugbank_ddi_structkeyed.csv"
CHECKPOINT = ROOT / "runs_local" / "seeds_structkeyed" / "scaffold_s42" / "best_model.pt"

REGENERATE = (".venv/bin/python data/attribution_alert_hit_rate.py "
              "--data data/tdc_drugbank_ddi_structkeyed.csv --split scaffold "
              "--checkpoint runs_local/seeds_structkeyed/scaffold_s42/best_model.pt "
              "--limit 400 --positives_only "
              "--out runs_local/attribution_alert_structkeyed_scaffold.json")
MISSING = (f"{ARTIFACT.relative_to(ROOT)} absent (the local scaffold sweep is not in "
           f"this clone); regenerate it with `{REGENERATE}`")


@pytest.fixture(scope="module")
def alerts():
    if not ARTIFACT.is_file():
        pytest.skip(MISSING)
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))["scaffold"]


def test_artifact_is_newer_than_its_sources(alerts):
    stamp = ARTIFACT.stat().st_mtime + checkout_write_skew(ARTIFACT, DATA, CHECKPOINT)
    stale = [str(p.relative_to(ROOT)) for p in (DATA, CHECKPOINT)
             if p.is_file() and p.stat().st_mtime > stamp]
    assert not stale, (f"{ARTIFACT.relative_to(ROOT)} is older than {stale}; "
                       f"regenerate it with `{REGENERATE}`")


def test_it_scored_the_structure_keyed_scaffold_checkpoint(alerts):
    assert alerts["split"] == "scaffold"
    assert alerts["positives_only"] is True
    assert alerts["top_k"] == 5
    assert alerts["checkpoint"].endswith("runs_local/seeds_structkeyed/scaffold_s42/best_model.pt")


def test_molecule_counts_add_up(alerts):
    assert alerts["molecules_scored"] > 0
    assert (alerts["molecules_above_chance"]
            + alerts["molecules_below_chance"]
            + alerts["molecules_at_chance"]) == alerts["molecules_scored"]


def test_lift_is_the_difference_it_reports(alerts):
    assert alerts["mean_lift_over_chance"] == pytest.approx(
        alerts["mean_alert_hit_rate"] - alerts["mean_chance_hit_rate"], abs=5e-4)


def test_attribution_does_not_beat_chance_on_the_rebuilt_fold(alerts):
    """The manuscript's dissociation claim: if this ever turns positive, the paper is wrong."""
    assert alerts["mean_lift_over_chance"] < 0
    assert alerts["molecules_below_chance"] > alerts["molecules_above_chance"]
