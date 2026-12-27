"""Table 6's bootstrap intervals must stay tied to the gate runs they describe.

runs_local/external_gate_cis.json is a derived copy of 4 validation runs: it
recomputes each gate's AUROC from the archived per-pair rows and adds a pair
bootstrap. Re-run a gate and the stored intervals describe the old rows while
the manuscript keeps printing them, so this test rechecks the links.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from _artifacts import checkout_write_skew, need_sources

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT = ROOT / "runs_local" / "external_gate_cis.json"
SOURCES = [
    ROOT / "tools" / "external_gate_cis.py",
    ROOT / "data" / "twosides_validation.json",
    ROOT / "data" / "twosides_validation_pairs.csv",
    ROOT / "data" / "faers_validation.json",
    ROOT / "data" / "faers_validation_pairs.csv",
    ROOT / "data" / "faers_ddi_reports_validation.json",
    ROOT / "data" / "mimic_inr_validation.json",
]
REGENERATE = ".venv/bin/python tools/external_gate_cis.py"

PUBLISHED_AUROC = {
    ("twosides", "all_pairs"): ("data/twosides_validation.json", "yardstick_all_pairs"),
    ("twosides", "unseen_drug"): ("data/twosides_validation.json", "primary_unseen_drug"),
    ("faers_fatal_interaction_or", "all_pairs"): ("data/faers_validation.json", "yardstick_all_pairs"),
    ("faers_fatal_interaction_or", "unseen_drug"): ("data/faers_validation.json", "primary_unseen_drug"),
}


@pytest.fixture(scope="module")
def gates():
    assert ARTIFACT.is_file(), f"{ARTIFACT.relative_to(ROOT)} absent; regenerate with `{REGENERATE}`"
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))["gates"]


def test_the_artifact_is_newer_than_every_gate_run():
    # The present subset, so one absent gitignored input does not stop the
    # remaining tracked gate files being compared.
    sources = need_sources(*SOURCES)
    stamp = ARTIFACT.stat().st_mtime + checkout_write_skew(ARTIFACT, *sources)
    for source in sources:
        assert stamp >= source.stat().st_mtime, (
            f"{source.relative_to(ROOT)} changed after {ARTIFACT.relative_to(ROOT)}; "
            f"regenerate with `{REGENERATE}`"
        )


@pytest.mark.parametrize("cell", sorted(PUBLISHED_AUROC))
def test_every_point_estimate_matches_the_published_gate(gates, cell):
    gate, slice_name = cell
    path, key = PUBLISHED_AUROC[cell]
    published = json.loads((ROOT / path).read_text(encoding="utf-8"))[key]
    block = gates[gate][slice_name]
    assert block["n_pairs"] == published["n_pairs"]
    assert block["n_signal"] == published["n_signal"]
    assert block["model"]["auroc"] == pytest.approx(published["auroc_model"], abs=5e-4)
    assert block["drugbank_known"]["auroc"] == pytest.approx(published["auroc_drugbank_known"], abs=5e-4)


@pytest.mark.parametrize("cell", sorted(PUBLISHED_AUROC))
def test_every_interval_brackets_its_own_point_estimate(gates, cell):
    gate, slice_name = cell
    for arm in ("model", "drugbank_known"):
        block = gates[gate][slice_name][arm]
        lo, hi = block["ci95"]
        assert lo <= block["auroc"] <= hi, (cell, arm)
        assert block["resamples_used"] >= 1900, (cell, arm)


def test_the_mimic_yardstick_is_reported_with_its_partner_bootstrap(gates):
    published = json.loads((ROOT / "data" / "mimic_inr_validation.json").read_text(encoding="utf-8"))
    partners = gates["mimic_inr"]["partners"]
    assert partners["n_partners"] == published["n_partners"]
    assert partners["n_known"] == published["yardstick"]["n_known"]
    assert partners["n_unknown"] == published["yardstick"]["n_unknown"]
    block = partners["drugbank_known_vs_excess"]
    assert block["auroc"] == pytest.approx(published["yardstick"]["auroc_known_vs_excess"], abs=5e-4)
    assert block["ci95"][0] <= block["auroc"] <= block["ci95"][1]


def test_the_report_gate_is_bootstrapped_from_its_archived_rows(gates):
    """Table 7 prints intervals for this gate, so the per-pair rows must be in use."""
    reports = gates["faers_interaction_reports"]
    assert reports["per_pair_scores_archived"] is True
    for slice_name in ("all_pairs", "unseen_drug"):
        for arm in ("model", "drugbank_known"):
            block = reports[slice_name][arm]
            lo, hi = block["ci95"]
            assert lo <= block["auroc"] <= hi
            assert block["resamples_used"] >= 1900
    published = json.loads((ROOT / "data" / "faers_ddi_reports_validation.json").read_text(encoding="utf-8"))
    for slice_name in ("all_pairs", "unseen_drug"):
        assert reports[slice_name]["n_pairs"] == published[slice_name]["n_pairs"]
        assert reports[slice_name]["n_signal"] == published[slice_name]["n_signal"]


def test_the_drug_bootstrap_is_the_conservative_arm(gates):
    """Hub drugs recur in hundreds of pairs, so resampling drugs must not come
    out narrower than resampling pairs; a narrower interval means the dyadic
    weights were lost."""
    checked = 0
    for gate_name, gate in gates.items():
        for slice_name, block in gate.items():
            if not isinstance(block, dict):
                continue
            for arm in ("model", "drugbank_known"):
                drug_arm = f"{arm}_drug_bootstrap"
                if arm not in block or drug_arm not in block:
                    continue
                pair_ci = block[arm]["ci95"]
                drug_ci = block[drug_arm]["ci95"]
                assert block[drug_arm]["auroc"] == pytest.approx(block[arm]["auroc"], abs=1e-9), (
                    f"{gate_name}/{slice_name}/{arm}: the 2 units disagree on the point estimate"
                )
                assert drug_ci[0] <= block[drug_arm]["auroc"] <= drug_ci[1]
                assert (drug_ci[1] - drug_ci[0]) >= (pair_ci[1] - pair_ci[0]), (
                    f"{gate_name}/{slice_name}/{arm}: drug-level CI {drug_ci} is narrower than "
                    f"the pair CI {pair_ci}, so clustering was not applied"
                )
                assert block[drug_arm]["n_drugs"] > 1
                assert block[drug_arm]["largest_drug_pair_count"] >= 1
                checked += 1
    assert checked >= 12, f"only {checked} slices carry a drug-level interval"
