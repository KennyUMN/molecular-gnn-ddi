"""Guards for the CYP450 SMARTS panel printed in the manuscript (Table 6).

The panel table is parsed out of src/explain.py at build time so the printed
patterns cannot drift from the ones the served explainer matches, and the
mechanism stratification of the enrichment must stay derived from the live
DrugBank interaction templates.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILDER = REPO_ROOT / "paper" / "jmir" / "build_jmir_docx.py"
ALERT_SCRIPT = REPO_ROOT / "data" / "attribution_alert_hit_rate.py"
ALERT_STATS = REPO_ROOT / "data" / "attribution_alert_stats.json"
TYPE_DESCRIPTIONS = REPO_ROOT / "data" / "tdc_ddi_type_descriptions.json"
SPLITS = ("random", "cold_start", "scaffold")


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def builder():
    return _load(BUILDER)


@pytest.fixture(scope="module")
def served_panel():
    source = (REPO_ROOT / "src" / "explain.py").read_text(encoding="utf-8")
    body = source.split("CYP450_SMARTS = {", 1)[1].split("\n}", 1)[0]
    return dict(re.findall(r'"([^"]+)"\s*:\s*"(.+?)",', body))


@pytest.fixture(scope="module")
def stats():
    return json.loads(ALERT_STATS.read_text(encoding="utf-8"))


def test_panel_table_reproduces_every_served_pattern(builder, served_panel):
    rows = builder.cyp_panel(REPO_ROOT)
    assert len(rows) == 10
    rebuilt = {f"{enzyme}_{motif.replace(' ', '_')}": smarts for enzyme, motif, smarts in rows}
    assert rebuilt == served_panel


def test_panel_isoforms_are_named_cytochromes(builder):
    assert {enzyme for enzyme, _, _ in builder.cyp_panel(REPO_ROOT)} == {
        "CYP3A4",
        "CYP2C9",
        "CYP1A2",
        "CYP2D6",
    }


def test_escaped_markers_survive_the_docx_formatter(builder):
    """SMARTS wildcards must not be eaten by the italic marker syntax."""
    from docx import Document

    doc = Document()
    paragraph = doc.add_paragraph()
    pattern = "[NX3;H0;!$(N=*);!$(N#*)]([#6])[#6]"
    builder._append_rich_runs(paragraph, pattern.replace("*", r"\*"))
    assert paragraph.text == pattern


def test_pharmacokinetic_stratum_is_derived_from_the_live_templates(stats):
    templates = json.loads(TYPE_DESCRIPTIONS.read_text(encoding="utf-8"))
    expected = sorted(
        (str(k) for k, text in templates.items()
         if any(word in str(text).lower() for word in ("metabolism", "serum concentration"))),
        key=int,
    )
    assert expected == ["4", "11", "18", "47", "67", "73", "75", "77"]
    for split in SPLITS:
        assert stats[split]["by_mechanism"]["pharmacokinetic_type_ids"] == expected


def test_every_scored_molecule_lands_in_exactly_one_stratum(stats):
    for split in SPLITS:
        mech = stats[split]["by_mechanism"]
        assert mech["pairs_without_type_id"] == 0
        total = mech["pharmacokinetic"]["molecules"] + mech["other"]["molecules"]
        assert total == stats[split]["molecules_scored"]


def test_stratified_lifts_match_the_reported_difference(stats):
    for split in SPLITS:
        mech = stats[split]["by_mechanism"]
        diff = mech["pharmacokinetic"]["mean_lift_over_chance"] - mech["other"]["mean_lift_over_chance"]
        assert abs(diff - mech["difference_in_lift"]) < 1e-3
        assert 0.0 <= mech["mannwhitney_p_two_sided"] <= 1.0


def test_alert_stats_are_newer_than_the_scoring_script():
    assert ALERT_STATS.stat().st_mtime >= ALERT_SCRIPT.stat().st_mtime - 1
