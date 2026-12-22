"""The Holm-Bonferroni family must still match the runs it corrects.

`runs_kaggle/multiplicity_correction.json` carries the adjusted P values the
JMIR manuscript quotes for its 4 primary head-to-head comparisons. The raw
Welch tests already live in the per-seed artifacts, so the stored correction is
a derived copy and rots the same way every other copy does: retrain a seed and
the per-seed AUROCs move while the JSON keeps asserting the old adjusted P.

Two links are checked, for the same reason as
tests/test_scaffold_same_split_comparison_is_live.py:

  1. the artifact against a fresh recomputation from the live per-seed files,
     including the rule that the scaffold arm reads the same-split artifact
     rather than PharmaGNN's own Kaggle-cut fold, and
  2. every \\holm... macro in paper/jmir/numbers.tex against the artifact.

The arithmetic is taken from the tool rather than reimplemented here.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "multiplicity_correction.py"
ARTIFACT = ROOT / "runs_kaggle" / "multiplicity_correction.json"
NUMBERS = ROOT / "paper" / "jmir" / "numbers.tex"
SAME_SPLIT = ROOT / "runs_local" / "scaffold_same_split_comparison.json"

REGENERATE = ".venv/bin/python tools/multiplicity_correction.py"
MISSING = (f"{SAME_SPLIT.relative_to(ROOT)} absent (the local 5-seed scaffold "
           f"sweep is not in this clone); regenerate the correction with `{REGENERATE}`")

MACRO_BY_TEST = {
    "scaffold_pharmagnn_vs_ecfp4_xgb": "holmScafXgbP",
    "scaffold_pharmagnn_vs_gmpnn_cs": "holmScafGmpnnP",
    "cold_start_pharmagnn_vs_ecfp4_xgb": "holmColdXgbP",
    "scaffold_pharmagnn_vs_ssi_ddi": "holmScafSsiP",
}


def _load_tool():
    spec = importlib.util.spec_from_file_location("multiplicity_correction", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _macro(name: str) -> str:
    match = re.search(r"\\newcommand\{\\" + name + r"\}\{([^}]*)\}", NUMBERS.read_text(encoding="utf-8"))
    assert match, f"\\{name} is missing from {NUMBERS.relative_to(ROOT)}"
    return match.group(1)


def _as_macro_text(p_holm: float) -> str:
    return "<.001" if p_holm < 0.001 else "=" + f"{p_holm:.3f}"[1:]


correction = _load_tool()
requires_runs = pytest.mark.skipif(not SAME_SPLIT.is_file(), reason=MISSING)


@pytest.fixture(scope="module")
def stored():
    assert ARTIFACT.is_file(), f"{ARTIFACT.relative_to(ROOT)} absent; regenerate with `{REGENERATE}`"
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def recomputed():
    gnn_cold = correction._gnn_cold()
    gnn_scaf = correction._gnn_scaffold()
    tests = {
        "cold_start_pharmagnn_vs_ecfp4_xgb": correction.welch(gnn_cold, correction._xgb("cold_start")),
        "scaffold_pharmagnn_vs_ecfp4_xgb": correction.welch(gnn_scaf, correction._scaffold_baseline("ecfp4_xgb")),
        "scaffold_pharmagnn_vs_gmpnn_cs": correction.welch(gnn_scaf, correction._scaffold_baseline("gmpnn_cs")),
        "scaffold_pharmagnn_vs_ssi_ddi": correction.welch(gnn_scaf, correction._scaffold_baseline("ssi_ddi")),
    }
    return correction.holm(tests)


def test_stored_holm_values_match_an_independent_implementation(stored):
    """statsmodels, not the tool's own holm(), decides whether the family is right."""
    from statsmodels.stats.multitest import multipletests

    names = sorted(stored["tests"])
    raw = [float(stored["tests"][name]["p_raw"]) for name in names]
    _, adjusted, _, _ = multipletests(raw, alpha=0.05, method="holm")
    for name, expected in zip(names, adjusted):
        got = float(stored["tests"][name]["p_holm"])
        assert got == pytest.approx(expected, rel=1e-9, abs=1e-12), (
            f"{name}: stored Holm P {got} disagrees with statsmodels {expected}"
        )


@requires_runs
def test_the_scaffold_arm_reads_the_shared_fold(recomputed):
    """A scaffold arm scored on PharmaGNN's own fold would compare 2 test sets."""
    shared = json.loads(SAME_SPLIT.read_text(encoding="utf-8"))
    assert correction._gnn_scaffold() == [
        float(shared["pharmagnn"]["per_seed_auroc"][str(seed)]) for seed in correction.SEEDS
    ]


@requires_runs
def test_the_stored_correction_matches_a_fresh_recomputation(stored, recomputed):
    assert set(stored["tests"]) == set(recomputed)
    for name, fresh in recomputed.items():
        kept = stored["tests"][name]
        assert kept["t"] == pytest.approx(fresh["t"], abs=0.002), name
        assert kept["p_raw"] == pytest.approx(fresh["p_raw"], rel=1e-6), name
        assert kept["p_holm"] == pytest.approx(fresh["p_holm"], rel=1e-6), name


@requires_runs
def test_the_family_is_the_four_pre_specified_comparisons(stored):
    assert stored["n_tests"] == len(MACRO_BY_TEST) == len(stored["tests"])
    assert set(stored["tests"]) == set(MACRO_BY_TEST)


@requires_runs
def test_every_holm_macro_matches_the_artifact(stored):
    assert _macro("holmTests") == str(stored["n_tests"])
    for name, macro in MACRO_BY_TEST.items():
        assert _macro(macro) == _as_macro_text(stored["tests"][name]["p_holm"]), (
            f"\\{macro} disagrees with {name} in {ARTIFACT.relative_to(ROOT)}"
        )


@requires_runs
def test_the_manuscript_claim_of_surviving_correction_still_holds(stored):
    """The Results sentence says every primary comparison survives Holm."""
    assert stored["all_significant_after_holm"] is True
    assert all(t["p_holm"] < 0.05 for t in stored["tests"].values())


WELCH_PREFIX_BY_TEST = {
    "cold_start_pharmagnn_vs_ecfp4_xgb": "skWelchCold",
    "scaffold_pharmagnn_vs_ecfp4_xgb": "ssWelchXgb",
    "scaffold_pharmagnn_vs_gmpnn_cs": "ssWelchGmpnn",
    "scaffold_pharmagnn_vs_ssi_ddi": "ssWelchSsi",
}

AUPRC_MACRO_BY_CELL = {
    ("cold_start", "pharmagnn"): "skGnnColdAuprcMean",
    ("cold_start", "ecfp4_xgb"): "skXgbColdAuprcMean",
    ("cold_start", "ssi_ddi"): "skSsiColdAuprcMean",
    ("cold_start", "gmpnn_cs"): "skGmpnnColdAuprcMean",
    ("scaffold", "pharmagnn"): "ssGnnScafAuprcMean",
    ("scaffold", "ecfp4_xgb"): "skXgbScafAuprcMean",
    ("scaffold", "ssi_ddi"): "skSsiScafAuprcMean",
    ("scaffold", "gmpnn_cs"): "skGmpnnScafAuprcMean",
}


@requires_runs
def test_every_welch_macro_matches_the_artifact(stored):
    """Results prints t and the AUROC difference for the same 4 tests this JSON
    corrects; two copies of one number drift apart, so they are pinned."""
    for name, prefix in WELCH_PREFIX_BY_TEST.items():
        test = stored["tests"][name]
        assert float(_macro(f"{prefix}T")) == pytest.approx(test["t"], abs=0.0006), name
        assert float(_macro(f"{prefix}Diff")) == pytest.approx(test["diff"], abs=0.00006), name


@requires_runs
def test_secondary_cold_start_tests_match_a_fresh_recomputation(stored):
    """The cold-start GNN-versus-GNN tests are secondary and stay unadjusted."""
    gnn_cold = correction._gnn_cold()
    fresh = {
        "cold_start_pharmagnn_vs_ssi_ddi": correction.welch(
            gnn_cold, correction._head_to_head(correction.SSI_FILE, "cold_start", "ssi_ddi")
        ),
        "cold_start_pharmagnn_vs_gmpnn_cs": correction.welch(
            gnn_cold, correction._head_to_head(correction.GMPNN_FILE, "cold_start", "gmpnn_cs")
        ),
    }
    assert set(stored["secondary_tests"]) == set(fresh)
    for name, test in fresh.items():
        kept = stored["secondary_tests"][name]
        assert kept["t"] == pytest.approx(test["t"], abs=0.002), name
        assert kept["p_raw"] == pytest.approx(test["p_raw"], rel=1e-6), name
        assert "p_holm" not in kept, name
    assert not set(stored["secondary_tests"]) & set(stored["tests"])


@requires_runs
def test_auprc_spread_covers_every_structure_keyed_table_row(stored):
    """Table 4 prints each AUPRC mean from numbers.tex and its SD from here."""
    for (split, model), macro in AUPRC_MACRO_BY_CELL.items():
        block = stored["auprc"][split][model]
        assert float(_macro(macro)) == pytest.approx(block["mean"], abs=5e-4), macro
        assert block["sd"] > 0.0, macro
        assert block["n"] >= 3, macro
    for key in ("ecfp4_xgb_cold_start", "ecfp4_xgb_scaffold"):
        assert stored["auprc"]["twin_clean"][key]["sd"] > 0.0, key
