"""The same-split scaffold comparison must still match the runs it summarises.

`runs_local/scaffold_same_split_comparison.json` is the artifact behind every
scaffold claim the manuscripts make: PharmaGNN 0.6359 +/- 0.0084 against
ECFP4+XGBoost, GMPNN-CS and SSI-DDI, all scored on the same 8,873-pair test
set. It exists because the published +0.0255 and +0.0207 margins compared a
Kaggle-cut 8,871-row test set against a locally cut 8,873-row one, so they
measured the split as much as the model.

That artifact is a copy, and copies rot the same way the prose did. Retrain a
seed, add a sixth, or point the tool at a different run directory and the
per-seed summaries move while the JSON keeps asserting the old mean -- and the
four manuscripts keep quoting it. So this module checks two links:

  1. the artifact against a fresh recomputation from the live per-seed
     `summary.json` files and the baselines' own seed reports, and
  2. every `\\ss...` macro in the manuscripts against the artifact.

Both are needed. Without (1) a stale artifact passes; without (2) a correct
artifact can still sit beside manuscripts nobody rebuilt.

The arithmetic comes from the tool itself rather than being reimplemented here:
the question is whether the stored numbers are current, not whether Welch's
formula is right -- tests/test_aggregate_seed_runs.py covers that.
"""
from __future__ import annotations

import importlib.util
import json
import math
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "compare_scaffold_same_split.py"
ARTIFACT = ROOT / "runs_local" / "scaffold_same_split_comparison.json"
NUMBERS = (ROOT / "paper" / "jmir" / "numbers.tex",)

REGENERATE = ".venv/bin/python tools/compare_scaffold_same_split.py"
MISSING = (f"{ARTIFACT.relative_to(ROOT)} absent (the local 5-seed scaffold "
           f"sweep is not in this clone); regenerate it with `{REGENERATE}`")


def _load_tool():
    spec = importlib.util.spec_from_file_location("compare_scaffold_same_split", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = _load_tool()
requires_artifact = pytest.mark.skipif(not ARTIFACT.is_file(), reason=MISSING)


@pytest.fixture(scope="module")
def stored():
    if not ARTIFACT.is_file():
        pytest.skip(MISSING)
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def _macros(path):
    """macro name -> literal body, with LaTeX's {,} thousand separator removed."""
    pattern = re.compile(r"\\newcommand\{\\(ss[A-Za-z]+)\}\{((?:[^{}]|\{,\})*)\}")
    return {m[1]: m[2].replace("{,}", "") for m in pattern.finditer(
        path.read_text(encoding="utf-8"))}


# macro -> (path into the artifact, formatter)
def _f4(v):
    return f"{v:.4f}"


def _signed4(v):
    return f"{v:+.4f}"


MACRO_SOURCES = {
    "ssScafTestRows": (("split_rows", "test"), str),
    "ssScafSeeds": (("pharmagnn", "auroc", "n"), str),
    "ssGnnScafMean": (("pharmagnn", "auroc", "mean"), _f4),
    "ssGnnScafSd": (("pharmagnn", "auroc", "sd"), _f4),
    "ssGnnScafAuprcMean": (("pharmagnn", "auprc", "mean"), _f4),
    "ssWelchXgbDiff": (("baselines", "ecfp4_xgb", "pharmagnn_minus_baseline",
                        "difference"), _signed4),
    "ssWelchXgbT": (("baselines", "ecfp4_xgb", "pharmagnn_minus_baseline", "t"),
                    lambda v: f"{v:.3f}"),
    "ssWelchXgbP": (("baselines", "ecfp4_xgb", "pharmagnn_minus_baseline",
                     "p_two_sided"), _f4),
    "ssWelchGmpnnDiff": (("baselines", "gmpnn_cs", "pharmagnn_minus_baseline",
                          "difference"), _signed4),
    "ssWelchGmpnnT": (("baselines", "gmpnn_cs", "pharmagnn_minus_baseline", "t"),
                      lambda v: f"{v:.3f}"),
    "ssWelchGmpnnP": (("baselines", "gmpnn_cs", "pharmagnn_minus_baseline",
                       "p_two_sided"), _f4),
    "ssWelchSsiDiff": (("baselines", "ssi_ddi", "pharmagnn_minus_baseline",
                        "difference"), _signed4),
    "ssWelchSsiT": (("baselines", "ssi_ddi", "pharmagnn_minus_baseline", "t"),
                    lambda v: f"{v:.3f}"),
    "ssWelchSsiP": (("baselines", "ssi_ddi", "pharmagnn_minus_baseline",
                     "p_two_sided"), _f4),
}

# dof = n - 1, two-sided 0.05; the same table tools/aggregate_seed_runs.py uses.
T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
          7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def _dig(blob, path):
    for key in path:
        blob = blob[key]
    return blob


@requires_artifact
def test_the_pharmagnn_block_matches_the_live_per_seed_summaries(stored):
    """Retraining a seed without regenerating the artifact fails here."""
    source = stored["pharmagnn"]["source"]
    if not (ROOT / source).is_dir():
        pytest.skip(f"{source} absent; regenerate with `{REGENERATE}`")
    live, live_auprc, sizes, _ = tool.pharmagnn_seed_aurocs(source)
    assert {str(s): round(v, 4) for s, v in sorted(live.items())} == \
        stored["pharmagnn"]["per_seed_auroc"], (
        f"{source} no longer holds the per-seed AUROCs the artifact reports; "
        f"rerun `{REGENERATE}` and rebuild every document that quotes it")
    assert tool.summarize([live[s] for s in sorted(live)]) == \
        stored["pharmagnn"]["auroc"]
    assert tool.summarize([live_auprc[s] for s in sorted(live_auprc)]) == \
        stored["pharmagnn"]["auprc"]
    assert sizes == {tuple(stored["split_rows"][k] for k in ("train", "val", "test"))}


@requires_artifact
@pytest.mark.parametrize("name", sorted(tool.BASELINES))
def test_each_welch_result_matches_a_fresh_recomputation(stored, name):
    """Rescoring a baseline seed without regenerating the artifact fails here."""
    report = tool.BASELINES[name][0]
    if not (ROOT / report).is_file():
        pytest.skip(f"{report} absent")
    source = stored["pharmagnn"]["source"]
    if not (ROOT / source).is_dir():
        pytest.skip(f"{source} absent; regenerate with `{REGENERATE}`")
    per_seed = tool.baseline_seed_aurocs(name, report)
    entry = stored["baselines"][name]
    assert {str(s): v for s, v in sorted(per_seed.items())} == entry["per_seed_auroc"]
    # Full precision from the summaries, not the artifact's 4-dp per-seed copy:
    # rounding first moves t by 0.003, which would make this guard argue with
    # itself on every run instead of only on a stale artifact.
    gnn, _, _, _ = tool.pharmagnn_seed_aurocs(source)
    fresh = tool.welch([gnn[s] for s in sorted(gnn)],
                       [per_seed[s] for s in sorted(per_seed)])
    assert fresh == entry["pharmagnn_minus_baseline"], (
        f"{name}: recomputing Welch from {report} gives {fresh}, the artifact "
        f"stores {entry['pharmagnn_minus_baseline']}; rerun `{REGENERATE}`")


@requires_artifact
def test_the_comparison_proves_one_shared_test_set(stored):
    """The artifact may not be published without the row-for-row identity check.

    This is the whole point of the rerun: the claim is not "both were scored on
    8,873 rows" but "both were scored on the same 8,873 rows". Dropping the
    sentence would leave a comparison that looks matched and is not.
    """
    assert stored["split_rows"]["test"] == 8873
    source = stored["pharmagnn"]["source"]
    if not (ROOT / source).is_dir():
        pytest.skip(f"{source} absent; regenerate with `{REGENERATE}`")
    import numpy as np

    # The baselines' labels are the reference: the tool already proved they
    # equal the locally rebuilt split, so matching them needs no RDKit here.
    name, (_, pred_dir, pattern) = sorted(tool.BASELINES.items())[0]
    seed = next(iter(stored["baselines"][name]["per_seed_auroc"]))
    reference = np.load(ROOT / pred_dir / pattern.format(seed=seed))["y_true"]
    seeds = [int(s) for s in stored["pharmagnn"]["per_seed_auroc"]]
    problems = tool.pharmagnn_test_set_mismatches(source, seeds, reference)
    assert not problems, (
        "the artifact says PharmaGNN shares the baselines' test set, but: "
        + "; ".join(problems))
    reference_rows = stored["pharmagnn_kaggle_split_reference"]["split_rows"]
    assert all(rows["test"] != stored["split_rows"]["test"] for rows in reference_rows), (
        "the Kaggle reference block now reports the same test size as the local "
        "split; if the two really did converge, the retrain that produced this "
        "artifact is no longer needed and the retraction note should be revisited")


# JMIR takes its Welch diff/t from tools/multiplicity_correction.py (computed
# from the 4-dp per-seed AUROCs in this artifact and pinned tightly by
# tests/test_multiplicity_correction_is_live.py), which can differ from
# full-precision summary.json Welch calculations by <=0.0001 on diff and <=0.003
# on t.
WELCH_ROUNDING_TOLERANCE = {
    "ssWelchXgbDiff": 0.00015,
    "ssWelchXgbT": 0.004,
    "ssWelchGmpnnDiff": 0.00015,
    "ssWelchGmpnnT": 0.004,
    "ssWelchSsiDiff": 0.00015,
    "ssWelchSsiT": 0.004,
}


@requires_artifact
@pytest.mark.parametrize("numbers_tex", NUMBERS, ids=lambda p: p.parent.name)
@pytest.mark.parametrize("macro", sorted(MACRO_SOURCES))
def test_every_manuscript_macro_matches_the_artifact(stored, numbers_tex, macro):
    path, fmt = MACRO_SOURCES[macro]
    macros = _macros(numbers_tex)
    assert macro in macros, (
        f"{numbers_tex.relative_to(ROOT)} no longer defines \\{macro}; the "
        "scaffold comparison it carries would fall back to the retracted "
        "cross-split numbers")
    expected = fmt(_dig(stored, path))
    if macro in WELCH_ROUNDING_TOLERANCE:
        assert float(macros[macro]) == pytest.approx(
            float(expected), abs=WELCH_ROUNDING_TOLERANCE[macro]
        ), (
            f"{numbers_tex.relative_to(ROOT)} states \\{macro} = {macros[macro]}, "
            f"but {ARTIFACT.name}:{'.'.join(map(str, path))} now measures {expected}")
    else:
        assert macros[macro] == expected, (
            f"{numbers_tex.relative_to(ROOT)} states \\{macro} = {macros[macro]}, "
            f"but {ARTIFACT.name}:{'.'.join(map(str, path))} now measures {expected}")


@requires_artifact
@pytest.mark.parametrize("numbers_tex", NUMBERS, ids=lambda p: p.parent.name)
def test_the_published_confidence_interval_follows_from_the_spread(stored,
                                                                   numbers_tex):
    """\\ssGnnScafCi is derived, not measured, so it is checked rather than pinned."""
    auroc = stored["pharmagnn"]["auroc"]
    expected = T_CRIT[auroc["n"] - 1] * auroc["sd"] / math.sqrt(auroc["n"])
    stated = float(_macros(numbers_tex)["ssGnnScafCi"])
    assert stated == pytest.approx(expected, abs=5e-5), (
        f"{numbers_tex.relative_to(ROOT)} states a 95% CI half-width of "
        f"{stated}, but t(dof={auroc['n'] - 1}) on sd={auroc['sd']} over "
        f"n={auroc['n']} gives {expected:.4f}")
