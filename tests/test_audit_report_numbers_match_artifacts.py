"""Every headline number in AUDIT_REPORT.md must still match its measurement.

The report is the audit's deliverable, and most of its claims are numbers copied
out of a JSON artifact in `runs_kaggle/`. Copied numbers rot: re-run a script
with a different seed, a wider split or a fixed bug and the JSON moves while the
prose keeps asserting the old value. That is exactly the failure the audit found
throughout the project's own documentation, so the report must not repeat it.

Each case below names a claim in the report, the artifact that produced it, and
the path to the value. A mismatch fails with both numbers, so the fix is to
decide which one is right rather than to guess.
"""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "AUDIT_REPORT.md"
RUNS = ROOT / "runs_kaggle"


def _dig(blob, path):
    for key in path:
        blob = blob[key]
    return blob


def _load(name):
    """Artifacts live mostly in runs_kaggle/; a name with a slash is repo-relative."""
    path = (ROOT / name) if "/" in name else (RUNS / name)
    return json.loads(path.read_text(encoding="utf-8"))


# (artifact, key path, claimed value, decimal places as written in the report)
CASES = [
    # Section 4 / rescored metrics after _merge_structural_twins.
    ("audit_rescored_metrics.json", ("splits", "cold_start", "auroc"), 0.7590, 4),
    ("audit_rescored_metrics.json", ("splits", "scaffold", "auroc"), 0.6605, 4),
    ("audit_rescored_metrics.json", ("splits", "random", "auroc"), 0.9493, 4),
    # Section 7.5 calibration fitted on validation, measured on test.
    ("calibration_from_validation.json",
     ("splits", "scaffold", "platt_fitted_on_val", "brier"), 0.2218, 4),
    ("calibration_from_validation.json",
     ("splits", "scaffold", "platt_fitted_on_val", "ece_10bin"), 0.0324, 4),
    ("calibration_from_validation.json",
     ("splits", "scaffold", "raw", "brier"), 0.2526, 4),
    ("calibration_from_validation.json",
     ("splits", "cold_start", "raw", "ece_10bin"), 0.1408, 4),
    ("calibration_from_validation.json",
     ("splits", "random", "isotonic_fitted_on_val", "ece_10bin"), 0.0059, 4),
    # Section 3.2 latency scope.
    ("latency_distribution.json", ("inference_ms", "p95_ms"), 0.3153, 4),
    ("latency_distribution.json", ("featurization_steady_state_ms", "mean_ms"),
     0.4093, 4),
    # Section 2.4 structure-keyed rebuild with degree-matched negatives.
    ("data/structure_keyed_rebuild_stats.json", ("degree_only_auroc_in",),
     0.8852, 4),
    ("data/structure_keyed_rebuild_stats.json", ("degree_only_auroc_out",),
     0.6709, 4),
    # Section 8.3.1 / 8.3.2 five-seed sweep and 4.1.2 symmetric comparison.
    ("seed_variance.json", ("cold_start", "auroc", "mean"), 0.7340, 4),
    ("seed_variance.json", ("cold_start", "auroc", "sd"), 0.0187, 4),
    ("seed_variance.json", ("scaffold", "auroc", "mean"), 0.6693, 4),
    ("seed_variance.json", ("scaffold", "auroc", "sd"), 0.0281, 4),
    ("seed_variance.json", ("random", "auroc", "mean"), 0.9640, 4),
    ("seed_variance.json", ("random", "auroc", "sd"), 0.0007, 4),
    ("seed_variance.json",
     ("cold_start", "vs_ecfp4_xgb", "baseline_auroc", "mean"), 0.7234, 4),
    ("seed_variance.json",
     ("scaffold", "vs_ecfp4_xgb", "baseline_auroc", "mean"), 0.6566, 4),
    ("seed_variance.json",
     ("cold_start", "vs_ecfp4_xgb", "welch", "t"), 1.255, 3),
    ("seed_variance.json",
     ("scaffold", "vs_ecfp4_xgb", "welch", "t"), 0.979, 3),
    # Section 11.3 fingerprint ensemble, measured on both bags.
    ("fingerprint_ensemble.json", ("scaffold", "blend_50_50", "auroc"), 0.7069, 4),
    ("fingerprint_ensemble.json", ("cold_start", "blend_50_50", "auroc"), 0.7711, 4),
    ("served_fingerprint_blend.json",
     ("cold_start", "gnn_bag", "auroc"), 0.7722, 4),
    ("served_fingerprint_blend.json",
     ("cold_start", "blend_50_50", "auroc"), 0.7780, 4),
    ("served_fingerprint_blend.json",
     ("cold_start", "blend_50_50", "brier"), 0.1940, 4),
    # Section 2.4.1 retraining on the structure-keyed table.
    ("seed_variance_structkeyed.json", ("random", "auroc", "mean"), 0.9330, 4),
    ("seed_variance_structkeyed.json", ("cold_start", "auroc", "mean"), 0.6967, 4),
    ("seed_variance_structkeyed.json", ("scaffold", "auroc", "mean"), 0.6260, 4),
    ("seed_variance_structkeyed.json", ("cold_start", "auroc", "sd"), 0.0162, 4),
    ("seed_variance_structkeyed.json", ("scaffold", "auroc", "sd"), 0.0087, 4),
    # Section 2.4.1's central inference, at a matched epoch.
    ("shortcut_margin.json",
     ("random_val_auroc", "original_table", "mean"), 0.9570, 4),
    ("shortcut_margin.json",
     ("random_val_auroc", "structure_keyed_table", "mean"), 0.9326, 4),
    ("shortcut_margin.json", ("model_drop",), 0.0244, 4),
    ("shortcut_margin.json", ("degree_baseline_drop",), 0.2143, 4),
    ("shortcut_margin.json",
     ("margin_over_degree", "original_table"), 0.0718, 4),
    ("shortcut_margin.json",
     ("margin_over_degree", "structure_keyed_table"), 0.2617, 4),
    ("shortcut_margin.json", ("margin_growth_factor",), 3.64, 2),
    ("shortcut_margin.json", ("drop_ratio_baseline_over_model",), 8.8, 1),
    # Row and structure counts are written with Indonesian thousand separators
    # in the report, which this matcher does not parse; they are pinned instead
    # by tests/test_structure_keyed_rebuild.py against the same artifact.
]


@pytest.mark.parametrize("artifact,path,claimed,places", CASES)
def test_report_number_matches_its_artifact(artifact, path, claimed, places):
    measured = _dig(_load(artifact), path)
    assert round(measured, places) == claimed, (
        f"{artifact}:{'.'.join(map(str, path))} now measures {measured!r}, but "
        f"AUDIT_REPORT.md states {claimed}. Update whichever is stale."
    )


@pytest.mark.parametrize("artifact,path,claimed,places", CASES)
def test_the_claimed_value_actually_appears_in_the_report(artifact, path,
                                                          claimed, places):
    """Guards against pinning a number the report never makes."""
    text = REPORT.read_text(encoding="utf-8")
    english = f"{claimed:.{places}f}"
    indonesian = english.replace(".", ",")
    trimmed_en = english.rstrip("0").rstrip(".")
    trimmed_id = trimmed_en.replace(".", ",")
    assert any(form in text for form in (english, indonesian,
                                         trimmed_en, trimmed_id)), (
        f"AUDIT_REPORT.md no longer states {english} for "
        f"{artifact}:{'.'.join(map(str, path))}; drop the case or restore the "
        "claim"
    )


def test_every_runs_kaggle_artifact_is_valid_json():
    """A truncated artifact reads as a missing finding, not as an error."""
    broken = []
    for path in sorted(RUNS.glob("*.json")):
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            broken.append(f"{path.name}: {error}")
    assert not broken, "unreadable measurement artifacts: " + "; ".join(broken)


def test_report_cites_no_retracted_cold_start_auroc():
    """0.7623 was measured on the leaked 3,493-row split; 0.7590 replaced it."""
    markers = ("lama", "sebelum", "retract", "bocor", "stale", "predates",
               "usang", "dilaporkan", "3.493", "seed", "patience",
               "bukan 0,7623", "bersih", "0,7590")
    lines = REPORT.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if "0,7623" not in line and "0.7623" not in line:
            continue
        # A retraction often puts the marker in the neighbouring clause, so
        # judge the sentence, not the line the number happens to land on.
        window = " ".join(lines[max(0, index - 2):index + 3]).lower()
        assert any(word in window for word in markers), (
            f"AUDIT_REPORT.md:{index + 1} states 0.7623 with nothing nearby "
            "marking it as the retracted pre-fix value"
        )


def test_section_7_5_exists_and_names_its_script():
    text = REPORT.read_text(encoding="utf-8")
    assert re.search(r"^### 7\.5 ", text, re.MULTILINE), "section 7.5 missing"
    assert "data/fit_probability_calibration.py" in text, (
        "section 7.5 must name the script that produced its numbers"
    )


def test_neither_entity_split_beats_the_fingerprint_baseline_significantly():
    """Section 4.1.2's verdict, read off the artifact rather than the prose.

    This is the single claim the project's framing rests on: if the GNN ever
    does clear the baseline, the report's conclusion must change rather than
    survive as a copied sentence. The flag is computed by
    tools/aggregate_seed_runs.py from the Welch statistic and the two-sided
    0.05 critical value, so a verdict cannot be asserted by hand here.
    """
    variance = _load("seed_variance.json")
    verdicts = {}
    for split in ("cold_start", "scaffold"):
        comparison = variance[split]["vs_ecfp4_xgb"]
        assert comparison["baseline_auroc"]["n"] >= 5, (
            f"{split}: recommendation 11(a) asks for at least five seeds on "
            "BOTH sides; the baseline has "
            f"{comparison['baseline_auroc']['n']}")
        assert variance[split]["auroc"]["n"] >= 5, (
            f"{split}: the GNN side has only {variance[split]['auroc']['n']} "
            "seeds")
        verdicts[split] = comparison["significant_at_0.05"]
    assert verdicts == {"cold_start": False, "scaffold": False}, (
        "the GNN now separates from ECFP4+XGBoost on "
        f"{[k for k, v in verdicts.items() if v]}. Sections 4.1.1, 4.1.2 and "
        "priority item 11 all state the opposite and must be rewritten, not "
        "left standing."
    )


def test_the_served_blend_verdict_follows_from_its_own_bootstrap():
    """Section 11.3 refuses to change the serving path on these two intervals.

    The AUROC gain's interval crosses zero and the Brier gain's does not. If a
    rerun moved either one, the section's conclusion would be the opposite of
    what the artifact says, so the shape of both intervals is pinned rather
    than their endpoints alone.
    """
    served = _load("served_fingerprint_blend.json")["cold_start"]

    auroc = served["blend_vs_gnn_bootstrap"]
    assert auroc["excludes_zero"] is False, (
        "the blend now beats the served bag on ranking; section 11.3 and "
        "priority item 11(ii) say it does not and must be rewritten")
    assert auroc["ci95_low"] < 0 < auroc["ci95_high"]

    brier = served["blend_vs_gnn_brier_bootstrap"]
    assert brier["lower_is_better"] is True
    assert brier["excludes_zero"] is True, (
        "the Brier improvement is the one measured gain section 11.3 reports")
    assert brier["ci95_high"] < 0, "a Brier gain must be a negative difference"


def test_removing_the_shortcut_costs_the_baseline_more_than_the_model():
    """Section 2.4.1's correction to how Section 1 is read.

    Section 1 showed drug degree is *sufficient* to reach most of the random
    score. Section 2.4.1 claims the model does not *depend* on it. That claim
    lives or dies on one inequality, so the inequality is the test rather than
    the two numbers that currently satisfy it.
    """
    margin = _load("shortcut_margin.json")

    assert margin["degree_baseline_drop"] > margin["model_drop"], (
        "removing the degree shortcut now costs the model at least as much as "
        "it costs the degree-only baseline, which is the opposite of what "
        "section 2.4.1 concludes")
    assert margin["margin_growth_factor"] > 1.0, (
        "the model's margin over a baseline that reads no atom must widen when "
        "the shortcut is removed, or the rebuild's case collapses")
    original = margin["random_val_auroc"]["original_table"]
    rebuilt = margin["random_val_auroc"]["structure_keyed_table"]
    assert original["n"] == rebuilt["n"] >= 3, (
        "the comparison must use the same number of seeds on both tables")
    assert margin["matched_epoch"] == 40, (
        "both sweeps stopped at their epoch cap, so only a matched epoch "
        "compares training budgets fairly")
