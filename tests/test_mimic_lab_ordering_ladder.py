"""Provenance and small-cell suppression guards for the Figure 4B MIMIC-IV lab ladder.

Figure 4B used to plot five hardcoded unweighted/weighted ADE rates and silently
omit the 1/6 and 4/6 baseline-lab bins. These tests verify that:
  1. `compute_lab_ordering_ade_ladder` computes exact unweighted and 1/k-weighted
     ADE rates and enforces PhysioNet n < 11 small-cell suppression.
  2. A lone suppressed bin cannot be recovered by subtracting the published bins
     from the published cohort total.
  3. `data/mimic_multimodal_stats.json["lab_ordering_ade_ladder"]` holds all 7
     bins (0/6 through 6/6), sums to the exact cohort row total, obeys n >= 11,
     and matches the pinned `numbers.tex` endpoint macros.
  4. `scripts/generate_scientific_reports_figures.py::make_fig4` loads the ladder
     dynamically from `data/mimic_multimodal_stats.json` with zero hardcoded
     rates.
  5. When the anonymized local PhysioNet derived `.npz` cache is present, every
     bin in `data/mimic_multimodal_stats.json` matches the live cohort cache.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np
import pytest

from data.build_mimic_multimodal_dataset import (
    DEFAULT_DERIVED_DIR,
    LAB_FEATURE_NAMES,
    SMALL_CELL,
    compute_lab_ordering_ade_ladder,
)
from src.multimodal import PATIENT_FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
MM_STATS = ROOT / "data" / "mimic_multimodal_stats.json"
FIG_SCRIPT = ROOT / "scripts" / "generate_scientific_reports_figures.py"
NUMBERS_TEX = ROOT / "paper" / "jmir" / "numbers.tex"
DOCX_BUILDER = ROOT / "paper" / "jmir" / "build_jmir_docx.py"


def test_compute_lab_ordering_ade_ladder_rates_and_small_cell_suppression() -> None:
    """Verify exact unweighted/weighted math and n < 11 suppression rules."""
    n_feat = len(PATIENT_FEATURE_NAMES)
    lab_mask_cols = [n_feat + PATIENT_FEATURE_NAMES.index(f) for f in LAB_FEATURE_NAMES]

    rows_x = []
    rows_y = []
    rows_w = []

    # Bin 0/6: 25 rows (12 ADE with w=0.5, 13 non-ADE with w=1.0) -> survives n>=11
    for i in range(25):
        x = np.zeros(2 * n_feat, dtype=np.float32)
        rows_x.append(x)
        is_pos = 1.0 if i < 12 else 0.0
        rows_y.append(is_pos)
        rows_w.append(0.5 if is_pos else 1.0)

    # Bin 1/6: 8 rows -> suppressed because total n < 11
    for i in range(8):
        x = np.zeros(2 * n_feat, dtype=np.float32)
        x[lab_mask_cols[0]] = 1.0
        rows_x.append(x)
        rows_y.append(1.0 if i < 4 else 0.0)
        rows_w.append(1.0)

    # Bin 6/6: 30 rows with only 5 positives -> suppressed because 0 < n_pos < 11
    for i in range(30):
        x = np.zeros(2 * n_feat, dtype=np.float32)
        for col in lab_mask_cols:
            x[col] = 1.0
        rows_x.append(x)
        rows_y.append(1.0 if i < 5 else 0.0)
        rows_w.append(1.0)

    ladder = compute_lab_ordering_ade_ladder(
        np.asarray(rows_x), np.asarray(rows_y), np.asarray(rows_w), small_cell=SMALL_CELL
    )
    by_k = {b["labs_ordered"]: b for b in ladder["bins"]}
    assert sorted(by_k) == list(range(7))

    b0 = by_k[0]
    assert b0["suppressed"] is False
    assert b0["samples"] == 25
    assert b0["positive_ade_samples"] == 12
    assert b0["ade_rate_unweighted"] == pytest.approx(12 / 25, abs=1e-6)
    expected_wt = (12 * 0.5) / (12 * 0.5 + 13 * 1.0)
    assert b0["ade_rate_weighted"] == pytest.approx(expected_wt, abs=1e-6)

    assert by_k[1]["suppressed"] is True
    assert by_k[1]["samples"] == f"<{SMALL_CELL}"
    assert by_k[1]["ade_rate_unweighted"] is None

    assert by_k[6]["suppressed"] is True
    assert by_k[6]["positive_ade_samples"] == f"<{SMALL_CELL}"
    assert by_k[6]["ade_rate_unweighted"] is None


def test_a_lone_suppressed_bin_is_not_recoverable_by_subtraction() -> None:
    """The seven bins partition the cohort and total_rows is published with them.

    With one bin hidden, its row count was exactly total_rows minus the six
    published bins, which hands back the cell that suppression is there to hide.
    A second bin is suppressed alongside it so only the pair's sum is derivable.
    """
    n_feat = len(PATIENT_FEATURE_NAMES)
    lab_mask_cols = [n_feat + PATIENT_FEATURE_NAMES.index(f) for f in LAB_FEATURE_NAMES]
    # Bin 3 falls below the threshold; bin 4 is the smallest bin above it, so it
    # is the one the suppression should take as the complement.
    sizes = {0: 30, 1: 30, 2: 30, 3: 8, 4: 24, 5: 30, 6: 30}

    rows_x, rows_y, rows_w = [], [], []
    for k, n_rows in sizes.items():
        for i in range(n_rows):
            x = np.zeros(2 * n_feat, dtype=np.float32)
            for col in lab_mask_cols[:k]:
                x[col] = 1.0
            rows_x.append(x)
            rows_y.append(1.0 if i < n_rows // 2 else 0.0)
            rows_w.append(1.0)

    ladder = compute_lab_ordering_ade_ladder(
        np.asarray(rows_x), np.asarray(rows_y), np.asarray(rows_w), small_cell=SMALL_CELL
    )
    by_k = {b["labs_ordered"]: b for b in ladder["bins"]}
    assert by_k[3]["suppressed"] is True, "the sub-threshold bin must be suppressed"
    assert by_k[4]["suppressed"] is True, (
        "no complement was suppressed, so bin 3 is recoverable by subtraction")
    assert "complementary suppression" in by_k[4]["suppression_reason"]

    published = [int(b["samples"]) for b in ladder["bins"] if not b["suppressed"]]
    assert len(published) == 5
    residual = int(ladder["total_rows"]) - sum(published)
    assert residual == sizes[3] + sizes[4]
    hidden_counts = {sizes[3], sizes[4]}
    assert residual not in hidden_counts, (
        f"subtracting the published bins recovers a suppressed cell exactly: {residual}")

    # A bin that is suppressed on its own account keeps its own reason, and the
    # complement never publishes a rate that would reveal its share of the residual.
    assert str(SMALL_CELL) in by_k[3]["suppression_reason"]
    for k in (3, 4):
        assert by_k[k]["ade_rate_unweighted"] is None
        assert by_k[k]["ade_rate_weighted"] is None


def test_mimic_stats_artifact_carries_complete_seven_bin_ladder_matching_macros() -> None:
    """Every bin 0/6..6/6 must be recorded, satisfy n>=11, and match numbers.tex."""
    stats = json.loads(MM_STATS.read_text(encoding="utf-8"))
    ladder = stats["lab_ordering_ade_ladder"]
    bins = ladder["bins"]
    assert [b["labs_ordered"] for b in bins] == list(range(7))
    assert ladder["lab_features"] == list(LAB_FEATURE_NAMES)
    assert ladder["small_cell_threshold"] == SMALL_CELL

    split_total = sum(
        int(stats["splits_patient_disjoint"][s]["samples"]) for s in ("train", "val", "test")
    )
    assert ladder["total_rows"] == split_total
    assert sum(int(b["samples"]) for b in bins) == split_total

    for b in bins:
        assert b["suppressed"] is False
        assert int(b["samples"]) >= SMALL_CELL
        assert int(b["positive_ade_samples"]) >= SMALL_CELL
        assert b["ade_rate_unweighted_pct"] == pytest.approx(
            round(100.0 * b["ade_rate_unweighted"], 2), abs=1e-9
        )
        assert b["ade_rate_weighted_pct"] == pytest.approx(
            round(100.0 * b["ade_rate_weighted"], 2), abs=1e-9
        )

    numbers = NUMBERS_TEX.read_text(encoding="utf-8")
    m0 = re.search(r"\\newcommand\{\\mimicAuditLabZeroAde\}\{([^}]+)\}", numbers)
    m6 = re.search(r"\\newcommand\{\\mimicAuditLabSixAde\}\{([^}]+)\}", numbers)
    mj = re.search(r"\\newcommand\{\\mimicAuditLabJump\}\{([^}]+)\}", numbers)
    assert m0 and m6 and mj
    assert float(m0.group(1)) == pytest.approx(bins[0]["ade_rate_unweighted_pct"], abs=1e-9)
    assert float(m6.group(1)) == pytest.approx(bins[6]["ade_rate_unweighted_pct"], abs=1e-9)
    expected_jump = f"{bins[6]['ade_rate_unweighted'] / bins[0]['ade_rate_unweighted']:.1f}"
    assert mj.group(1) == expected_jump

    builder_src = DOCX_BUILDER.read_text(encoding="utf-8")
    assert "3.2×" not in builder_src, "build_jmir_docx.py hardcodes literal '3.2×' instead of N['mimicAuditLabJump']"
    assert "N['mimicAuditLabJump']" in builder_src
    assert "across all 7 baseline" not in builder_src, (
        "Figure 4 caption must anchor to 0/6-to-6/6 endpoints rather than claiming a rise across all 7 bins"
    )


def test_figure_4b_loads_ladder_from_artifact_without_hardcoded_rates() -> None:
    """Guard against re-introducing hardcoded lab-ordering rates into make_fig4."""
    src = FIG_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fig4_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "make_fig4"
    )
    # String constants in the AST, not the function's source text: a comment
    # naming the artifact satisfied a substring check even with the load removed.
    literals = {
        node.value for node in ast.walk(fig4_node)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert "data/mimic_multimodal_stats.json" in literals, (
        "make_fig4 no longer reads the stats artifact; a comment naming it is not enough")
    assert "lab_ordering_ade_ladder" in literals
    assert "suppressed" in literals, (
        "make_fig4 must still filter small-cell-suppressed bins out of the figure")

    forbidden_literals = {6.05, 9.09, 10.68, 17.80, 19.17, 5.34, 8.61, 10.27, 16.84, 18.56}
    numeric_consts = {
        float(node.value)
        for node in ast.walk(fig4_node)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    }
    leaked = forbidden_literals & numeric_consts
    assert not leaked, f"make_fig4 still hardcodes lab-ladder values: {sorted(leaked)}"


def test_mimic_stats_ladder_matches_live_derived_cache_when_available() -> None:
    """When the local anonymized PhysioNet .npz cache exists, verify exact parity."""
    cache_path = DEFAULT_DERIVED_DIR / "mimic_multimodal_cold_start.npz"
    if not cache_path.is_file():
        pytest.skip(
            f"{cache_path} absent (PhysioNet MIMIC-IV v3.1 derived tensor cache lives outside git)"
        )
    stats = json.loads(MM_STATS.read_text(encoding="utf-8"))
    with np.load(cache_path) as data:
        recomputed = compute_lab_ordering_ade_ladder(
            data["x_pat"], data["y"], data["weights"], small_cell=SMALL_CELL
        )
    assert stats["lab_ordering_ade_ladder"] == recomputed
