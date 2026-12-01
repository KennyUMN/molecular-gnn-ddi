"""The master notebook's results table must read the retrained sweep.

Priority item 9: the notebook carried a banner warning that its own table showed
retracted numbers, because the table read `runs_kaggle/<split>/summary.json` —
written before `_merge_structural_twins` closed the cold-start leak. A banner is
a patch over a wrong source, not a fix, and a reader who scrolls past it gets the
leaked numbers with no warning attached to the cell that printed them.

The table now reads `runs_kaggle/seed_variance.json`. These tests keep both
halves true: the banner must stay gone, and the table must keep reading the
sweep — including the row counts, since mixing a leaked split's train size with
a clean split's AUROC is the same defect one column over.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "archive" / "progress_deliverables" / "PharmaGNN_DDI_Master_Pipeline.ipynb"
VARIANCE = ROOT / "runs_kaggle" / "seed_variance.json"

pytestmark = pytest.mark.skipif(
    not NOTEBOOK.exists(),
    reason=f"{NOTEBOOK.name} is not in this tree")


@pytest.fixture(scope="module")
def cells():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in nb["cells"]]


@pytest.fixture(scope="module")
def table_cell(cells):
    matches = [c for c in cells if c.startswith("# Tabel hasil")]
    assert len(matches) == 1, f"expected one results-table cell, found {len(matches)}"
    return matches[0]


def test_the_audit_banner_is_gone(cells):
    offenders = [c[:80] for c in cells if "Status audit 2026-11-16" in c]
    assert not offenders, (
        "the banner is back. It warns that the notebook's own table is stale; "
        "fix the table's source instead: " + "; ".join(offenders))


def test_the_results_table_reads_the_seed_sweep(table_cell):
    assert 'RUNS / "seed_variance.json"' in table_cell
    assert '"test": {}' not in table_cell
    assert "summaries[s]['test']" not in table_cell, (
        "the per-split summary's test block is the pre-audit measurement")
    assert 'summaries[s]["test"]' not in table_cell


def test_the_table_takes_its_row_counts_from_the_same_sweep(table_cell):
    """The column that silently regressed once already."""
    assert "v['train_rows'][0]" in table_cell
    assert "v['test_rows'][0]" in table_cell
    assert "summaries[s]['train_rows']" not in table_cell, (
        "cold_start's pre-audit train count is 258,988 against 261,359 on the "
        "clean split; printing it beside the clean AUROC is the banner's defect "
        "one column over")


@pytest.mark.skipif(not VARIANCE.exists(),
                    reason="runs_kaggle/seed_variance.json not generated yet")
def test_the_sweep_artifact_carries_every_field_the_table_reads(table_cell):
    """A rename in the aggregator must fail here, not at notebook runtime."""
    variance = json.loads(VARIANCE.read_text(encoding="utf-8"))
    for split in ("random", "cold_start", "scaffold"):
        entry = variance[split]
        for key in ("train_rows", "val_rows", "test_rows", "epochs_run"):
            assert key in entry, f"{split} is missing {key}"
        for metric in ("auroc", "auprc", "accuracy", "f1", "precision", "recall"):
            assert {"mean", "sd", "n"} <= set(entry[metric]), (
                f"{split}.{metric} lacks mean/sd/n")
        assert len(entry["train_rows"]) == 1, (
            f"{split} seeds disagree on the train size: {entry['train_rows']}")


@pytest.mark.skipif(not VARIANCE.exists(),
                    reason="runs_kaggle/seed_variance.json not generated yet")
def test_the_retracted_cold_start_numbers_are_not_what_the_sweep_holds():
    variance = json.loads(VARIANCE.read_text(encoding="utf-8"))
    cold = variance["cold_start"]
    assert cold["test_rows"] == [3333], (
        "3,493 is the leaked split's test size")
    assert round(cold["auroc"]["mean"], 4) != 0.7623


GENERATOR = ROOT / "archive" / "generators" / "build_master_notebook.py"


@pytest.mark.skipif(not GENERATOR.exists(),
                    reason="build_master_notebook.py is not in this tree")
def test_the_generator_carries_the_same_fix_as_the_notebook(table_cell):
    """The notebook is generated, so a hand-edit to the .ipynb is not the fix.

    `build_master_notebook.py` writes this notebook. The audit banner was added
    to the .ipynb by hand and would have survived until the next rebuild wiped
    it; the results table is the opposite case — the generator holds it, so
    editing only the .ipynb would be undone by the next rebuild. Both sides have
    to agree.
    """
    generator = GENERATOR.read_text(encoding="utf-8")
    assert 'RUNS / "seed_variance.json"' in generator, (
        "the generator would rebuild the notebook reading the pre-audit "
        "per-split summaries again")
    assert "v['train_rows'][0]" in generator
    assert "Status audit 2026-11-16" not in generator, (
        "the banner must not come back through the generator")
    # The cell the notebook ships and the cell the generator writes are the same
    # text, so neither can drift without this failing.
    marker = "# Tabel hasil: dibaca dari runs_kaggle/seed_variance.json"
    assert marker in generator
    head = generator.index(marker)
    tail = generator.index('"""))', head)
    written = generator[head:tail]
    assert written.strip() == table_cell.strip(), (
        "the generator's results cell and the notebook's have drifted apart")
    assert 'summaries[s]["test"]' not in written
    assert "summaries[s]['test']" not in written


@pytest.mark.skipif(not GENERATOR.exists(),
                    reason="build_master_notebook.py is not in this tree")
def test_the_metric_bar_chart_reads_the_same_source_as_the_table(cells):
    """A chart drawn from the pre-audit summaries contradicts the table above it.

    The bar chart sat one cell below the results table and read
    `summaries[s]["test"]`, so it would have drawn a 0.7623 cold-start bar under
    a table stating 0.7340. Both now read the sweep, and the chart shows the
    between-seed sd as error bars, which the single-seed source could not.
    """
    generator = GENERATOR.read_text(encoding="utf-8")
    chart_cells = [c for c in cells if "axes[1, 0].bar(" in c]
    assert len(chart_cells) == 1, f"expected one bar chart, found {len(chart_cells)}"
    chart = chart_cells[0]
    for text, where in ((chart, "the notebook"), (generator, "the generator")):
        assert 'seed_variance[s][key]["mean"]' in text, (
            f"{where}'s bar chart does not read the sweep")
        assert "yerr=sds" in text, (
            f"{where}'s bar chart hides the between-seed spread")
    assert 'summaries[s]["test"][key]' not in chart
