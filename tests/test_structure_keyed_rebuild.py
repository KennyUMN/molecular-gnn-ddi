"""Guards for `data/rebuild_structure_keyed_dataset.py` (audit rec. 5 + 14).

The rebuild exists to make two defects impossible rather than smaller, so the
tests assert impossibility: in structure space the output may hold no self-pair,
no duplicate edge and no pair that is positive and negative at once. The rest
pin the degree-matched property that recommendation 5 asks for, and the refusal
to overwrite the table every published number is reproducible from.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "data" / "rebuild_structure_keyed_dataset.py"

pytest.importorskip("rdkit", reason="rdkit is required to canonicalize SMILES")


def _load():
    spec = importlib.util.spec_from_file_location("rebuild_structure_keyed", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rebuild = _load()

# Two accessions for the same molecule: ethanol written flat and with a stereo
# marker the project's key is meant to ignore. The third and fourth are distinct.
TWIN_A, TWIN_B = "CCO", "C(C)O"
OTHER_1, OTHER_2, OTHER_3 = "CCN", "CCC", "CCCl"


def _frame(rows):
    return pd.DataFrame(rows, columns=["drug1_name", "drug1_smiles", "drug2_name",
                                       "drug2_smiles", "interaction", "severity",
                                       "description"])


def _positive(n1, s1, n2, s2):
    return [n1, s1, n2, s2, 1, "Major", "test description"]


def _negative(n1, s1, n2, s2):
    return [n1, s1, n2, s2, 0, None, rebuild.NEGATIVE_DESCRIPTION]


@pytest.fixture
def twin_table():
    """DB001/DB002 are one molecule under two accessions; DB003..DB005 differ."""
    return _frame([
        _positive("DB001", TWIN_A, "DB003", OTHER_1),
        _positive("DB002", TWIN_B, "DB003", OTHER_1),   # same chemistry as above
        _positive("DB001", TWIN_A, "DB002", TWIN_B),    # a molecule with itself
        _positive("DB003", OTHER_1, "DB004", OTHER_2),
        _positive("DB004", OTHER_2, "DB005", OTHER_3),
        _negative("DB001", TWIN_A, "DB005", OTHER_3),
    ])


def test_twin_accessions_collapse_to_one_representative(twin_table):
    reps = rebuild.structure_representatives(twin_table)

    groups = {key: rep["members"] for key, rep in reps.items()}
    assert len(reps) == 4, f"expected 4 molecules, got {groups}"
    twin_group = next(m for m in groups.values() if len(m) > 1)
    assert sorted(twin_group) == ["DB001", "DB002"]
    assert all(rep["id"] == min(rep["members"]) for rep in reps.values()), (
        "the representative must be the smallest accession so the mapping is "
        "stable across machines")


def test_self_pairs_and_duplicate_chemistry_are_dropped(twin_table):
    reps = rebuild.structure_representatives(twin_table)
    by_name = {n: k for k, r in reps.items() for n in r["members"]}

    edges, _, _, stats = rebuild.positive_structure_edges(twin_table, reps, by_name)

    assert stats["dropped_self_pairs"] == 1
    assert stats["dropped_duplicate_structure_pairs"] == 1
    assert stats["positive_structure_edges"] == 3
    assert all(a != b for a, b in edges)


def test_negatives_never_collide_with_a_positive_or_themselves(twin_table):
    reps = rebuild.structure_representatives(twin_table)
    by_name = {n: k for k, r in reps.items() for n in r["members"]}
    positives, _, _, _ = rebuild.positive_structure_edges(twin_table, reps, by_name)

    negatives = rebuild.degree_matched_negatives(
        sorted(reps), set(positives), len(positives), random.Random(7))

    assert len(negatives) == len(positives)
    assert not (set(negatives) & set(positives)), (
        "a pair that is positive and negative at once is the 580-contradiction "
        "defect this rebuild exists to remove")
    assert all(a != b for a, b in negatives)


def test_degree_matched_sampling_fails_loudly_when_the_space_is_exhausted():
    """Three molecules have three possible edges; if all are positive, no negative exists."""
    keys = ["a", "b", "c"]
    positives = {("a", "b"), ("a", "c"), ("b", "c")}

    with pytest.raises(RuntimeError, match="unseen-pair space"):
        rebuild.degree_matched_negatives(keys, positives, 3, random.Random(1))


def test_degree_only_score_separates_uniform_negatives_and_not_matched_ones():
    """The shortcut Sec 1 measured, on a graph small enough to read by hand."""
    hubs, tails = ["h1", "h2", "h3"], ["t1", "t2", "t3", "t4", "t5", "t6"]
    positives = [(a, b) for a in hubs for b in tails]

    uniform_negatives = [(a, b) for a in tails for b in tails if a < b][:len(positives)]
    uniform = rebuild.degree_only_auroc(
        positives + uniform_negatives,
        [1] * len(positives) + [0] * len(uniform_negatives))

    matched = rebuild.degree_matched_negatives(
        hubs + tails, set(positives), len(positives) // 2, random.Random(3))
    matched_auroc = rebuild.degree_only_auroc(
        positives + sorted(matched),
        [1] * len(positives) + [0] * len(matched))

    assert uniform > 0.95, "uniform negatives leave degree almost fully predictive"
    assert matched_auroc < uniform, (
        "degree-matched negatives must shrink the shortcut; that is the whole "
        f"point of recommendation 5 (uniform {uniform:.3f} vs matched "
        f"{matched_auroc:.3f})")


def test_degree_only_auroc_counts_degree_from_positives_only():
    """A negative edge must not raise its own endpoints' degree."""
    edges = [("a", "b"), ("a", "c"), ("x", "y")]
    labels = [1, 1, 0]
    degree_from_positives = Counter({"a": 2, "b": 1, "c": 1})

    score = rebuild.degree_only_auroc(edges, labels)

    assert score == 1.0, (
        "with x and y at degree 0 the negative must score lowest; "
        f"expected degrees {dict(degree_from_positives)}")


def test_audit_table_counts_defects_per_pair_not_per_row():
    """A pair seen three times with mixed labels is one contradiction, not two.

    Section 2.3 counts 580 contradictory pairs and 6,814 repeated pairs on the
    shipped table. Counting per row instead gives 586 and 6,947 — numbers that
    look like a disagreement with the audit when they are only a different
    definition, so the definition is pinned here.
    """
    table = _frame([
        _positive("DB001", OTHER_1, "DB002", OTHER_2),
        _negative("DB001", OTHER_1, "DB002", OTHER_2),   # contradicts the above
        _negative("DB001", OTHER_1, "DB002", OTHER_2),   # third row, same pair
        _positive("DB003", OTHER_3, "DB003", OTHER_3),   # a self-pair
    ])

    out = rebuild.audit_table(table)

    assert out["duplicate_pairs"] == 1
    assert out["contradictory_pairs"] == 1
    assert out["self_pairs"] == 1
    assert out["distinct_pairs"] == 1


@pytest.mark.skipif(not (ROOT / "data" / "tdc_drugbank_ddi.csv").exists(),
                    reason="data/tdc_drugbank_ddi.csv is gitignored (68 MB); "
                           "rebuild it with `python data/build_tdc_dataset.py`")
def test_measured_defect_counts_still_match_the_audit():
    """Section 2.3's counts, re-derived by this second code path.

    If the shipped table is ever rebuilt these numbers move, and that must fail
    loudly: every claim in Sec 2.3 and in recommendation 14 is keyed to them.
    """
    stats_path = ROOT / "data" / "structure_keyed_rebuild_stats.json"
    if not stats_path.exists():
        pytest.skip("run data/rebuild_structure_keyed_dataset.py first")
    stats = json.loads(stats_path.read_text())

    assert stats["defects_in"] == {
        "self_pairs": 17, "duplicate_pairs": 6814, "contradictory_pairs": 580,
        "distinct_pairs": 375581, "unkeyable_rows": 259,
    }
    assert stats["defects_out"]["self_pairs"] == 0
    assert stats["defects_out"]["duplicate_pairs"] == 0
    assert stats["defects_out"]["contradictory_pairs"] == 0
    assert stats["accessions_in"] == 1706
    assert stats["structures_out"] == 1678
    assert stats["structure_twin_groups"] == 26
    assert round(stats["degree_only_auroc_out"], 4) == 0.6709, (
        "recommendation 5 is keyed to the degree-only shortcut falling to "
        "0.6709 under degree-matched negatives")


def test_rebuild_refuses_to_overwrite_the_source_table(tmp_path):
    src = tmp_path / "table.csv"
    src.write_text("drug1_name,drug1_smiles,drug2_name,drug2_smiles,"
                   "interaction,severity,description\n")
    argv = sys.argv
    sys.argv = ["rebuild_structure_keyed_dataset.py", "--in", str(src),
                "--out", str(src)]
    try:
        with pytest.raises(SystemExit, match="refusing to overwrite"):
            rebuild.main()
    finally:
        sys.argv = argv


def test_end_to_end_output_is_balanced_and_contradiction_free(twin_table, tmp_path):
    src = tmp_path / "in.csv"
    twin_table.to_csv(src, index=False)
    out = tmp_path / "out.csv"
    stats_path = tmp_path / "stats.json"
    argv = sys.argv
    sys.argv = ["rebuild_structure_keyed_dataset.py", "--in", str(src),
                "--out", str(out), "--stats", str(stats_path), "--seed", "11"]
    try:
        rebuild.main()
    finally:
        sys.argv = argv

    table = pd.read_csv(out)
    stats = json.loads(stats_path.read_text())
    assert stats["structures_out"] == 4
    assert stats["structure_twin_groups"] == 1
    assert table.interaction.value_counts().to_dict() == {1: 3, 0: 3}

    keyed = {}
    for row in table.itertuples(index=False):
        key = tuple(sorted((row.drug1_name, row.drug2_name)))
        assert key[0] != key[1], "no row may pair a molecule with itself"
        assert key not in keyed, "no chemical pair may appear twice"
        keyed[key] = row.interaction
