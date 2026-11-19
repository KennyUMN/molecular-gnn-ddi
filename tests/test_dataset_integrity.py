"""Row-level integrity of the DDI table, and structure-pair leak across splits.

Every earlier split test asked whether a DRUG or a SCAFFOLD crosses the split
boundary. None asked whether the same CHEMISTRY does. 26 groups of DrugBank
accessions map to one molecule under the project's own stereo-insensitive
`canonical_smiles`, so `(DB00523, X)` and `(DB00755, X)` are one pair in
chemistry space and two in id space. Measured consequences (AUDIT Sec 2.1):

* cold_start and scaffold: 0 contaminated test rows — `_merge_structural_twins`
  and the scaffold key already prevent it. These tests pin that at 0 so a
  refactor cannot reintroduce the leak silently.
* 17 structure pairs are a molecule with itself under two accessions, 6 of them
  labelled non-interacting. These are not DDI observations at all.
* 580 structure pairs carry contradictory labels somewhere in the table.

The expensive full-table scan lives in the audit script; these tests use a
bounded sample plus the recorded invariants.
"""

from __future__ import annotations

from collections import defaultdict

import pandas as pd
import pytest

from src.dataset import canonical_smiles, split_dataset

DATA_PATH = "data/tdc_drugbank_ddi.csv"

# Recorded by scratchpad/dataset_integrity.py over all 382,804 rows.
EXPECTED_ROWS = 382804
EXPECTED_DRUG_IDS = 1706
EXPECTED_DISTINCT_STRUCTURES = 1678
EXPECTED_TWIN_GROUPS = 26
EXPECTED_SELF_PAIRS = 17
EXPECTED_CONTRADICTORY_STRUCTURE_PAIRS = 580


@pytest.fixture(scope="module")
def df():
    try:
        return pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        pytest.skip("dataset not present in this checkout")


def _structure_key(row):
    a = canonical_smiles(row["drug1_smiles"])
    b = canonical_smiles(row["drug2_smiles"])
    if a is None or b is None:
        return None
    return tuple(sorted((a, b)))


def test_no_exact_duplicate_rows(df) -> None:
    assert int(df.duplicated().sum()) == 0


def test_no_duplicate_identity_pairs(df) -> None:
    """A pair appearing twice by id would put it on both sides of a random split."""
    keys = [tuple(sorted((str(a), str(b))))
            for a, b in zip(df.drug1_name, df.drug2_name)]
    assert len(set(keys)) == len(keys)


def test_no_self_pairs_by_identity(df) -> None:
    assert not any(str(a) == str(b)
                   for a, b in zip(df.drug1_name, df.drug2_name))


def test_row_and_entity_counts_are_the_documented_ones(df) -> None:
    assert len(df) == EXPECTED_ROWS
    ids = set(map(str, df.drug1_name)) | set(map(str, df.drug2_name))
    assert len(ids) == EXPECTED_DRUG_IDS


def test_labels_are_balanced_by_construction(df) -> None:
    """Negatives are sampled 1:1, so any drift means the builder changed."""
    assert df.interaction.mean() == pytest.approx(0.5, abs=1e-6)


@pytest.mark.parametrize("split", ["cold_start", "scaffold"])
def test_entity_splits_leak_no_structure_pair(df, split) -> None:
    """The real invariant: no test pair's CHEMISTRY may appear in train or val."""
    train, val, test = split_dataset(df, split)
    seen = set()
    for part in (train, val):
        for _, row in part.iterrows():
            key = _structure_key(row)
            if key is not None:
                seen.add(key)
    leaked = sum(1 for _, row in test.iterrows()
                 if (key := _structure_key(row)) is not None and key in seen)
    assert leaked == 0, f"{leaked} test rows share a structure pair with train/val"


def test_structure_twins_exist_and_are_the_documented_count(df) -> None:
    """Pins why the leak is possible at all: ids are not molecules."""
    by_structure = defaultdict(set)
    for name, smiles in (list(zip(df.drug1_name, df.drug1_smiles))
                         + list(zip(df.drug2_name, df.drug2_smiles))):
        key = canonical_smiles(smiles)
        if key is not None:
            by_structure[key].add(str(name))
    twins = {k: v for k, v in by_structure.items() if len(v) > 1}
    assert len(by_structure) == EXPECTED_DISTINCT_STRUCTURES
    assert len(twins) == EXPECTED_TWIN_GROUPS


def test_self_pairs_in_structure_space_are_the_documented_count(df) -> None:
    """A molecule paired with itself under two accessions is not a DDI row.

    Left in the data on purpose for now (removing them changes every split and
    every published number); pinned so the count cannot grow unnoticed.
    """
    seen = set()
    for _, row in df.iterrows():
        key = _structure_key(row)
        if key is not None and key[0] == key[1]:
            seen.add(key)
    assert len(seen) == EXPECTED_SELF_PAIRS
