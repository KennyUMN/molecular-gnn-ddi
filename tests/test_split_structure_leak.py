"""Cold-start split must separate molecules, not just drug names.

Two DrugBank accessions can share one structure once stereochemistry is
dropped (the featurizer ignores chirality), so a name-only split can put the
same model input on both sides of the train/test boundary.
"""
import pandas as pd

from src.dataset import _entity_bucket_table, canonical_smiles, split_dataset

MAX_CHAIN_LENGTH = 12
END_GROUPS = ("O", "N", "Cl", "Br", "F", "S")
BACKBONES = ["C" * length + group
             for length in range(1, MAX_CHAIN_LENGTH + 1) for group in END_GROUPS]


def _names_in_bucket(names, wanted):
    table = _entity_bucket_table([n.lower() for n in names])
    return [n for n in names if table[n.lower()] == wanted]


def _twin_frame():
    """Fully connected pair table where one test-bucket name and one
    train-bucket name carry the same structure."""
    names = [f"drug{i:03d}" for i in range(len(BACKBONES))]
    smiles = dict(zip(names, BACKBONES))
    test_twin = _names_in_bucket(names, "test")[0]
    train_twin = _names_in_bucket(names, "train")[0]
    smiles[test_twin] = smiles[train_twin]
    rows = [{"drug1_name": a, "drug1_smiles": smiles[a],
             "drug2_name": b, "drug2_smiles": smiles[b], "interaction": (i + j) % 2}
            for i, a in enumerate(names) for j, b in enumerate(names) if i < j]
    return pd.DataFrame(rows), test_twin, train_twin


def _structures(frame):
    return {canonical_smiles(s) for s in pd.concat([frame.drug1_smiles, frame.drug2_smiles])}


def test_cold_start_test_structures_are_absent_from_train():
    df, _, _ = _twin_frame()
    train_df, val_df, test_df = split_dataset(df, split_type="cold_start")
    assert len(test_df) > 0
    assert not (_structures(test_df) & _structures(train_df))
    assert not (_structures(val_df) & _structures(train_df))


def test_structural_twin_follows_its_train_side_partner():
    df, test_twin, train_twin = _twin_frame()
    train_df, _, test_df = split_dataset(df, split_type="cold_start")
    test_names = set(test_df.drug1_name) | set(test_df.drug2_name)
    train_names = set(train_df.drug1_name) | set(train_df.drug2_name)
    assert test_twin not in test_names
    assert {test_twin, train_twin} <= train_names
