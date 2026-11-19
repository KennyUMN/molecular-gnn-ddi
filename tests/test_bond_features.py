"""Bond features are opt-in: edge_dim=None must reproduce the shipped model exactly.

Audit recommendation 7 proposed feeding bond descriptors into GATv2 attention.
These tests pin the two properties that make that change safe to ship:
the default architecture is untouched, and the opt-in path actually uses the
bond information rather than silently ignoring it.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import BOND_FEATURE_DIM, collate_ddi_batch, smiles_to_graph
from src.model import MolecularGNN_DDI

ASPIRIN = "CC(=O)OC1=CC=CC=C1C(=O)O"
CAFFEINE = "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"


def _pair_batch(smiles_a, smiles_b):
    item = {
        "d1_name": "a",
        "d2_name": "b",
        "d1_graph": smiles_to_graph(smiles_a),
        "d2_graph": smiles_to_graph(smiles_b),
        "label": torch.tensor(0.0),
    }
    return collate_ddi_batch([item])


def test_graph_carries_one_bond_feature_row_per_directed_edge():
    g = smiles_to_graph(ASPIRIN)
    assert g["edge_attr"].shape == (g["edge_index"].size(1), BOND_FEATURE_DIM)


def test_bond_features_distinguish_single_from_aromatic():
    # Benzene is all-aromatic, in-ring; ethane is a single acyclic bond.
    benzene = smiles_to_graph("c1ccccc1")["edge_attr"]
    ethane = smiles_to_graph("CC")["edge_attr"]
    assert not torch.equal(benzene[0], ethane[0])
    # is_in_ring is the last column.
    assert benzene[:, -1].min() == 1.0
    assert ethane[:, -1].max() == 0.0


def test_single_atom_molecule_has_empty_but_well_shaped_edge_attr():
    g = smiles_to_graph("[Na+]")
    assert g["edge_attr"].shape == (0, BOND_FEATURE_DIM)


def test_collate_concatenates_edge_attr_to_match_edge_index():
    batch = _pair_batch(ASPIRIN, CAFFEINE)
    for key in ("d1", "d2"):
        g = batch[key]
        assert g["edge_attr"].shape == (g["edge_index"].size(1), BOND_FEATURE_DIM)


def test_default_model_creates_no_edge_parameters():
    """The shipped default must stay checkpoint-compatible."""
    model = MolecularGNN_DDI()
    assert model.edge_dim is None
    assert not any("lin_edge" in name for name in model.state_dict())


def test_default_model_ignores_edge_attr_entirely():
    """Feeding or withholding edge_attr must not move a default model's output."""
    torch.manual_seed(0)
    model = MolecularGNN_DDI().eval()
    batch = _pair_batch(ASPIRIN, CAFFEINE)

    with torch.no_grad():
        with_attr = model(batch["d1"], batch["d2"])["logits"]
        stripped = (
            {k: v for k, v in batch["d1"].items() if k != "edge_attr"},
            {k: v for k, v in batch["d2"].items() if k != "edge_attr"},
        )
        without_attr = model(*stripped)["logits"]

    assert torch.equal(with_attr, without_attr)


def test_edge_dim_model_creates_edge_parameters_per_layer():
    model = MolecularGNN_DDI(edge_dim=BOND_FEATURE_DIM)
    edge_params = [n for n in model.state_dict() if "lin_edge" in n]
    assert len(edge_params) == len(model.gnn_layers)


def test_edge_dim_model_output_depends_on_bond_features():
    """The opt-in path must actually consume edge_attr."""
    torch.manual_seed(0)
    model = MolecularGNN_DDI(edge_dim=BOND_FEATURE_DIM).eval()
    batch = _pair_batch(ASPIRIN, CAFFEINE)

    with torch.no_grad():
        baseline = model(batch["d1"], batch["d2"])["logits"]
        perturbed_d1 = dict(batch["d1"])
        perturbed_d1["edge_attr"] = torch.zeros_like(perturbed_d1["edge_attr"])
        perturbed = model(perturbed_d1, batch["d2"])["logits"]

    assert not torch.allclose(baseline, perturbed)


def test_edge_dim_model_still_runs_when_edge_attr_missing():
    """Robustness: an old cached graph without edge_attr must not crash."""
    torch.manual_seed(0)
    model = MolecularGNN_DDI(edge_dim=BOND_FEATURE_DIM).eval()
    batch = _pair_batch(ASPIRIN, CAFFEINE)
    legacy = (
        {k: v for k, v in batch["d1"].items() if k != "edge_attr"},
        {k: v for k, v in batch["d2"].items() if k != "edge_attr"},
    )
    with torch.no_grad():
        out = model(*legacy)["logits"]
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("smiles", [ASPIRIN, CAFFEINE, "c1ccccc1", "CC"])
def test_bond_feature_rows_are_one_hot_plus_two_flags(smiles):
    attr = smiles_to_graph(smiles)["edge_attr"]
    # First len-2 columns are a one-hot bond type; last two are 0/1 flags.
    one_hot = attr[:, : BOND_FEATURE_DIM - 2]
    assert torch.equal(one_hot.sum(dim=1), torch.ones(attr.size(0)))
    flags = attr[:, BOND_FEATURE_DIM - 2:]
    assert torch.isin(flags, torch.tensor([0.0, 1.0])).all()
