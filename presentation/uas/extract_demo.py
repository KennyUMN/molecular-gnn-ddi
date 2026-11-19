"""Bake model-derived data for the UAS deck into demo_data.json.

Runs the cold-start checkpoint on the Warfarin + Aspirin holdout pair and stores
RDKit 2D coordinates, soft-group assignments, cross-attention weights and
per-block parameter counts, so the HTML deck needs no Python at show time.

Run: .venv/bin/python presentation/uas/extract_demo.py
"""
import json
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from rdkit import Chem  # noqa: E402
from rdkit.Chem import AllChem  # noqa: E402

from src.dataset import collate_ddi_batch, smiles_to_graph  # noqa: E402
from src.export_onnx import load_trained_model  # noqa: E402
from src.model import MolecularGNN_DDI  # noqa: E402

CHECKPOINT = os.path.join(ROOT, "runs_kaggle/cold_start/best_model.pt")
DRUG_DB = os.path.join(ROOT, "data/drugs_database.json")
OUT = os.path.join(os.path.dirname(__file__), "demo_data.json")
PAIR = ("Warfarin", "Aspirin")


def molecule_layout(smiles):
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    conf = mol.GetConformer()
    atoms = []
    for atom in mol.GetAtoms():
        pos = conf.GetAtomPosition(atom.GetIdx())
        atoms.append({
            "el": atom.GetSymbol(),
            "x": round(pos.x, 3),
            "y": round(pos.y, 3),
            "ar": bool(atom.GetIsAromatic()),
        })
    bonds = [
        [b.GetBeginAtomIdx(), b.GetEndAtomIdx(), str(b.GetBondType())]
        for b in mol.GetBonds()
    ]
    return atoms, bonds


def block_params(model):
    def count(module):
        return sum(p.numel() for p in module.parameters())

    blocks = [
        ("atom_proj", "Proyeksi atom 24 -> 64", count(model.atom_proj)),
        ("gnn", "3x GATv2Layer (64 -> 64, 4 head) + LayerNorm",
         count(model.gnn_layers) + count(model.layer_norms)),
        ("pool", "Substructure pooling K=4", count(model.substructure_pooler)),
        ("cross", "Cross-attention dua arah", count(model.cross_attention)),
        ("head", "MLP fusi 512 -> 128 -> 64 -> 1", count(model.classifier)),
    ]
    total = sum(p.numel() for p in model.parameters())
    return blocks, total


def main():
    with open(DRUG_DB) as handle:
        drugs = json.load(handle)
    smiles = [drugs[name] for name in PAIR]

    model = load_trained_model(CHECKPOINT)
    blocks, total = block_params(model)

    graphs = [smiles_to_graph(s) for s in smiles]
    batch = collate_ddi_batch([{
        "d1_graph": graphs[0],
        "d2_graph": graphs[1],
        "label": torch.tensor(1.0),
        "d1_name": PAIR[0],
        "d2_name": PAIR[1],
    }])
    with torch.no_grad():
        out = model(batch["d1"], batch["d2"])

    logits, prob = out["logits"], out["prob"]
    cross_weights = out["cross_weights"]
    assign_1, assign_2 = out["assign_1"], out["assign_2"]
    payload = {
        "checkpoint": "runs_kaggle/cold_start/best_model.pt",
        "pair": list(PAIR),
        "smiles": smiles,
        "prob": round(float(prob.reshape(-1)[0]), 4),
        "logit": round(float(logits.reshape(-1)[0]), 4),
        "params": {"blocks": blocks, "total": total},
        "cross": [[round(float(v), 4) for v in row] for row in cross_weights[0].tolist()]
        if cross_weights is not None else None,
        "molecules": [],
    }
    for name, smi, assign in zip(PAIR, smiles, (assign_1, assign_2)):
        atoms, bonds = molecule_layout(smi)
        weights = [[round(float(v), 3) for v in row] for row in assign.tolist()]
        payload["molecules"].append({
            "name": name, "smiles": smi, "atoms": atoms, "bonds": bonds,
            "assign": weights[: len(atoms)],
        })

    with open(OUT, "w") as handle:
        json.dump(payload, handle, indent=1)
    print(f"wrote {OUT} (total params {total})")


if __name__ == "__main__":
    main()
