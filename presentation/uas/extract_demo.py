"""Bake model-derived data for the UAS deck into demo_data.json.

Runs the cold-start checkpoint on the Warfarin + Aspirin holdout pair and stores
RDKit 2D coordinates, soft-group assignments, cross-attention weights and
per-block parameter counts, so the HTML deck needs no Python at show time.

It also bakes a full forward trace — atom features, the 24->64 projection,
per-layer GATv2 attention and embeddings, pooled tokens, the fused vector and
every classifier activation — for the end-to-end walkthrough slide. Every
intermediate is checked against the model's own forward pass before it is
written: a figure captioned "bobot nyata" must not show re-derived numbers that
drifted from what the model actually computed.

Run: .venv/bin/python presentation/uas/extract_demo.py
"""
import json
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from rdkit import Chem  # noqa: E402
from rdkit.Chem import AllChem  # noqa: E402

from src.dataset import (  # noqa: E402
    ATOM_LIST, HYBRIDIZATION_LIST, collate_ddi_batch, smiles_to_graph,
)
from src.export_onnx import load_trained_model  # noqa: E402

CHECKPOINT = os.path.join(ROOT, "runs_kaggle/cold_start/best_model.pt")
DRUG_DB = os.path.join(ROOT, "data/drugs_database.json")
OUT = os.path.join(os.path.dirname(__file__), "demo_data.json")
PAIR = ("Warfarin", "Aspirin")

# The 24 atom features, in the order src/dataset.py builds them.
FEATURE_LABELS = (
    [f"el {s}" for s in ATOM_LIST]
    + [f"hyb {s}" for s in HYBRIDIZATION_LIST]
    + ["derajat/6", "muatan", "aromatik", "H/4"]
)
FEATURE_GROUPS = [
    ["Elemen (one-hot)", len(ATOM_LIST)],
    ["Hibridisasi (one-hot)", len(HYBRIDIZATION_LIST)],
    ["Lain-lain", 4],
]


def r(values, nd=2):
    """Round a nested list of floats; <= 3 decimals keeps retracted numbers
    (all quoted to four) from appearing by accident in the shipped HTML."""
    if isinstance(values, (list, tuple)):
        return [r(v, nd) for v in values]
    return round(float(values), nd)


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


def edge_attention(layer, h, edge_index):
    """Per-edge attention of one GATv2Layer, recomputed from its own weights.

    The layer returns only aggregated node vectors, so the walkthrough needs the
    attention recomputed. Returns norm_alpha [E, heads] and the node output
    rebuilt from it, so the caller can assert the recomputation is exact.
    """
    n = h.size(0)
    heads, head_dim = layer.heads, layer.head_dim
    h_src = layer.lin_src(h).view(n, heads, head_dim)
    h_dst = layer.lin_dst(h).view(n, heads, head_dim)
    src_nodes, dst_nodes = edge_index[0], edge_index[1]

    pre_act = h_src[src_nodes] + h_dst[dst_nodes]
    alpha = torch.clamp((layer.leaky_relu(pre_act) * layer.att).sum(dim=-1), -10.0, 10.0)
    exp_alpha = torch.exp(alpha)
    denom_idx = dst_nodes.unsqueeze(1).expand(-1, heads)
    denom = torch.zeros(n, heads).scatter_reduce(
        0, denom_idx, exp_alpha, reduce="sum", include_self=True) + 1e-9
    norm_alpha = exp_alpha / denom[dst_nodes]

    msg = h_src[src_nodes] * norm_alpha.unsqueeze(-1)
    msg_idx = dst_nodes.view(-1, 1, 1).expand(-1, heads, head_dim)
    out = torch.zeros(n, heads, head_dim).scatter_reduce(
        0, msg_idx, msg, reduce="sum", include_self=True)
    in_degree = torch.zeros(n).index_add(
        0, dst_nodes, torch.ones(dst_nodes.size(0)))
    isolated = (in_degree == 0).to(out.dtype).unsqueeze(-1)
    rebuilt = out.view(n, layer.out_dim) + h_src.view(n, layer.out_dim) * isolated
    return norm_alpha, rebuilt


def trace_molecule(model, graph):
    """Replay encode_molecular_graph step by step, keeping every intermediate."""
    x, edge_index = graph["x"], graph["edge_index"]
    h = model.atom_proj(x)
    rec = {"proj": h.clone(), "emb": [], "att": []}
    for layer, norm in zip(model.gnn_layers, model.layer_norms):
        norm_alpha, rebuilt = edge_attention(layer, h, edge_index)
        direct = layer(h, edge_index, None)
        assert torch.allclose(rebuilt, direct, atol=1e-5), (
            "recomputed GATv2 attention does not reproduce the layer output"
        )
        h = F.leaky_relu(norm(direct + h), 0.2)
        rec["emb"].append(h.clone())
        rec["att"].append(norm_alpha.mean(dim=1))
    return rec, h


def classifier_trace(model, fused):
    """Run the classifier submodule by submodule, keeping each activation."""
    seq = model.classifier
    hidden = F.leaky_relu(seq[1](seq[0](fused)), 0.2)   # Linear -> LayerNorm -> act
    hidden2 = F.leaky_relu(seq[4](seq[3](hidden)), 0.2)  # Dropout is identity in eval
    logit = seq[6](hidden2)
    return hidden, hidden2, logit


def main():
    with open(DRUG_DB) as handle:
        drugs = json.load(handle)
    smiles = [drugs[name] for name in PAIR]

    model = load_trained_model(CHECKPOINT)
    model.eval()  # dropout sits inside the attention; the trace must be deterministic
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

        # ---- end-to-end trace, checked against the forward pass above -------
        traces, encoded = [], []
        for key, reference in (("d1", out["h1"]), ("d2", out["h2"])):
            rec, h = trace_molecule(model, batch[key])
            assert torch.allclose(h, reference, atol=1e-5), (
                f"replayed encoder output for {key} differs from model forward"
            )
            traces.append(rec)
            encoded.append(h)

        tokens_1, re_assign_1 = model.substructure_pooler(
            encoded[0], batch["d1"]["batch"], 1)
        tokens_2, re_assign_2 = model.substructure_pooler(
            encoded[1], batch["d2"]["batch"], 1)
        assert torch.allclose(re_assign_1, assign_1, atol=1e-6)
        assert torch.allclose(re_assign_2, assign_2, atol=1e-6)

        att_1, att_2, w_ab, w_ba = model.cross_attention(tokens_1, tokens_2)
        assert torch.allclose(w_ab, cross_weights, atol=1e-6)

        flat_1, flat_2 = att_1.reshape(1, -1), att_2.reshape(1, -1)
        fused = torch.cat([flat_1 * flat_2, torch.abs(flat_1 - flat_2)], dim=-1)
        hidden, hidden2, logit = classifier_trace(model, fused)
        assert torch.allclose(logit.squeeze(-1), logits, atol=1e-5), (
            "stage-by-stage classifier does not reproduce the model logit"
        )

    payload = {
        "checkpoint": "runs_kaggle/cold_start/best_model.pt",
        "pair": list(PAIR),
        "smiles": smiles,
        "prob": round(float(prob.reshape(-1)[0]), 3),
        "logit": round(float(logits.reshape(-1)[0]), 3),
        "params": {"blocks": blocks, "total": total},
        "cross": r(cross_weights[0].tolist(), 3) if cross_weights is not None else None,
        "molecules": [],
    }
    for name, smi, assign in zip(PAIR, smiles, (assign_1, assign_2)):
        atoms, bonds = molecule_layout(smi)
        weights = r(assign.tolist(), 3)
        payload["molecules"].append({
            "name": name, "smiles": smi, "atoms": atoms, "bonds": bonds,
            "assign": weights[: len(atoms)],
        })

    # Coordinates come from a second RDKit parse, so per-atom tensors would land
    # on the wrong atom if the two orders ever diverged.
    for mol, graph in zip(payload["molecules"], graphs):
        x = graph["x"]
        assert x.size(0) == len(mol["atoms"]), "atom count mismatch"
        for i, atom in enumerate(mol["atoms"]):
            one_hot = int(torch.argmax(x[i, :len(ATOM_LIST)]).item())
            expected = ATOM_LIST.index(atom["el"]) if atom["el"] in ATOM_LIST else len(ATOM_LIST) - 1
            assert one_hot == expected, (
                f"feature row {i} is {ATOM_LIST[one_hot]} but the drawn atom is {atom['el']}"
            )

    payload["trace"] = {
        "feat_labels": FEATURE_LABELS,
        "feat_groups": FEATURE_GROUPS,
        "mols": [
            {
                "x": r(graph["x"].tolist(), 2),
                "proj": r(rec["proj"].tolist(), 2),
                "emb": [r(e.tolist(), 2) for e in rec["emb"]],
                "edges": [[int(s), int(d)] for s, d in zip(*graph["edge_index"].tolist())],
                "att": [r(a.tolist(), 3) for a in rec["att"]],
                "tokens": r(tok[0].tolist(), 2),
            }
            for graph, rec, tok in zip(graphs, traces, (tokens_1, tokens_2))
        ],
        "cross_ab": r(w_ab[0].tolist(), 3),
        "cross_ba": r(w_ba[0].tolist(), 3),
        "fusion": r(fused[0].tolist(), 2),
        "h128": r(hidden[0].tolist(), 2),
        "h64": r(hidden2[0].tolist(), 2),
    }

    with open(OUT, "w") as handle:
        json.dump(payload, handle, indent=1)
    size = os.path.getsize(OUT) / 1024
    print(f"wrote {OUT} (total params {total}, {size:.0f} KiB)")


if __name__ == "__main__":
    main()
