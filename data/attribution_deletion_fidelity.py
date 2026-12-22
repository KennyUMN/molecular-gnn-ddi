"""Deletion-fidelity test for the gradient attribution, independent of any SMARTS panel.

data/attribution_alert_hit_rate.py shows attribution agrees with the CYP motif
panel no better than chance. That result has two possible readings: the
attribution is uninformative, or the panel is not a valid reference. Deletion
fidelity breaks the tie because it never consults the panel.

Method: for each test pair, mask the top-k attributed atoms of one drug (zero
their feature rows and drop their edges) and record how far the interaction
probability moves. Compare against masking k random atoms and the k
lowest-attributed atoms of the same molecule. If attribution is informative,
masking the top atoms must move the prediction more than masking random ones.

Writes data/attribution_deletion_stats.json.

    .venv/bin/python data/attribution_deletion_fidelity.py --limit 200
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from rdkit import RDLogger

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from src.dataset import collate_ddi_batch, smiles_to_graph, split_dataset  # noqa: E402
from src.explain import explain_ddi_interaction  # noqa: E402
from src.model import MolecularGNN_DDI  # noqa: E402
from src.utils import set_seed  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def mask_atoms(graph, atom_indices):
    """Zero those atoms' features and remove every edge touching them."""
    masked = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in graph.items()}
    idx = torch.tensor(sorted(atom_indices), dtype=torch.long)
    masked["x"][idx] = 0.0
    edge_index = masked["edge_index"]
    if edge_index.numel():
        drop = torch.isin(edge_index[0], idx) | torch.isin(edge_index[1], idx)
        masked["edge_index"] = edge_index[:, ~drop]
        if masked.get("edge_attr") is not None and masked["edge_attr"].numel():
            masked["edge_attr"] = masked["edge_attr"][~drop]
    return masked


def probability(model, g1, g2):
    batch = collate_ddi_batch([{
        "d1_name": "a", "d2_name": "b", "d1_graph": g1, "d2_graph": g2,
        "label": torch.tensor(0.0),
    }])
    with torch.no_grad():
        return float(model(batch["d1"], batch["d2"])["prob"].item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "tdc_drugbank_ddi.csv"))
    ap.add_argument("--split", default="all",
                    choices=("all", "random", "cold_start", "scaffold"))
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--top_k", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "attribution_deletion_stats.json"))
    a = ap.parse_args()

    root = os.path.dirname(HERE)
    df = pd.read_csv(a.data)
    splits = ("random", "cold_start", "scaffold") if a.split == "all" else (a.split,)
    results = {s: score_split(a, root, df, s) for s in splits}
    json.dump(results, open(a.out, "w"), indent=2)
    print(json.dumps(results, indent=1))


def score_split(a, root, df, split_type):
    set_seed(42)
    rng = np.random.default_rng(42)
    model = MolecularGNN_DDI()
    model.load_state_dict(
        torch.load(os.path.join(root, "runs_kaggle", split_type, "best_model.pt"),
                   map_location="cpu"))
    model.eval()

    _, _, test_df = split_dataset(df, split_type=split_type)
    sample = test_df[test_df.interaction == 1].head(a.limit)

    top_drop, random_drop, bottom_drop = [], [], []
    for row in sample.itertuples(index=False):
        g1, g2 = smiles_to_graph(row.drug1_smiles), smiles_to_graph(row.drug2_smiles)
        if g1 is None or g2 is None:
            continue
        # Mask drug 1; it needs enough atoms for top-k and bottom-k to be disjoint.
        if g1["x"].shape[0] < 2 * a.top_k + 1:
            continue
        base = probability(model, g1, g2)
        batch = collate_ddi_batch([{
            "d1_name": row.drug1_name, "d2_name": row.drug2_name,
            "d1_graph": g1, "d2_graph": g2, "label": torch.tensor(float(row.interaction)),
        }])
        saliency = np.asarray(
            explain_ddi_interaction(model, batch["d1"], batch["d2"], top_k=a.top_k)
            ["drug1_atom_importance"])
        order = np.argsort(saliency)[::-1]
        n_atoms = len(saliency)
        top = order[:a.top_k].tolist()
        bottom = order[-a.top_k:].tolist()
        rand = rng.choice(n_atoms, size=a.top_k, replace=False).tolist()

        top_drop.append(abs(base - probability(model, mask_atoms(g1, top), g2)))
        random_drop.append(abs(base - probability(model, mask_atoms(g1, rand), g2)))
        bottom_drop.append(abs(base - probability(model, mask_atoms(g1, bottom), g2)))

    top_arr = np.asarray(top_drop)
    rand_arr = np.asarray(random_drop)
    bottom_arr = np.asarray(bottom_drop)
    return {
        "split": split_type,
        "top_k": a.top_k,
        "molecules_scored": int(len(top_arr)),
        "mean_abs_prob_change_top_k": round(float(top_arr.mean()), 5),
        "mean_abs_prob_change_random_k": round(float(rand_arr.mean()), 5),
        "mean_abs_prob_change_bottom_k": round(float(bottom_arr.mean()), 5),
        "top_beats_random_ratio": round(float((top_arr > rand_arr).mean()), 4),
        "top_beats_bottom_ratio": round(float((top_arr > bottom_arr).mean()), 4),
        # Each molecule contributes a matched triple, so the comparison that
        # answers "is top-k masking more disruptive" is paired, not unpaired.
        "paired_top_vs_random": paired_contrast(top_arr, rand_arr),
        "paired_top_vs_bottom": paired_contrast(top_arr, bottom_arr),
    }


def paired_contrast(a_arr, b_arr, resamples=2000, seed=42):
    """Mean paired difference with a percentile bootstrap CI and Wilcoxon P."""
    diff = a_arr - b_arr
    if diff.size == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(resamples, diff.size))
    boot = diff[idx].mean(axis=1)
    out = {
        "n": int(diff.size),
        "mean_difference": round(float(diff.mean()), 5),
        "ci95_lo": round(float(np.percentile(boot, 2.5)), 5),
        "ci95_hi": round(float(np.percentile(boot, 97.5)), 5),
        "resamples": int(resamples),
    }
    nonzero = diff[diff != 0]
    if nonzero.size:
        out["wilcoxon_p_two_sided"] = float(wilcoxon(nonzero, alternative="two-sided").pvalue)
        out["wilcoxon_n_nonzero"] = int(nonzero.size)
    return out


if __name__ == "__main__":
    main()
