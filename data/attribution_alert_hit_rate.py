"""Quantify the claim that gradient attribution agrees with the CYP450 SMARTS panel.

The manuscript states attribution is "validated against a SMARTS panel of CYP450
inhibitor motifs", but the per-atom alert hit rate was never computed, so the
agreement was only ever shown anecdotally on two clinical pairs.

This script computes, over a test split, the share of top-k attributed atoms that
fall inside a CYP motif match, and compares it with the chance rate for that same
molecule (motif atoms / heavy atoms). Without the chance baseline a high hit rate
is meaningless: a motif covering 60% of a molecule's atoms is hit 60% of the time
by random ranking.

Writes data/attribution_alert_stats.json.

    .venv/bin/python data/attribution_alert_hit_rate.py --limit 400 --positives_only
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from src.dataset import collate_ddi_batch, smiles_to_graph, split_dataset  # noqa: E402
from src.explain import explain_ddi_interaction, match_cyp_substructures  # noqa: E402
from src.model import MolecularGNN_DDI  # noqa: E402
from src.utils import set_seed  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def molecule_hit_rate(smiles, saliency, top_k):
    """(hit rate of top-k attributed atoms, chance rate) for one molecule.

    Returns (None, None) when the molecule has no CYP motif, or has too few
    atoms for a top-k ranking to mean anything.
    """
    alert_atoms = set(match_cyp_substructures(smiles)["atom_indices"])
    n_atoms = len(saliency)
    if not alert_atoms or n_atoms <= top_k:
        return None, None
    ranked = np.argsort(saliency)[::-1][:top_k]
    hit = sum(1 for idx in ranked if int(idx) in alert_atoms) / top_k
    chance = len(alert_atoms) / n_atoms
    return hit, chance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "tdc_drugbank_ddi.csv"))
    ap.add_argument("--split", default="all",
                    choices=("all", "random", "cold_start", "scaffold"))
    ap.add_argument("--checkpoint", default=None, help="default: runs_kaggle/<split>/best_model.pt")
    ap.add_argument("--limit", type=int, default=400, help="test pairs to attribute")
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--positives_only", action="store_true",
                    help="attribute only truly interacting pairs")
    ap.add_argument("--out", default=os.path.join(HERE, "attribution_alert_stats.json"))
    a = ap.parse_args()

    root = os.path.dirname(HERE)
    df = pd.read_csv(a.data)
    splits = ("random", "cold_start", "scaffold") if a.split == "all" else (a.split,)
    results = {s: score_split(a, root, df, s) for s in splits}
    json.dump(results, open(a.out, "w"), indent=2)
    print(json.dumps(results, indent=1))


def score_split(a, root, df, split_type):
    set_seed(42)
    ckpt_path = a.checkpoint or os.path.join(root, "runs_kaggle", split_type, "best_model.pt")
    model = MolecularGNN_DDI()
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()

    _, _, test_df = split_dataset(df, split_type=split_type)
    if a.positives_only:
        test_df = test_df[test_df.interaction == 1]
    sample = test_df.head(a.limit)

    hits, chances, skipped = [], [], 0
    for row in sample.itertuples(index=False):
        graphs = {}
        for key, smiles in (("d1", row.drug1_smiles), ("d2", row.drug2_smiles)):
            g = smiles_to_graph(smiles)
            if g is None or g["x"].shape[0] == 0:
                graphs = None
                break
            graphs[key] = g
        if graphs is None:
            skipped += 1
            continue
        batch = collate_ddi_batch([{
            "d1_name": row.drug1_name, "d2_name": row.drug2_name,
            "d1_graph": graphs["d1"], "d2_graph": graphs["d2"],
            "label": torch.tensor(float(row.interaction)),
        }])
        attribution = explain_ddi_interaction(model, batch["d1"], batch["d2"], top_k=a.top_k)
        for smiles, key in ((row.drug1_smiles, "drug1_atom_importance"),
                            (row.drug2_smiles, "drug2_atom_importance")):
            hit, chance = molecule_hit_rate(smiles, np.asarray(attribution[key]), a.top_k)
            if hit is None:
                skipped += 1
                continue
            hits.append(hit)
            chances.append(chance)

    hits_arr, chances_arr = np.asarray(hits), np.asarray(chances)
    lift = hits_arr - chances_arr
    # Paired sign test: does attribution beat its own per-molecule chance rate?
    better = int((lift > 0).sum())
    worse = int((lift < 0).sum())
    stats = {
        "split": split_type,
        "checkpoint": os.path.relpath(ckpt_path, root),
        "top_k": a.top_k,
        "positives_only": bool(a.positives_only),
        "molecules_scored": int(len(hits_arr)),
        "molecules_skipped_no_motif_or_too_small": skipped,
        "mean_alert_hit_rate": round(float(hits_arr.mean()), 4),
        "mean_chance_hit_rate": round(float(chances_arr.mean()), 4),
        "mean_lift_over_chance": round(float(lift.mean()), 4),
        "molecules_above_chance": better,
        "molecules_below_chance": worse,
        "molecules_at_chance": int(len(lift) - better - worse),
    }
    return stats


if __name__ == "__main__":
    main()
