"""Re-score the saved Kaggle checkpoints on their test splits.

Writes runs_kaggle/eval_metrics.json (AUROC, Brier, RSE, R^2, MAE, ECE per split)
and runs_kaggle/<split>/test_predictions.npz (labels + probabilities, for ROC/PR/
reliability plots). Every calibration number in the docs must come from here.

    .venv/bin/python evaluate_checkpoints.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             mean_absolute_error, roc_auc_score)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kaggle_train import make_loader, to_device
from src.dataset import smiles_to_graph, split_dataset
from src.model import MolecularGNN_DDI

ROOT = os.path.dirname(os.path.abspath(__file__))
SPLITS = ["random", "cold_start", "scaffold"]


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def score(y, p):
    brier = brier_score_loss(y, p)
    var = float(np.var(y))
    return {"n": int(len(y)), "auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
            "f1": f1_score(y, p >= 0.5), "brier": brier, "rse": brier / var,
            "r2": 1 - brier / var, "mae": mean_absolute_error(y, p), "ece_10bin": ece(y, p)}


def main():
    df = pd.read_csv(os.path.join(ROOT, "data/tdc_drugbank_ddi.csv"))
    cache = {}
    for s in pd.unique(pd.concat([df.drug1_smiles, df.drug2_smiles])):
        try:
            cache[s] = smiles_to_graph(s)
        except ValueError:
            pass
    out = {}
    for split in SPLITS:
        summ = json.load(open(os.path.join(ROOT, "runs_kaggle", split, "summary.json")))
        _, _, test_df = split_dataset(df, split, require_holdout=True)
        model = MolecularGNN_DDI(in_atom_features=24, hidden_dim=summ["hidden_dim"])
        model.load_state_dict(torch.load(os.path.join(ROOT, "runs_kaggle", split, "best_model.pt"),
                                         map_location="cpu"))
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for batch in make_loader(test_df, cache, 512, False, 0):
                d1, d2, y = to_device(batch, torch.device("cpu"))
                ps.append(model(d1, d2)["prob"].float().numpy())
                ys.append(y.numpy())
        y, p = np.concatenate(ys), np.concatenate(ps)
        np.savez_compressed(os.path.join(ROOT, "runs_kaggle", split, "test_predictions.npz"), y=y, p=p)
        m = {k: round(float(v), 4) if k != "n" else v for k, v in score(y, p).items()}
        m["summary_json_auroc"] = round(summ["test"]["auroc"], 4)
        out[split] = m
        print(split, m, flush=True)
    json.dump(out, open(os.path.join(ROOT, "runs_kaggle", "eval_metrics.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
