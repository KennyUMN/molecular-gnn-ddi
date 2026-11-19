"""Score every `<split>_s<seed>/best_model.pt` under a sweep directory.

`kaggle_train.py` writes test metrics into each run's `summary.json` but not the
per-row probabilities, and the probabilities are what the follow-up questions
need: error correlation against the fingerprint baseline, an ensemble over seeds,
a calibrator fitted per seed. This walks a sweep directory, re-scores each run on
its own split, and drops `test_predictions.npz` beside the checkpoint.

`evaluate_checkpoints.py` stays the single source of the published calibration
table for the three original runs; this is its seed-sweep sibling and shares its
metric code so the two cannot drift.

    .venv/bin/python tools/score_seed_runs.py runs2 --data data/tdc_drugbank_ddi.csv
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluate_checkpoints import score  # noqa: E402
from kaggle_train import make_loader, to_device  # noqa: E402
from src.dataset import smiles_to_graph, split_dataset  # noqa: E402
from src.model import MolecularGNN_DDI  # noqa: E402

RUN_DIR = re.compile(r"^(?P<split>random|cold_start|scaffold)_s(?P<seed>\d+)$")


def graph_cache(df):
    cache = {}
    for smiles in pd.unique(pd.concat([df.drug1_smiles, df.drug2_smiles])):
        try:
            cache[smiles] = smiles_to_graph(smiles)
        except ValueError:
            pass  # unparsable rows are dropped by split_dataset, never faked
    return cache


def score_run(run_dir, test_df, cache, hidden_dim, device):
    model = MolecularGNN_DDI(in_atom_features=24, hidden_dim=hidden_dim)
    model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location="cpu"))
    model.to(device).eval()
    labels, probs = [], []
    with torch.no_grad():
        for batch in make_loader(test_df, cache, 512, False, 0):
            d1, d2, y = to_device(batch, device)
            probs.append(model(d1, d2)["prob"].float().cpu().numpy())
            labels.append(y.cpu().numpy())
    y, p = np.concatenate(labels), np.concatenate(probs)
    np.savez_compressed(run_dir / "test_predictions.npz", y=y, p=p)
    return y, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="directory holding <split>_s<seed>/ run folders")
    ap.add_argument("--data", default="data/tdc_drugbank_ddi.csv")
    ap.add_argument("--out", default=None,
                    help="index JSON (default: <root>/seed_predictions.json)")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    root = Path(a.root)
    runs = []
    for path in sorted(root.iterdir()):
        match = RUN_DIR.match(path.name)
        if match and (path / "best_model.pt").is_file():
            runs.append((match["split"], int(match["seed"]), path))
    if not runs:
        raise SystemExit(f"no <split>_s<seed>/best_model.pt under {root}")

    df = pd.read_csv(a.data)
    cache = graph_cache(df)
    device = torch.device(a.device)
    splits = {}
    index = {}
    for split, seed, path in runs:
        if split not in splits:
            splits[split] = split_dataset(df, split, require_holdout=True)[2]
        summary = json.loads((path / "summary.json").read_text())
        y, p = score_run(path, splits[split], cache, summary["hidden_dim"], device)
        metrics = {k: (v if k == "n" else round(float(v), 4))
                   for k, v in score(y, p).items()}
        metrics["summary_json_auroc"] = round(summary["test"]["auroc"], 4)
        index.setdefault(split, {})[str(seed)] = metrics
        print(f"{split} s{seed}: {metrics}", flush=True)

    out = Path(a.out) if a.out else root / "seed_predictions.json"
    out.write_text(json.dumps(index, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
