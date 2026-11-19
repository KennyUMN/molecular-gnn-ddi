"""Why the useful cut sits near 0.17 instead of 0.5 on the entity splits.

Audit 8.11 measured that the F1-optimal cut is 0.16 on cold-start and 0.18 on
scaffold: the model's probabilities are far too low for the labels it faces.
This probes which of the two possible causes it is.

Either the LABELS shift (the test set simply holds fewer positives than the
model was trained to expect, in which case the low cut is correcting an honest
prior) or the SCORES shift (the model pushes structurally unfamiliar molecules
toward the negative class regardless of their labels, in which case the low cut
is compensating for a learned bias and the gap is a model defect, not a
distribution fact).

The two are separable. If labels shift, the mean predicted probability tracks
the base rate of each set. If scores shift, the mean prediction collapses on
test while the base rate does not follow.

Writes runs_kaggle/probability_shift.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kaggle_train import make_loader, to_device  # noqa: E402
from src.dataset import split_dataset  # noqa: E402
from src.export_onnx import load_trained_model  # noqa: E402

CHECKPOINTS = {
    "random": "runs_kaggle/random/best_model.pt",
    "cold_start": "runs_kaggle/cold_start/best_model.pt",
    "scaffold": "runs_kaggle/scaffold/best_model.pt",
}
BATCH_SIZE = 64
# Train sets run to 306k pairs; a 20k sample pins the mean to ~0.003 and the
# whole point here is the mean, not a tail statistic.
TRAIN_SAMPLE = 20000
SAMPLE_SEED = 42
OUTPUT = ROOT / "runs_kaggle" / "probability_shift.json"


def _summary(model, frame, label):
    loader = make_loader(frame, {}, BATCH_SIZE, False, 0)
    probs, labels = [], []
    with torch.no_grad():
        for batch in loader:
            d1, d2, y = to_device(batch, "cpu")
            probs.append(model(d1, d2)["prob"].numpy().ravel())
            labels.append(y.numpy().ravel())
    p = np.concatenate(probs)
    y = np.concatenate(labels)
    return {
        "set": label,
        "n": int(len(y)),
        "base_rate": float(y.mean()),
        "mean_probability": float(p.mean()),
        "median_probability": float(np.median(p)),
        # Signed: positive means the model predicts more positives than exist.
        "mean_probability_minus_base_rate": float(p.mean() - y.mean()),
        "mean_probability_on_positives": float(p[y == 1].mean()),
        "mean_probability_on_negatives": float(p[y == 0].mean()),
    }


def main():
    report = {
        "why": (
            "audit 8.11 found the F1-optimal cut at 0.16/0.18 on the entity "
            "splits; this separates a label shift from a score shift"
        ),
        "splits": {},
    }
    frame = pd.read_csv(ROOT / "data" / "tdc_drugbank_ddi.csv")
    for split, checkpoint in CHECKPOINTS.items():
        path = ROOT / checkpoint
        if not path.exists():
            report["splits"][split] = {"error": f"missing {checkpoint}"}
            continue
        model = load_trained_model(str(path))
        model.eval()
        train, val, test = split_dataset(frame, split)
        train_sample = train.sample(
            n=min(TRAIN_SAMPLE, len(train)), random_state=SAMPLE_SEED
        )
        sets = {
            "train": _summary(model, train_sample, "train (sampled)"),
            "val": _summary(model, val, "val"),
            "test": _summary(model, test, "test"),
        }
        drift = (
            sets["test"]["mean_probability"] - sets["train"]["mean_probability"]
        )
        label_drift = sets["test"]["base_rate"] - sets["train"]["base_rate"]
        sets["score_drift_train_to_test"] = float(drift)
        sets["label_drift_train_to_test"] = float(label_drift)
        sets["verdict"] = (
            "score shift dominates"
            if abs(drift) > abs(label_drift) + 0.05
            else "label shift explains it"
        )
        report["splits"][split] = sets
        print(json.dumps({split: sets}, indent=2))

    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
