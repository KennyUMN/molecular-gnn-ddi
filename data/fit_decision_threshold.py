"""What the fixed 0.5 decision threshold costs the reported accuracy and F1.

`src/utils.py:59` defaults to `threshold=0.5` and every production call site
takes the default: `kaggle_train.py:72`, `train.py:49`, `train.py:79`,
`train.py:101`. So every published accuracy and F1 is a 0.5 cut.

0.5 is only the right cut when a probability means what it says. Audit 7.5
measured that it does not on the entity splits — scaffold ECE 0.1537 and a
Brier score worse than a constant base-rate predictor. A miscalibrated model
pushed through a fixed cut reports a threshold artefact, not its own
separability, which is why scaffold F1 0.4408 sits so far below a scaffold
AUROC of 0.6605.

This fits the threshold where it must be fitted — on the validation split —
and applies it to test, so the resulting figure is honest rather than an
oracle. Three cuts are compared per split: the fixed 0.5, the F1-optimal cut
chosen on validation, and the test-set oracle. The gap between the validation
cut and the oracle says how transferable the choice is; the gap between 0.5 and
the validation cut says what the published numbers gave away for nothing.

AUROC never appears in the comparison because it is threshold-free and cannot
move. Writes runs_kaggle/decision_threshold.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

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
FIXED_THRESHOLD = 0.5
# 0.01 steps: finer than the probability resolution the bands use, and coarse
# enough that the chosen cut is not fitted to single validation pairs.
GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
BATCH_SIZE = 64
OUTPUT = ROOT / "runs_kaggle" / "decision_threshold.json"


def _probabilities(model, frame):
    loader = make_loader(frame, {}, BATCH_SIZE, False, 0)
    probs, labels = [], []
    with torch.no_grad():
        for batch in loader:
            d1, d2, y = to_device(batch, "cpu")
            probs.append(model(d1, d2)["prob"].numpy().ravel())
            labels.append(y.numpy().ravel())
    return np.concatenate(labels), np.concatenate(probs)


def _best_threshold(y, p):
    """The grid cut with the highest F1, ties broken toward 0.5."""
    scores = [(f1_score(y, (p >= t).astype(int), zero_division=0), -abs(t - 0.5), t)
              for t in GRID]
    best = max(scores)
    return float(best[2]), float(best[0])


def _at(y, p, threshold):
    binary = (p >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, binary)),
        "f1": float(f1_score(y, binary, zero_division=0)),
        "predicted_positive_rate": float(binary.mean()),
    }


def main():
    report = {
        "why": (
            "every published accuracy and F1 is a fixed 0.5 cut on a model "
            "audit 7.5 measured as miscalibrated on the entity splits"
        ),
        "fixed_threshold": FIXED_THRESHOLD,
        "threshold_grid": [float(GRID[0]), float(GRID[-1]), 0.01],
        "splits": {},
    }
    for split, checkpoint in CHECKPOINTS.items():
        path = ROOT / checkpoint
        if not path.exists():
            report["splits"][split] = {"error": f"missing checkpoint {checkpoint}"}
            continue
        model = load_trained_model(str(path))
        model.eval()

        frame = pd.read_csv(ROOT / "data" / "tdc_drugbank_ddi.csv")
        _, val, test = split_dataset(frame, split)
        y_val, p_val = _probabilities(model, val)
        y_test, p_test = _probabilities(model, test)

        val_cut, val_f1 = _best_threshold(y_val, p_val)
        oracle_cut, _ = _best_threshold(y_test, p_test)

        fixed = _at(y_test, p_test, FIXED_THRESHOLD)
        tuned = _at(y_test, p_test, val_cut)
        oracle = _at(y_test, p_test, oracle_cut)
        report["splits"][split] = {
            "checkpoint": checkpoint,
            "n_val": int(len(y_val)),
            "n_test": int(len(y_test)),
            "test_auroc": float(roc_auc_score(y_test, p_test)),
            "positive_rate_test": float(y_test.mean()),
            # Entity splits partition drugs, so val and test can carry very
            # different base rates; that difference, not a bad cut, is why the
            # validation F1 below sits far from the test F1 at the same cut.
            "positive_rate_val": float(y_val.mean()),
            "fixed_half": fixed,
            "validation_tuned": tuned,
            "test_oracle": oracle,
            "validation_f1_at_its_own_cut": val_f1,
            "f1_gain_from_tuning": float(tuned["f1"] - fixed["f1"]),
            "accuracy_gain_from_tuning": float(
                tuned["accuracy"] - fixed["accuracy"]
            ),
            "f1_left_on_the_table_by_the_oracle": float(
                oracle["f1"] - tuned["f1"]
            ),
        }
        print(json.dumps({split: report["splits"][split]}, indent=2))

    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
