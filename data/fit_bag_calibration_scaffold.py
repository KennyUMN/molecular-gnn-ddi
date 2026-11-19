"""Fit the calibrator on the probabilities the API actually serves.

Audit 7.6 wired the Platt calibrator of 7.5 into `api/app.py`, with the split
chosen by the regime detector of 8.5. That left a mismatch worth measuring:
8.6 serves a pair containing an unseen drug with the 3-seed cold-start *bag*,
but 7.5 fitted its cold-start coefficients on the seed-42 checkpoint alone.

Averaging three seeds pulls probabilities toward the middle -- the mean of
three disagreeing models is less extreme than any of them. A calibrator fitted
on a single seed's sharper distribution is therefore the wrong map for the
bag's flatter one, and serving it would hand the client a number labelled
"calibrated" that was calibrated against something else.

This script fits and measures both, so the API can serve whichever one it
actually computes. It writes runs_kaggle/calibration_bag3_scaffold.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kaggle_train import make_loader, to_device  # noqa: E402
from src.dataset import split_dataset  # noqa: E402
from src.model import MolecularGNN_DDI  # noqa: E402
from data.fit_probability_calibration import summarise  # noqa: E402

# The same three checkpoints api/app.py loads as COLD_START_ENSEMBLE_PATHS.
MEMBER_PATHS = (
    ROOT / "runs_kaggle" / "scaffold" / "best_model.pt",
    ROOT / "runs_kaggle" / "robustness" / "scaffold_s43" / "best_model.pt",
    ROOT / "runs_kaggle" / "robustness" / "scaffold_s44" / "best_model.pt",
)
HIDDEN_DIM = 64


def load_member(path, device):
    model = MolecularGNN_DDI(in_atom_features=24, hidden_dim=HIDDEN_DIM)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.eval().to(device)


def score_members(models, frame, device):
    """Return (labels, per_member_probs) with one row per member."""
    loader = make_loader(frame, {}, 256, False, 0)
    labels, columns = [], [[] for _ in models]
    with torch.no_grad():
        for batch in loader:
            d1, d2, y = to_device(batch, device)
            labels.append(y.cpu().numpy().ravel())
            for index, model in enumerate(models):
                columns[index].append(
                    model(d1, d2)["prob"].cpu().numpy().ravel())
    return (np.concatenate(labels),
            np.vstack([np.concatenate(column) for column in columns]))


def main():
    device = torch.device("cpu")
    missing = [str(path) for path in MEMBER_PATHS if not path.exists()]
    if missing:
        raise SystemExit("missing checkpoints: " + ", ".join(missing))

    models = [load_member(path, device) for path in MEMBER_PATHS]
    frame = pd.read_csv(ROOT / "data" / "tdc_drugbank_ddi.csv")
    _, val_df, test_df = split_dataset(frame, "scaffold")

    y_val, members_val = score_members(models, val_df, device)
    y_test, members_test = score_members(models, test_df, device)
    print(f"scaffold: val n={len(y_val)} test n={len(y_test)}")

    p_val, p_test = members_val.mean(axis=0), members_test.mean(axis=0)
    seed42_val, seed42_test = members_val[0], members_test[0]

    isotonic = IsotonicRegression(out_of_bounds="clip").fit(p_val, y_val)
    platt = LogisticRegression(C=1e6).fit(p_val.reshape(-1, 1), y_val)
    # The seed-42 calibrator of 7.5, re-fitted here so the comparison uses one
    # code path and the mismatch is measured rather than argued.
    platt_seed42 = LogisticRegression(C=1e6).fit(
        seed42_val.reshape(-1, 1), y_val)

    a42 = float(platt_seed42.coef_.ravel()[0])
    b42 = float(platt_seed42.intercept_.ravel()[0])
    mismatched = 1.0 / (1.0 + np.exp(-(a42 * p_test + b42)))

    report = {
        "_why": (
            "Section 8.6 serves pairs containing an unseen drug with the "
            "3-seed cold-start bag, but section 7.5 fitted its cold-start "
            "calibrator on seed 42 alone. Averaging seeds shrinks the "
            "probability spread, so the single-seed map is the wrong one for "
            "the bag. Both are fitted on validation and measured on test."
        ),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "members": [str(path.relative_to(ROOT)) for path in MEMBER_PATHS],
        "member_test_std_mean": float(members_test.std(axis=0).mean()),
        "bag_raw": summarise(y_test, p_test),
        "bag_isotonic_fitted_on_val": summarise(
            y_test, isotonic.predict(p_test)),
        "bag_platt_fitted_on_val": summarise(
            y_test, platt.predict_proba(p_test.reshape(-1, 1))[:, 1]),
        "bag_under_seed42_calibrator": summarise(y_test, mismatched),
        "seed42_raw": summarise(y_test, seed42_test),
        "platt_coefficients": {
            "a": float(platt.coef_.ravel()[0]),
            "b": float(platt.intercept_.ravel()[0]),
        },
        "seed42_platt_coefficients": {"a": a42, "b": b42},
        "isotonic_knots": {
            "x": [float(v) for v in isotonic.X_thresholds_],
            "y": [float(v) for v in isotonic.y_thresholds_],
        },
    }

    out = ROOT / "runs_kaggle" / "calibration_bag3_scaffold.json"
    out.write_text(json.dumps(report, indent=2))
    print("WROTE", out)
    for key in ("seed42_raw", "bag_raw", "bag_under_seed42_calibrator",
                "bag_platt_fitted_on_val", "bag_isotonic_fitted_on_val"):
        metrics = report[key]
        print(f"  {key:30s} brier {metrics['brier']:.4f} "
              f"ece {metrics['ece_10bin']:.4f} "
              f"maxCE {metrics['max_calibration_error']:.4f} "
              f"auroc {metrics['auroc']:.4f}")


if __name__ == "__main__":
    main()
