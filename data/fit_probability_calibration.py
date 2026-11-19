"""Fit a calibrator on the VALIDATION split and measure it on test.

AUDIT_REPORT.md section 7.2 measured that the band thresholds are uncalibrated:
on scaffold the Brier score (0.2526) is worse than a constant at the base rate
(0.2427), and the "Safe" band holds a 31.8-33.1% actual positive rate on the
unseen-drug splits. That section fitted isotonic regression IN-SAMPLE, which
proves only that the miscalibration is fixable in principle, not that it is
fixable in deployment.

This script closes priority item 13 honestly: fit on validation, apply to test,
and report the out-of-sample gain. Isotonic and Platt (sigmoid) are both fitted
so the cheaper, lower-variance option can be chosen on evidence.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path("/Users/kennyvws/projects/molecular-gnn-ddi")
sys.path.insert(0, str(ROOT))

from kaggle_train import make_loader, to_device          # noqa: E402
from src.dataset import split_dataset                     # noqa: E402
from src.model import MolecularGNN_DDI                    # noqa: E402
from src.utils import HIGH_LIKELIHOOD_CUT, MODERATE_LIKELIHOOD_CUT  # noqa: E402

SPLITS = ("random", "cold_start", "scaffold")
BANDS = (("Safe", 0.0, MODERATE_LIKELIHOOD_CUT),
         ("Medium", MODERATE_LIKELIHOOD_CUT, HIGH_LIKELIHOOD_CUT),
         ("High", HIGH_LIKELIHOOD_CUT, 1.0))


def expected_calibration_error(y, p, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = max_ce = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (p > low) & (p <= high) if low > 0 else (p >= low) & (p <= high)
        if not mask.any():
            continue
        gap = abs(y[mask].mean() - p[mask].mean())
        ece += mask.mean() * gap
        max_ce = max(max_ce, gap)
    return float(ece), float(max_ce)


def band_table(y, p):
    rows = {}
    for name, low, high in BANDS:
        mask = (p > low) & (p <= high) if name != "Safe" else (p <= high)
        rows[name] = {
            "share_of_test": float(mask.mean()),
            "actual_positive_rate": float(y[mask].mean()) if mask.any() else None,
            "n": int(mask.sum()),
        }
    return rows


def score(model, frame, device):
    loader = make_loader(frame, {}, 256, False, 0)
    probs, labels = [], []
    with torch.no_grad():
        for batch in loader:
            d1, d2, y = to_device(batch, device)
            probs.append(model(d1, d2)["prob"].cpu().numpy().ravel())
            labels.append(y.cpu().numpy().ravel())
    return np.concatenate(labels), np.concatenate(probs)


def summarise(y, p):
    ece, max_ce = expected_calibration_error(y, p)
    base_rate = float(y.mean())
    return {
        "auroc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "brier_of_constant_base_rate": float(
            brier_score_loss(y, np.full_like(p, base_rate))),
        "ece_10bin": ece,
        "max_calibration_error": max_ce,
        "bands": band_table(y, p),
    }


def main():
    device = torch.device("cpu")
    frame = pd.read_csv(ROOT / "data" / "tdc_drugbank_ddi.csv")
    report = {
        "_why": (
            "Section 7.2 fitted isotonic in-sample, which only shows the "
            "miscalibration is fixable in principle. Here the calibrator is fitted "
            "on the validation split and measured on test, which is what "
            "deployment can actually do."
        ),
        "splits": {},
    }

    for split in SPLITS:
        checkpoint = ROOT / "runs_kaggle" / split / "best_model.pt"
        if not checkpoint.exists():
            print("skip", split, "- no checkpoint")
            continue
        summary = json.loads((ROOT / "runs_kaggle" / split / "summary.json")
                             .read_text())
        model = MolecularGNN_DDI(in_atom_features=24,
                                 hidden_dim=summary.get("hidden_dim", 64))
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        model.eval().to(device)

        _, val_df, test_df = split_dataset(frame, split)
        y_val, p_val = score(model, val_df, device)
        y_test, p_test = score(model, test_df, device)
        print(f"{split}: val n={len(y_val)} test n={len(y_test)}")

        isotonic = IsotonicRegression(out_of_bounds="clip").fit(p_val, y_val)
        platt = LogisticRegression(C=1e6).fit(p_val.reshape(-1, 1), y_val)

        report["splits"][split] = {
            "n_val": int(len(y_val)),
            "n_test": int(len(y_test)),
            "raw": summarise(y_test, p_test),
            "isotonic_fitted_on_val": summarise(
                y_test, isotonic.predict(p_test)),
            "platt_fitted_on_val": summarise(
                y_test, platt.predict_proba(p_test.reshape(-1, 1))[:, 1]),
            # Platt is two numbers, so deployment can apply it without
            # shipping a pickled estimator: p_cal = sigmoid(a * p + b).
            "platt_coefficients": {
                "a": float(platt.coef_.ravel()[0]),
                "b": float(platt.intercept_.ravel()[0]),
            },
            # Isotonic is a step function; store its knots for the same reason.
            "isotonic_knots": {
                "x": [float(v) for v in isotonic.X_thresholds_],
                "y": [float(v) for v in isotonic.y_thresholds_],
            },
        }

    out = ROOT / "runs_kaggle" / "calibration_from_validation.json"
    out.write_text(json.dumps(report, indent=2))
    print("WROTE", out)
    for split, data in report["splits"].items():
        print(f"\n== {split}")
        for variant in ("raw", "isotonic_fitted_on_val", "platt_fitted_on_val"):
            metrics = data[variant]
            safe = metrics["bands"]["Safe"]
            print(f"  {variant:24s} brier {metrics['brier']:.4f} "
                  f"ece {metrics['ece_10bin']:.4f} "
                  f"maxCE {metrics['max_calibration_error']:.4f} "
                  f"auroc {metrics['auroc']:.4f} "
                  f"Safe pos-rate {safe['actual_positive_rate']:.4f} "
                  f"({safe['share_of_test']:.1%} of test)")


if __name__ == "__main__":
    main()
