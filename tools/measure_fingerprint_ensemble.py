"""Measure a GNN + ECFP4/XGBoost ensemble on one split, both sides row-aligned.

Priority item 11(ii) asks whether new-scaffold input should be served by the GNN
combined with a fingerprint model. Section 11.2 found the error correlation low
enough for that to be worth something, but the repository held only the
baseline's *metrics*, never a fitted booster, so nothing could be served.
`baseline_fingerprint.py --model_dir` now persists one per seed, and this script
measures what an ensemble of the two actually buys.

Both sides are scored in one process from one dataframe, because the two
featurizers drop unparsable rows independently: `ecfp4_matrix` drops on
`MolFromSmiles`, `DDIDataset` on `smiles_to_graph`. If those drop sets ever
diverge, averaging the two probability vectors silently pairs different pairs.
The script asserts the label vectors match element-wise and refuses to report a
number otherwise, rather than trusting that they agree.

    .venv/bin/python tools/measure_fingerprint_ensemble.py \
        --runs runs_kaggle/seeds --xgb-dir runs_kaggle/baseline_xgb \
        --splits scaffold cold_start --out runs_kaggle/fingerprint_ensemble.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluate_checkpoints import ece  # noqa: E402
from kaggle_train import make_loader, to_device  # noqa: E402
from src.dataset import ecfp4_matrix, smiles_to_graph, split_dataset  # noqa: E402
from src.model import MolecularGNN_DDI  # noqa: E402

BOOTSTRAP_RESAMPLES = 2000


def gnn_probabilities(checkpoint, test_df, cache, hidden_dim):
    model = MolecularGNN_DDI(in_atom_features=24, hidden_dim=hidden_dim)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()
    labels, probs = [], []
    with torch.no_grad():
        for batch in make_loader(test_df, cache, 512, False, 0):
            d1, d2, y = to_device(batch, torch.device("cpu"))
            probs.append(model(d1, d2)["prob"].float().numpy())
            labels.append(y.numpy())
    return np.concatenate(labels), np.concatenate(probs)


def xgb_probabilities(model_path, test_df):
    import xgboost as xgb

    clf = xgb.XGBClassifier()
    clf.load_model(str(model_path))
    x, y = ecfp4_matrix(test_df)
    return y, clf.predict_proba(x)[:, 1]


def _brier(y, p):
    return float(np.mean((p - y) ** 2))


METRICS = {"auroc": roc_auc_score, "brier": _brier, "ece_10bin": ece}


def bootstrap_difference(y, a, b, metric="auroc", seed=0):
    """Paired bootstrap of metric(a) - metric(b) over test rows.

    Resamples rows, not retrainings: this is the uncertainty of the test set,
    and it says nothing about how the comparison would move under a different
    seed. Both vectors are indexed with the same draw, so the pairing survives.

    Brier and ECE are losses, so a negative difference is the improvement; the
    caller is responsible for reading the sign the right way round.
    """
    score = METRICS[metric]
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = np.empty(BOOTSTRAP_RESAMPLES)
    for i in range(BOOTSTRAP_RESAMPLES):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            deltas[i] = np.nan
            continue
        deltas[i] = score(y[idx], a[idx]) - score(y[idx], b[idx])
    deltas = deltas[~np.isnan(deltas)]
    return {
        "mean": round(float(deltas.mean()), 4),
        "ci95_low": round(float(np.percentile(deltas, 2.5)), 4),
        "ci95_high": round(float(np.percentile(deltas, 97.5)), 4),
        "excludes_zero": bool(np.percentile(deltas, 2.5) > 0
                              or np.percentile(deltas, 97.5) < 0),
        "resamples": int(len(deltas)),
        "metric": metric,
        "lower_is_better": metric in ("brier", "ece_10bin"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tdc_drugbank_ddi.csv")
    ap.add_argument("--runs", default="runs_kaggle/seeds")
    ap.add_argument("--xgb-dir", default="runs_kaggle/baseline_xgb")
    ap.add_argument("--splits", nargs="*", default=["scaffold", "cold_start"])
    ap.add_argument("--out", default="runs_kaggle/fingerprint_ensemble.json")
    a = ap.parse_args()

    df = pd.read_csv(a.data)
    cache = {}
    for smiles in pd.unique(pd.concat([df.drug1_smiles, df.drug2_smiles])):
        try:
            cache[smiles] = smiles_to_graph(smiles)
        except ValueError:
            pass

    report = {}
    for split in a.splits:
        _, _, test_df = split_dataset(df, split, require_holdout=True)
        # Directories only, and only those holding a checkpoint: a sweep
        # directory also holds <split>_s<seed>.log files next to the run dirs.
        pattern = re.compile(rf"^{re.escape(split)}_s(\d+)$")
        gnn_runs, seeds = [], []
        for path in sorted(Path(a.runs).iterdir()):
            match = pattern.match(path.name)
            if match and (path / "best_model.pt").is_file():
                gnn_runs.append(path)
                seeds.append(int(match.group(1)))
        if not gnn_runs:
            report[split] = {"error": f"no {split}_s<seed>/best_model.pt under {a.runs}"}
            continue

        gnn_probs, xgb_probs, labels = {}, {}, None
        for path, seed in zip(gnn_runs, seeds):
            summary = json.loads((path / "summary.json").read_text())
            y, p = gnn_probabilities(path / "best_model.pt", test_df, cache,
                                     summary["hidden_dim"])
            labels = y if labels is None else labels
            assert np.array_equal(y, labels), f"{split} s{seed}: GNN label order moved"
            gnn_probs[seed] = p

        for seed in seeds:
            model_path = Path(a.xgb_dir) / f"xgb_{split}_s{seed}.json"
            if not model_path.exists():
                continue
            y, p = xgb_probabilities(model_path, test_df)
            assert np.array_equal(y, labels), (
                f"{split} s{seed}: the fingerprint featurizer kept a different "
                f"row set than the graph featurizer ({len(y)} vs {len(labels)} "
                "rows). Averaging these two vectors would pair different drugs.")
            xgb_probs[seed] = p

        if not xgb_probs:
            report[split] = {"error": f"no fitted booster under {a.xgb_dir}"}
            continue

        gnn_bag = np.mean([gnn_probs[s] for s in sorted(gnn_probs)], axis=0)
        xgb_bag = np.mean([xgb_probs[s] for s in sorted(xgb_probs)], axis=0)
        blend = (gnn_bag + xgb_bag) / 2.0

        # Absolute error per row: the question is whether the two models are
        # wrong on the SAME pairs, which is what makes a blend worth anything.
        gnn_error = np.abs(labels - gnn_bag)
        xgb_error = np.abs(labels - xgb_bag)

        def described(probs):
            """Ranking plus probability quality: a blend can win AUROC and lose
            calibration, and the API serves the probability, not the rank."""
            return {
                "auroc": round(float(roc_auc_score(labels, probs)), 4),
                "auprc": round(float(average_precision_score(labels, probs)), 4),
                "brier": round(float(np.mean((probs - labels) ** 2)), 4),
                "ece_10bin": round(float(ece(labels, probs)), 4),
                "mean_probability": round(float(probs.mean()), 4),
            }

        entry = {
            "n_test": int(len(labels)),
            "seeds": sorted(gnn_probs),
            "base_rate": round(float(labels.mean()), 4),
            "brier_of_base_rate_constant": round(
                float(np.mean((labels.mean() - labels) ** 2)), 4),
            "gnn_bag": described(gnn_bag),
            "xgb_bag": described(xgb_bag),
            "blend_50_50": described(blend),
            "absolute_error_correlation": round(
                float(np.corrcoef(gnn_error, xgb_error)[0, 1]), 4),
            "probability_correlation": round(
                float(np.corrcoef(gnn_bag, xgb_bag)[0, 1]), 4),
            "blend_vs_gnn_bootstrap": bootstrap_difference(labels, blend, gnn_bag),
            "blend_vs_xgb_bootstrap": bootstrap_difference(labels, blend, xgb_bag),
            "blend_vs_gnn_brier_bootstrap": bootstrap_difference(
                labels, blend, gnn_bag, metric="brier"),
            "blend_vs_gnn_ece_bootstrap": bootstrap_difference(
                labels, blend, gnn_bag, metric="ece_10bin"),
            "per_seed_gnn_auroc": {str(s): round(float(roc_auc_score(labels, gnn_probs[s])), 4)
                                   for s in sorted(gnn_probs)},
            "per_seed_xgb_auroc": {str(s): round(float(roc_auc_score(labels, xgb_probs[s])), 4)
                                   for s in sorted(xgb_probs)},
        }
        report[split] = entry
        print(f"{split}: gnn {entry['gnn_bag']['auroc']} | xgb "
              f"{entry['xgb_bag']['auroc']} | blend {entry['blend_50_50']['auroc']} "
              f"| err corr {entry['absolute_error_correlation']} | "
              f"blend-gnn {entry['blend_vs_gnn_bootstrap']['mean']:+} "
              f"[{entry['blend_vs_gnn_bootstrap']['ci95_low']}; "
              f"{entry['blend_vs_gnn_bootstrap']['ci95_high']}]", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
