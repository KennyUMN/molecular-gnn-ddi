"""Does the fingerprint-complementarity claim survive the structure-keyed rebuild?

The manuscript's ensemble paragraph is computed on the twin-clean TDC
checkpoints, because those are the ones with a fitted booster and a served
blend. A reviewer reading the dataset-to-results mapping will immediately ask
whether the same complementarity still holds after the stereo-insensitive,
degree-matched rebuild that the head-to-head section uses. This script answers
that on the one fold where both model families saved per-row predictions:
the structure-keyed Bemis-Murcko scaffold test set.

Nothing is retrained. Both prediction sets are checked row for row against the
live split before anything is averaged, because the two featurisers drop
unparsable rows independently and a silent misalignment would average different
pairs. The statistic is the paper's: a 50/50 average of the two seed bags.

Confidence intervals come from a paired pair bootstrap over test rows (the same
optimistic scheme as the manuscript's pair bootstrap, and the same 2000
resamples as tools/measure_fingerprint_ensemble.py), so they describe test-set
uncertainty on this fold, not stability across retrainings.

Usage: python scripts/audit_structkeyed_blend.py [--resamples 2000]
Writes: runs_local/structkeyed_scaffold_blend.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.dataset import split_dataset  # noqa: E402

ACYCLIC_AUDIT = REPO_ROOT / "scripts" / "audit_scaffold_acyclic_share.py"
CLUSTER_BOOTSTRAP = REPO_ROOT / "scripts" / "audit_scaffold_cluster_bootstrap.py"
OUT = REPO_ROOT / "runs_local" / "structkeyed_scaffold_blend.json"
BLEND_WEIGHT = 0.5
RNG_SEED = 42


def load_module(path: Path):
    """Import a sibling audit script so its paths and estimators are shared, not copied."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bag_probabilities(paths, y_key, p_key, labels, model):
    """Mean probability across seeds, every seed verified against the live labels."""
    per_seed = {}
    for seed, path in sorted(paths.items()):
        if not path.is_file():
            raise SystemExit(f"missing predictions for {model} seed {seed}: {path}")
        npz = np.load(path, allow_pickle=True)
        y, p = npz[y_key].astype(float), npz[p_key].astype(float)
        if not np.array_equal(y, labels):
            raise SystemExit(
                f"{model} seed {seed} labels do not match the live scaffold split "
                f"({path}): the prediction file is stale or built on another split")
        per_seed[seed] = p
    stacked = np.vstack([per_seed[s] for s in sorted(per_seed)])
    return per_seed, stacked.mean(axis=0)


def point_metrics(labels, probs) -> dict:
    return {
        "auroc": round(float(roc_auc_score(labels, probs)), 4),
        "auprc": round(float(average_precision_score(labels, probs)), 4),
        "brier": round(float(np.mean((probs - labels) ** 2)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resamples", type=int, default=2000)
    args = ap.parse_args()

    audit = load_module(ACYCLIC_AUDIT)
    weighted_auroc = load_module(CLUSTER_BOOTSTRAP).WeightedAuroc

    df = pd.read_csv(audit.DATA)
    _, _, test_df = split_dataset(df, split_type="scaffold", seed=42)
    labels = test_df["interaction"].to_numpy(dtype=float)

    bags, per_seed_auroc = {}, {}
    for model in ("pharmagnn", "ecfp4_xgboost"):
        paths, y_key, p_key = audit.PRED_SOURCES[model]
        per_seed, bag = bag_probabilities(paths, y_key, p_key, labels, model)
        bags[model] = bag
        per_seed_auroc[model] = {str(s): round(float(roc_auc_score(labels, p)), 4)
                                 for s, p in sorted(per_seed.items())}

    blend = BLEND_WEIGHT * bags["pharmagnn"] + (1 - BLEND_WEIGHT) * bags["ecfp4_xgboost"]
    err_gnn = np.abs(labels - bags["pharmagnn"])
    err_xgb = np.abs(labels - bags["ecfp4_xgboost"])

    scorers = {name: weighted_auroc(labels, probs)
               for name, probs in (("pharmagnn_bag", bags["pharmagnn"]),
                                   ("xgb_bag", bags["ecfp4_xgboost"]),
                                   ("blend", blend))}
    rng = np.random.default_rng(RNG_SEED)
    n_rows = labels.size
    draws = {name: np.empty(args.resamples) for name in scorers}
    for i in range(args.resamples):
        weights = rng.multinomial(n_rows, np.full(n_rows, 1.0 / n_rows)).astype(np.float64)
        for name, scorer in scorers.items():
            draws[name][i] = scorer(weights)

    def gain(other: str) -> dict:
        diff = draws["blend"] - draws[other]
        finite = diff[np.isfinite(diff)]
        return {
            "difference": round(float(roc_auc_score(labels, blend)
                                      - roc_auc_score(labels, bags["pharmagnn"]
                                                      if other == "pharmagnn_bag"
                                                      else bags["ecfp4_xgboost"])), 4),
            "ci95_lo": round(float(np.percentile(finite, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(finite, 97.5)), 4),
            "share_le_zero": round(float((finite <= 0).mean()), 4),
        }

    payload = {
        "why": ("Whether the twin-clean fingerprint-complementarity result still holds on the "
                "structure-keyed rebuild. Same 50/50 blend of seed bags, same paired pair "
                "bootstrap, scored on the structure-keyed scaffold test fold."),
        "data": str(audit.DATA.relative_to(REPO_ROOT)),
        "split": "scaffold",
        "blend_weight": BLEND_WEIGHT,
        "resamples": args.resamples,
        "rng_seed": RNG_SEED,
        "test_rows": int(n_rows),
        "test_positives": int(labels.sum()),
        "seeds_per_model": {m: sorted(int(s) for s in per_seed_auroc[m]) for m in per_seed_auroc},
        "per_seed_auroc": per_seed_auroc,
        "bag_metrics": {
            "pharmagnn_bag": point_metrics(labels, bags["pharmagnn"]),
            "xgb_bag": point_metrics(labels, bags["ecfp4_xgboost"]),
            "blend": point_metrics(labels, blend),
        },
        "blend_gain": {
            "vs_pharmagnn_bag": gain("pharmagnn_bag"),
            "vs_xgb_bag": gain("xgb_bag"),
        },
        "error_correlation": round(float(np.corrcoef(err_gnn, err_xgb)[0, 1]), 4),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload["bag_metrics"], indent=2))
    print("error correlation r =", payload["error_correlation"])
    print("blend gain:", json.dumps(payload["blend_gain"]))
    print("wrote", OUT.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
