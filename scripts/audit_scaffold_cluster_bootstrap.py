"""Resample the scaffold test fold itself, not just the training seeds.

The Welch tests in the manuscript compare seed means on one fixed test
partition, so they answer "is this margin stable across initialisations",
not "would it survive different chemistry". Reviewers ask the second question,
and the honest answer needs the evaluation units resampled.

Two schemes run here, both over the saved per-row scaffold test predictions
(nothing is retrained, and every prediction file is checked row for row
against the live split first):

  pair bootstrap    -- resample the test rows with replacement. This is the
                       optimistic bound: rows sharing a drug or a ring system
                       are treated as independent.
  cluster bootstrap -- two-way dyadic resampling over Bemis-Murcko scaffold
                       keys. Each replicate draws scaffold keys with
                       replacement and weights a pair by the product of its two
                       endpoint draw counts, so an entire ring system enters or
                       leaves a replicate together. This is the conservative
                       bound, and it is the one that matches how a new chemical
                       series arrives in practice.

The resampled statistic is exactly the one the paper reports: the mean over
seeds of per-seed test AUROC, differenced between PharmaGNN and each baseline.
AUROC under integer resampling weights is the exact weighted Mann-Whitney
statistic (an integer weight is row replication), computed from cumulative
negative-score weight, so no replicate materialises a resampled table.

Usage: python scripts/audit_scaffold_cluster_bootstrap.py [--replicates 1000]
Writes: runs_local/scaffold_cluster_bootstrap.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.dataset import murcko_scaffold, split_dataset  # noqa: E402

ACYCLIC_AUDIT = REPO_ROOT / "scripts" / "audit_scaffold_acyclic_share.py"
OUT = REPO_ROOT / "runs_local" / "scaffold_cluster_bootstrap.json"
RNG_SEED = 42


def load_acyclic_audit():
    """Reuse that script's DATA path and PRED_SOURCES map, never a second copy."""
    spec = importlib.util.spec_from_file_location("audit_scaffold_acyclic_share", ACYCLIC_AUDIT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WeightedAuroc:
    """Exact weighted Mann-Whitney AUROC for one fixed score vector.

    Scores never change across replicates, only row weights, so the positive
    scores' insertion points into the sorted negative scores are computed once.
    """

    def __init__(self, labels: np.ndarray, scores: np.ndarray) -> None:
        pos = labels > 0.5
        self.pos_idx = np.flatnonzero(pos)
        self.neg_idx = np.flatnonzero(~pos)
        neg_scores = scores[self.neg_idx]
        order = np.argsort(neg_scores, kind="mergesort")
        self.neg_idx = self.neg_idx[order]
        sorted_neg = neg_scores[order]
        pos_scores = scores[self.pos_idx]
        self.lo = np.searchsorted(sorted_neg, pos_scores, side="left")
        self.hi = np.searchsorted(sorted_neg, pos_scores, side="right")

    def __call__(self, weights: np.ndarray) -> float:
        w_pos = weights[self.pos_idx].astype(np.float64)
        w_neg = weights[self.neg_idx].astype(np.float64)
        total_pos, total_neg = w_pos.sum(), w_neg.sum()
        if total_pos <= 0 or total_neg <= 0:
            return float("nan")
        cum = np.concatenate(([0.0], np.cumsum(w_neg)))
        less = cum[self.lo]
        equal = cum[self.hi] - cum[self.lo]
        return float((w_pos * (less + 0.5 * equal)).sum() / (total_pos * total_neg))


def summarise(diffs: np.ndarray) -> dict:
    finite = diffs[np.isfinite(diffs)]
    share_le_zero = float((finite <= 0).mean())
    p_two_sided = min(1.0, 2 * min(share_le_zero, 1 - share_le_zero))
    return {
        "replicates_used": int(finite.size),
        "mean_difference": round(float(finite.mean()), 4),
        "sd": round(float(finite.std(ddof=1)), 4),
        "ci95_lo": round(float(np.percentile(finite, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(finite, 97.5)), 4),
        "share_of_replicates_at_or_below_zero": round(share_le_zero, 4),
        "p_two_sided": round(p_two_sided, 4),
        "crosses_zero": bool(np.percentile(finite, 2.5) <= 0 <= np.percentile(finite, 97.5)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=1000)
    args = ap.parse_args()

    audit = load_acyclic_audit()
    df = pd.read_csv(audit.DATA)
    _, _, test_df = split_dataset(df, split_type="scaffold", seed=42)
    labels = test_df["interaction"].to_numpy(dtype=float)
    n_rows = labels.size

    scaffold_of: dict[str, str] = {}

    def scaffold(name: object, smiles: object) -> str:
        key = str(name).strip().lower()
        if key not in scaffold_of:
            scaffold_of[key] = murcko_scaffold(smiles)
        return scaffold_of[key]

    keys_a = [scaffold(r["drug1_name"], r["drug1_smiles"]) for _, r in test_df.iterrows()]
    keys_b = [scaffold(r["drug2_name"], r["drug2_smiles"]) for _, r in test_df.iterrows()]
    clusters = sorted(set(keys_a) | set(keys_b))
    index_of = {k: i for i, k in enumerate(clusters)}
    side_a = np.array([index_of[k] for k in keys_a])
    side_b = np.array([index_of[k] for k in keys_b])
    n_clusters = len(clusters)

    rows_per_cluster = np.bincount(np.concatenate([side_a, side_b]), minlength=n_clusters)
    largest = int(rows_per_cluster.max())

    scorers: dict[str, dict[int, WeightedAuroc]] = {}
    point_auroc: dict[str, dict[str, float]] = {}
    for model, (paths, y_key, p_key) in audit.PRED_SOURCES.items():
        scorers[model] = {}
        point_auroc[model] = {}
        for seed, path in sorted(paths.items()):
            if not path.is_file():
                raise SystemExit(f"missing predictions for {model} seed {seed}: {path}")
            npz = np.load(path, allow_pickle=True)
            y, p = npz[y_key].astype(float), npz[p_key].astype(float)
            if not np.array_equal(y, labels):
                raise SystemExit(
                    f"{path.relative_to(REPO_ROOT)} does not match the live scaffold test split "
                    "row for row; regenerate it before trusting this bootstrap"
                )
            scorers[model][seed] = WeightedAuroc(labels, p)
            point_auroc[model][str(seed)] = round(float(roc_auc_score(y, p)), 4)

    baselines = [m for m in scorers if m != "pharmagnn"]
    schemes = {
        "pair_bootstrap": {name: np.empty(args.replicates) for name in baselines},
        "cluster_bootstrap": {name: np.empty(args.replicates) for name in baselines},
    }

    rng = np.random.default_rng(RNG_SEED)
    for b in range(args.replicates):
        row_w = rng.multinomial(n_rows, np.full(n_rows, 1.0 / n_rows)).astype(np.float64)
        draws = rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters))
        cluster_w = (draws[side_a] * draws[side_b]).astype(np.float64)
        for scheme, weights in (("pair_bootstrap", row_w), ("cluster_bootstrap", cluster_w)):
            means = {
                model: float(np.mean([sc(weights) for sc in seeds.values()]))
                for model, seeds in scorers.items()
            }
            for name in baselines:
                schemes[scheme][name][b] = means["pharmagnn"] - means[name]

    point = {model: round(float(np.mean(list(v.values()))), 4) for model, v in point_auroc.items()}
    results = {
        name: {
            "point_difference": round(point["pharmagnn"] - point[name], 4),
            **{scheme: summarise(schemes[scheme][name]) for scheme in schemes},
        }
        for name in baselines
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "why": "Whether PharmaGNN's scaffold-split margins survive resampling the test "
                       "chemistry, not just the training seeds. Pair bootstrap resamples rows; "
                       "cluster bootstrap resamples Bemis-Murcko scaffold keys two-way (dyadic).",
                "data": str(audit.DATA.relative_to(REPO_ROOT)),
                "replicates": args.replicates,
                "rng_seed": RNG_SEED,
                "test_rows": int(n_rows),
                "test_positives": int(labels.sum()),
                "scaffold_clusters": n_clusters,
                "largest_cluster_row_appearances": largest,
                "largest_cluster_share_of_endpoints": round(float(largest / (2 * n_rows)), 4),
                "seeds_per_model": {m: sorted(int(s) for s in v) for m, v in scorers.items()},
                "point_auroc_mean": point,
                "per_seed_auroc": point_auroc,
                "pharmagnn_minus_baseline": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUT.relative_to(REPO_ROOT)}")
    for name, res in results.items():
        cl = res["cluster_bootstrap"]
        print(f"  {name}: point {res['point_difference']:+.4f} | cluster 95% CI "
              f"[{cl['ci95_lo']:+.4f}, {cl['ci95_hi']:+.4f}] P={cl['p_two_sided']:.4f}")


if __name__ == "__main__":
    main()
