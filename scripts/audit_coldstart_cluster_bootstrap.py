"""Resample the cold-start test fold itself, not just the training seeds.

The Scenario 2 Welch tests compare seed means on one fixed structure-keyed
cold-start partition, so they answer "is this margin stable across
initialisations", not "would it survive different drugs". The second question
needs the evaluation units resampled, and for cold-start the unit that arrives
or leaves in practice is a whole drug, not a pair.

Two schemes run over the saved per-row cold-start test predictions (nothing is
retrained, and every prediction file is checked row for row against the live
split first):

  pair bootstrap    -- resample test rows with replacement. Optimistic bound:
                       rows sharing a hub drug are treated as independent.
  cluster bootstrap -- two-way dyadic resampling over unique stereo-insensitive
                       test drugs. Each replicate draws drugs with replacement
                       and weights a pair by the product of its two endpoint
                       draw counts, so a drug enters or leaves a replicate with
                       all of its pairs. Conservative bound, and the one that
                       matches how an unseen drug actually arrives.

PharmaGNN was absent here until the T4 accelerator-parity lane was re-run with
per-row predictions saved (runs_kaggle/accel_parity_t4/head_to_head_preds/).
Those five seeds are scored row-for-row against the live cold-start split before
use, so the pharmagnn_minus_* contrasts below test the same test rows as the
rest; the ECFP4+XGBoost contrast is unchanged.

Usage: python scripts/audit_coldstart_cluster_bootstrap.py [--replicates 1000]
Writes: runs_local/coldstart_cluster_bootstrap.json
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

from src.dataset import canonical_smiles, split_dataset  # noqa: E402

SCAFFOLD_BOOTSTRAP = REPO_ROOT / "scripts" / "audit_scaffold_cluster_bootstrap.py"
DATA = REPO_ROOT / "data" / "tdc_drugbank_ddi_structkeyed.csv"
OUT = REPO_ROOT / "runs_local" / "coldstart_cluster_bootstrap.json"
SEEDS = (42, 43, 44, 45, 46)

# Saved per-row cold-start test predictions, by model: (seed -> path, label key, score key).
PRED_SOURCES = {
    "ecfp4_xgboost": (
        {s: REPO_ROOT / "runs_kaggle" / "head_to_head_preds_xgb" / f"xgb_cold_start_s{s}.npz"
         for s in SEEDS},
        "y_true", "y_prob",
    ),
    "ssi_ddi": (
        {s: REPO_ROOT / "runs_kaggle" / "head_to_head_preds" / f"structkeyed_ssi_ddi_cold_start_s{s}.npz"
         for s in SEEDS},
        "y_true", "y_prob",
    ),
    "gmpnn_cs": (
        {s: REPO_ROOT / "runs_kaggle" / "head_to_head_preds" / f"structkeyed_gmpnn_cs_cold_start_s{s}.npz"
         for s in SEEDS},
        "y_true", "y_prob",
    ),
    "pharmagnn": (
        {s: REPO_ROOT / "runs_kaggle" / "accel_parity_t4" / "head_to_head_preds"
            / f"structkeyed_pharmagnn_cold_start_s{s}.npz"
         for s in SEEDS},
        "y_true", "y_prob",
    ),
}

# Each contrast is (name, model_a, model_b) and reports mean AUROC of a minus b.
CONTRASTS = [
    ("ssi_ddi_minus_ecfp4_xgboost", "ssi_ddi", "ecfp4_xgboost"),
    ("gmpnn_cs_minus_ecfp4_xgboost", "gmpnn_cs", "ecfp4_xgboost"),
    ("ssi_ddi_minus_gmpnn_cs", "ssi_ddi", "gmpnn_cs"),
    ("pharmagnn_minus_ecfp4_xgboost", "pharmagnn", "ecfp4_xgboost"),
    ("pharmagnn_minus_ssi_ddi", "pharmagnn", "ssi_ddi"),
    ("pharmagnn_minus_gmpnn_cs", "pharmagnn", "gmpnn_cs"),
]


def load_scaffold_bootstrap():
    """Reuse WeightedAuroc/summarise from the scaffold script, never a second copy."""
    spec = importlib.util.spec_from_file_location("audit_scaffold_cluster_bootstrap", SCAFFOLD_BOOTSTRAP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=1000)
    args = ap.parse_args()

    shared = load_scaffold_bootstrap()
    WeightedAuroc, summarise, rng_seed = shared.WeightedAuroc, shared.summarise, shared.RNG_SEED

    df = pd.read_csv(DATA)
    _, _, test_df = split_dataset(df, split_type="cold_start", seed=42)
    labels = test_df["interaction"].to_numpy(dtype=float)
    n_rows = labels.size

    key_memo: dict[str, str] = {}

    def drug_key(name: object, smiles: object) -> str:
        name_key = str(name).strip().lower()
        if name_key not in key_memo:
            canon = canonical_smiles(smiles)
            key_memo[name_key] = canon if canon else name_key
        return key_memo[name_key]

    keys_a = [drug_key(r["drug1_name"], r["drug1_smiles"]) for _, r in test_df.iterrows()]
    keys_b = [drug_key(r["drug2_name"], r["drug2_smiles"]) for _, r in test_df.iterrows()]
    clusters = sorted(set(keys_a) | set(keys_b))
    index_of = {k: i for i, k in enumerate(clusters)}
    side_a = np.array([index_of[k] for k in keys_a])
    side_b = np.array([index_of[k] for k in keys_b])
    n_clusters = len(clusters)

    rows_per_cluster = np.bincount(np.concatenate([side_a, side_b]), minlength=n_clusters)
    largest = int(rows_per_cluster.max())

    scorers: dict[str, dict[int, object]] = {}
    point_auroc: dict[str, dict[str, float]] = {}
    for model, (paths, y_key, p_key) in PRED_SOURCES.items():
        scorers[model] = {}
        point_auroc[model] = {}
        for seed, path in sorted(paths.items()):
            if not path.is_file():
                raise SystemExit(f"missing predictions for {model} seed {seed}: {path}")
            npz = np.load(path, allow_pickle=True)
            y, p = npz[y_key].astype(float), npz[p_key].astype(float)
            if not np.array_equal(y, labels):
                raise SystemExit(
                    f"{path.relative_to(REPO_ROOT)} does not match the live cold-start test split "
                    "row for row; regenerate it before trusting this bootstrap"
                )
            scorers[model][seed] = WeightedAuroc(labels, p)
            point_auroc[model][str(seed)] = round(float(roc_auc_score(y, p)), 4)

    schemes = {
        "pair_bootstrap": {name: np.empty(args.replicates) for name, _, _ in CONTRASTS},
        "cluster_bootstrap": {name: np.empty(args.replicates) for name, _, _ in CONTRASTS},
    }

    rng = np.random.default_rng(rng_seed)
    for b in range(args.replicates):
        row_w = rng.multinomial(n_rows, np.full(n_rows, 1.0 / n_rows)).astype(np.float64)
        draws = rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters))
        cluster_w = (draws[side_a] * draws[side_b]).astype(np.float64)
        for scheme, weights in (("pair_bootstrap", row_w), ("cluster_bootstrap", cluster_w)):
            means = {
                model: float(np.mean([sc(weights) for sc in seeds.values()]))
                for model, seeds in scorers.items()
            }
            for name, model_a, model_b in CONTRASTS:
                schemes[scheme][name][b] = means[model_a] - means[model_b]

    point = {model: round(float(np.mean(list(v.values()))), 4) for model, v in point_auroc.items()}
    results = {
        name: {
            "contrast": f"{model_a} minus {model_b}",
            "point_difference": round(point[model_a] - point[model_b], 4),
            **{scheme: summarise(schemes[scheme][name]) for scheme in schemes},
        }
        for name, model_a, model_b in CONTRASTS
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "why": "Whether the cold-start margins survive resampling the test drugs, not "
                       "just the training seeds. Pair bootstrap resamples rows; cluster "
                       "bootstrap resamples unique stereo-insensitive drugs two-way (dyadic).",
                "data": str(DATA.relative_to(REPO_ROOT)),
                "replicates": args.replicates,
                "rng_seed": rng_seed,
                "test_rows": int(n_rows),
                "test_positives": int(labels.sum()),
                "drug_clusters": n_clusters,
                "largest_cluster_row_appearances": largest,
                "largest_cluster_share_of_endpoints": round(float(largest / (2 * n_rows)), 4),
                "pharmagnn_per_row_predictions_available": True,
                "pharmagnn_lane": "accel_parity_t4",
                "pharmagnn_note": "The five published structure-keyed cold-start runs saved "
                                  "summary.json without weights, so they can never yield per-row "
                                  "predictions. PharmaGNN is scored here from the Tesla T4 parity "
                                  "lane: the same configuration and code retrained over the same 5 "
                                  "seeds, whose mean AUROC reproduces the published lane to +0.0034.",
                "seeds_per_model": {m: sorted(int(s) for s in v) for m, v in scorers.items()},
                "point_auroc_mean": point,
                "per_seed_auroc": point_auroc,
                "contrasts": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUT.relative_to(REPO_ROOT)}")
    for name, res in results.items():
        cl = res["cluster_bootstrap"]
        pb = res["pair_bootstrap"]
        print(f"  {name}: point {res['point_difference']:+.4f} | pair 95% CI "
              f"[{pb['ci95_lo']:+.4f}, {pb['ci95_hi']:+.4f}] | cluster 95% CI "
              f"[{cl['ci95_lo']:+.4f}, {cl['ci95_hi']:+.4f}] P={cl['p_two_sided']:.4f}")


if __name__ == "__main__":
    main()
