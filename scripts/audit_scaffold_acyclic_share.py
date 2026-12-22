"""Audit how much of the Bemis-Murcko scaffold test fold is ring-free chemistry.

RDKit returns an empty Murcko scaffold for any molecule with no ring system, so
src.dataset.murcko_scaffold maps all of them to one "acyclic" key. That key is
hashed like any other scaffold, so every ring-free drug lands in the same fold
-- in practice the test fold, which is why most scaffold test pairs involve a
ring-free drug rather than an unseen ring system.

The second half of this script answers the obvious follow-up: what the scaffold
AUROC becomes once those pairs are gone. It rescores nothing. Every model's
saved per-row test predictions already exist, so the subset AUROC is arithmetic
over artifacts, and each prediction file is checked row for row against the
live split before it is used.

Usage: python scripts/audit_scaffold_acyclic_share.py
Writes: runs_local/scaffold_acyclic_audit.json
"""
from __future__ import annotations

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

DATA = REPO_ROOT / "data" / "tdc_drugbank_ddi_structkeyed.csv"
WELCH_TOOL = REPO_ROOT / "tools" / "compare_scaffold_same_split.py"
OUT = REPO_ROOT / "runs_local" / "scaffold_acyclic_audit.json"

# Saved per-row scaffold test predictions, by model. Each entry is
# (seed -> npz path, label key, score key).
PRED_SOURCES = {
    "pharmagnn": (
        {s: REPO_ROOT / "runs_local" / "seeds_structkeyed" / f"scaffold_s{s}" / "test_predictions.npz"
         for s in (42, 43, 44, 45, 46)},
        "y", "p",
    ),
    "ecfp4_xgboost": (
        {s: REPO_ROOT / "runs_kaggle" / "head_to_head_preds_xgb" / f"xgb_scaffold_s{s}.npz"
         for s in (42, 43, 44, 45, 46)},
        "y_true", "y_prob",
    ),
    "ssi_ddi": (
        {s: REPO_ROOT / "runs_kaggle" / "head_to_head_preds" / f"structkeyed_ssi_ddi_scaffold_s{s}.npz"
         for s in (42, 43, 44, 45, 46)},
        "y_true", "y_prob",
    ),
    "gmpnn_cs": (
        {s: REPO_ROOT / "runs_kaggle" / "head_to_head_preds" / f"structkeyed_gmpnn_cs_scaffold_s{s}.npz"
         for s in (42, 43, 44, 45, 46)},
        "y_true", "y_prob",
    ),
}


def load_welch():
    """Welch's test from the comparison tool, so one implementation is tested."""
    spec = importlib.util.spec_from_file_location("compare_scaffold_same_split", WELCH_TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.welch


def mean_sd(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": round(float(arr.mean()), 4),
        "sd": round(float(arr.std(ddof=1)), 4) if arr.size > 1 else 0.0,
        "n": int(arr.size),
    }


def main() -> None:
    df = pd.read_csv(DATA)
    splits = dict(zip(("train", "val", "test"), split_dataset(df, split_type="scaffold", seed=42)))

    scaffold_of: dict[str, str] = {}

    def scaffold(name: object, smiles: object) -> str:
        key = str(name).strip().lower()
        if key not in scaffold_of:
            scaffold_of[key] = murcko_scaffold(smiles)
        return scaffold_of[key]

    per_split = {}
    test_ring_bearing: np.ndarray | None = None
    for split_name, split_df in splits.items():
        flags = np.array(
            [(scaffold(r["drug1_name"], r["drug1_smiles"]) == "acyclic",
              scaffold(r["drug2_name"], r["drug2_smiles"]) == "acyclic")
             for _, r in split_df.iterrows()]
        )
        either = int(flags.any(axis=1).sum())
        both = int(flags.all(axis=1).sum())
        per_split[split_name] = {
            "rows": len(split_df),
            "rows_with_acyclic_drug": either,
            "pct_rows_with_acyclic_drug": round(100 * either / len(split_df), 1),
            "rows_acyclic_on_both_sides": both,
            "pct_rows_acyclic_on_both_sides": round(100 * both / len(split_df), 1),
        }
        if split_name == "test":
            test_ring_bearing = ~flags.any(axis=1)

    test_df = splits["test"]
    labels = test_df["interaction"].to_numpy(dtype=float)
    mask = test_ring_bearing
    assert mask is not None and mask.shape == labels.shape

    models: dict[str, dict] = {}
    for model, (paths, y_key, p_key) in PRED_SOURCES.items():
        full, subset, seeds = [], [], {}
        for seed, path in sorted(paths.items()):
            if not path.is_file():
                raise SystemExit(f"missing predictions for {model} seed {seed}: {path}")
            npz = np.load(path, allow_pickle=True)
            y, p = npz[y_key].astype(float), npz[p_key].astype(float)
            if not np.array_equal(y, labels):
                raise SystemExit(
                    f"{path.relative_to(REPO_ROOT)} does not match the live scaffold test split "
                    "row for row; regenerate it before trusting this audit"
                )
            a_full = float(roc_auc_score(y, p))
            a_sub = float(roc_auc_score(y[mask], p[mask]))
            full.append(a_full)
            subset.append(a_sub)
            seeds[str(seed)] = {"full": round(a_full, 4), "ring_bearing_only": round(a_sub, 4)}
        models[model] = {
            "per_seed_auroc": seeds,
            "full_auroc": mean_sd(full),
            "ring_bearing_auroc": mean_sd(subset),
            "delta_mean": round(float(np.mean(subset) - np.mean(full)), 4),
        }

    welch = load_welch()
    pharmagnn_subset = [v["ring_bearing_only"] for v in models["pharmagnn"]["per_seed_auroc"].values()]
    head_to_head = {
        name: {
            "full": welch(
                [v["full"] for v in models["pharmagnn"]["per_seed_auroc"].values()],
                [v["full"] for v in models[name]["per_seed_auroc"].values()],
            ),
            "ring_bearing_only": welch(
                pharmagnn_subset,
                [v["ring_bearing_only"] for v in models[name]["per_seed_auroc"].values()],
            ),
        }
        for name in models
        if name != "pharmagnn"
    }

    drugs = {}
    for _, row in df.iterrows():
        drugs[str(row["drug1_name"]).strip().lower()] = row["drug1_smiles"]
        drugs[str(row["drug2_name"]).strip().lower()] = row["drug2_smiles"]
    acyclic_drugs = sum(1 for name, smiles in drugs.items() if scaffold(name, smiles) == "acyclic")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "why": "Share of the scaffold split that is ring-free chemistry, and what every "
                       "model's scaffold AUROC becomes once ring-free pairs are removed.",
                "data": str(DATA.relative_to(REPO_ROOT)),
                "unique_drugs": len(drugs),
                "acyclic_drugs": acyclic_drugs,
                "pct_acyclic_drugs": round(100 * acyclic_drugs / len(drugs), 1),
                "distinct_scaffold_keys": len(set(scaffold_of.values())),
                "splits": per_split,
                "ring_bearing_only": {
                    "rows": int(mask.sum()),
                    "positives": int(labels[mask].sum()),
                    "pct_positive": round(100 * float(labels[mask].mean()), 1),
                    "models": models,
                    "pharmagnn_minus_baseline": head_to_head,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
