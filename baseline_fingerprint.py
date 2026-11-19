"""Non-DL control on the same splits as the GNN: ECFP4 (1024-bit) + XGBoost.

Writes runs_kaggle/baseline_ecfp4_xgb.json. Run on Linux (Kaggle) where XGBoost
can use all cores:

    python baseline_fingerprint.py --n_jobs 4

Pass several seeds to get the baseline side of a GNN comparison as mean +/- sd
instead of a single run, and --model_dir to persist each fitted booster so the
serving path can ensemble a fingerprint model with the GNN:

    python baseline_fingerprint.py --n_jobs 4 --seeds 42 43 44 45 46 \
        --model_dir runs_kaggle/baseline_xgb --out runs_kaggle/baseline_ecfp4_xgb_seeds.json
"""
import argparse
import json
import os
import statistics
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset import split_dataset
from train import run_classical_baseline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tdc_drugbank_ddi.csv")
    ap.add_argument("--n_jobs", type=int, default=1)
    ap.add_argument("--out", default="runs_kaggle/baseline_ecfp4_xgb.json")
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="XGBoost random_state values; omit for the library default")
    ap.add_argument("--model_dir", default=None,
                    help="directory to persist each fitted booster as JSON")
    ap.add_argument("--preds_dir", default=None,
                    help="directory to persist test labels/probabilities per seed")
    ap.add_argument("--splits", nargs="*",
                    default=["random", "cold_start", "scaffold"],
                    help="regimes to fit; a multi-seed sweep over the random "
                         "split costs the most and settles the least, since the "
                         "significance question lives on the entity splits")
    a = ap.parse_args()

    df = pd.read_csv(a.data)
    seeds = a.seeds if a.seeds else [None]
    results = {}
    for split in a.splits:
        tr, va, te = split_dataset(df, split, require_holdout=True)
        per_seed = {}
        for seed in seeds:
            tag = "default" if seed is None else str(seed)
            model_path = (os.path.join(a.model_dir, f"xgb_{split}_s{tag}.json")
                          if a.model_dir else None)
            preds_path = (os.path.join(a.preds_dir, f"xgb_{split}_s{tag}.npz")
                          if a.preds_dir else None)
            m = run_classical_baseline(tr, va, te, n_jobs=a.n_jobs,
                                       preds_path=preds_path, seed=seed,
                                       model_path=model_path)
            per_seed[tag] = {k: round(float(v), 4) for k, v in (m or {}).items()}
            print(split, tag, per_seed[tag], flush=True)

        entry = dict(per_seed["default"]) if "default" in per_seed else {}
        if len(per_seed) > 1 or "default" not in per_seed:
            aurocs = [v["auroc"] for v in per_seed.values() if "auroc" in v]
            entry = {"per_seed": per_seed, "n_test": int(len(te))}
            if aurocs:
                entry["auroc_mean"] = round(statistics.fmean(aurocs), 4)
                entry["auroc_sd"] = (round(statistics.stdev(aurocs), 4)
                                     if len(aurocs) > 1 else 0.0)
        results[split] = entry
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(results, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
