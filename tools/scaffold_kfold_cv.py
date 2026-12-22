"""K-fold Bemis-Murcko scaffold cross-validation for PharmaGNN vs ECFP4+XGBoost.

Why this exists
---------------
Every scaffold result in the manuscripts rests on ONE fixed partition: the
deterministic MD5-modulo-10 assignment in `src.dataset.split_dataset`. A single
scaffold-disjoint fold cannot tell a real inductive advantage from a lucky
draw of which ring systems landed in test, and the Limitations section says so.
This tool replaces the single draw with K scaffold-disjoint test folds, cut
from ONE md5 partition of the scaffold families, and reports the paired
per-fold margin. The folds are disjoint in their test chemistry but their
training sets overlap heavily, so the per-fold differences are not independent
samples: the paired t and its interval are anti-conservative (the well-known
absence of an unbiased variance estimator for K-fold cross-validation), and the
count of folds favouring the GNN is the more robust statement. The claim it
supports is "the margin reproduces across K scaffold-disjoint test folds", not
"across K independent experiments".

Acyclic drugs
-------------
`murcko_scaffold` returns the literal string "acyclic" for ringless molecules,
so under the production rule every ringless drug belongs to ONE giant scaffold
family that lands wholly in one split. That is defensible for a single split
but wrecks a K-fold design: one fold would own every acyclic drug and the other
K-1 folds would have none. Two protocols are provided:

  stratify (default) keys each ringless drug by its own name, spreading them
    across folds while keeping every ring-bearing family intact.
  exclude drops every pair that involves a ringless drug, which is the stricter
    reading of "unseen ring system" and the one a reviewer asking about acyclic
    contamination usually means.

Both are reported so neither can be presented as the only analysis run.

Usage
-----
    python tools/scaffold_kfold_cv.py --dry-run             # fold sizes only
    python tools/scaffold_kfold_cv.py --acyclic stratify    # full CV
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import (  # noqa: E402
    DDIDataset,
    canonical_smiles,
    collate_ddi_batch,
    ecfp4_matrix,
    holdout_label,
    murcko_scaffold,
    normalize_drug_pair,
    smiles_to_graph,
)
from src.utils import calculate_metrics, get_device, set_seed  # noqa: E402

ACYCLIC = "acyclic"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def scaffold_key_table(df: pd.DataFrame, acyclic: str) -> Dict[str, str]:
    """Map each drug name key to the family key that decides its fold."""
    keys: Dict[str, str] = {}
    for col_name, col_smiles in (("drug1_name", "drug1_smiles"), ("drug2_name", "drug2_smiles")):
        for name, smiles in zip(df[col_name], df[col_smiles]):
            key = str(name).strip().lower()
            if key in keys:
                continue
            scaffold = murcko_scaffold(smiles)
            if scaffold == ACYCLIC and acyclic == "stratify":
                # Own family per ringless drug: keeps them in the study without
                # handing one fold the entire acyclic class.
                scaffold = f"{ACYCLIC}::{key}"
            keys[key] = scaffold
    return keys


def fold_of(key: str, folds: int) -> int:
    return int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % folds


def build_folds(df: pd.DataFrame, folds: int, acyclic: str) -> Dict[str, object]:
    """Assign every row to a fold triple (train/val/test) per CV round.

    Returns row index lists per round plus the bookkeeping the artifact needs.
    """
    scaffold_of = scaffold_key_table(df, acyclic)
    fold_cache: Dict[str, int] = {}
    rows: List[Dict[str, object]] = []
    dropped = {"unparsable": 0, "holdout": 0, "acyclic_excluded": 0}

    for idx, row in enumerate(df.itertuples(index=False)):
        if canonical_smiles(row.drug1_smiles) is None or canonical_smiles(row.drug2_smiles) is None:
            dropped["unparsable"] += 1
            continue
        if holdout_label(row.drug1_name, row.drug2_name, row.drug1_smiles, row.drug2_smiles) is not None:
            # Same rule as the entity splits: the clinical hold-out pairs stay
            # out of every partition rather than leaking their drugs into train.
            dropped["holdout"] += 1
            continue
        pair = normalize_drug_pair(row.drug1_name, row.drug2_name)
        fams = [scaffold_of[pair[0]], scaffold_of[pair[1]]]
        if acyclic == "exclude" and any(f == ACYCLIC for f in fams):
            dropped["acyclic_excluded"] += 1
            continue
        for fam in fams:
            if fam not in fold_cache:
                fold_cache[fam] = fold_of(fam, folds)
        rows.append({"idx": idx, "folds": {fold_cache[fams[0]], fold_cache[fams[1]]}})

    families = sorted({fam for fam in scaffold_of.values()})
    per_round = []
    for test_fold in range(folds):
        val_fold = (test_fold + 1) % folds
        train_idx, val_idx, test_idx, straddlers = [], [], [], 0
        for item in rows:
            member = item["folds"]
            if len(member) == 1:
                only = next(iter(member))
                if only == test_fold:
                    test_idx.append(item["idx"])
                    continue
                if only == val_fold:
                    val_idx.append(item["idx"])
                    continue
            if member & {test_fold, val_fold}:
                # One drug evaluation-side, the other train-side: dropping the
                # pair is what keeps the folds scaffold-disjoint.
                straddlers += 1
                continue
            train_idx.append(item["idx"])
        per_round.append({
            "test_fold": test_fold,
            "val_fold": val_fold,
            "train_idx": train_idx,
            "val_idx": val_idx,
            "test_idx": test_idx,
            "straddlers_dropped": straddlers,
        })

    return {
        "rounds": per_round,
        "families": len(families),
        "acyclic_families": sum(1 for f in families if f.startswith(ACYCLIC)),
        "rows_dropped": dropped,
        "rows_eligible": len(rows),
    }


def run_xgb(train_df: pd.DataFrame, test_df: pd.DataFrame, seed: int) -> Dict[str, float]:
    import xgboost as xgb

    x_train, y_train = ecfp4_matrix(train_df)
    x_test, y_test = ecfp4_matrix(test_df)
    clf = xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        subsample=0.9, colsample_bytree=0.8, eval_metric="logloss",
        n_jobs=1, random_state=int(seed),
    )
    clf.fit(x_train, y_train)
    probs = clf.predict_proba(x_test)[:, 1]
    return calculate_metrics(y_test, probs)


def run_gnn(train_df, val_df, test_df, graph_cache, args, seed: int) -> Dict[str, object]:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    from src.model import MolecularGNN_DDI

    def loader(frame, shuffle):
        ds = DDIDataset(frame)
        ds.graph_cache = graph_cache
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                          collate_fn=collate_ddi_batch, num_workers=args.workers)

    def epoch(model, data, optimizer, criterion, device, train):
        model.train(train)
        preds, labels, total, n = [], [], 0.0, 0
        for batch in data:
            d1 = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch["d1"].items()}
            d2 = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch["d2"].items()}
            y = batch["labels"].to(device)
            with torch.set_grad_enabled(train):
                out = model(d1, d2)
                loss = criterion(out["logits"], y)
                if train:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
            total += loss.item() * y.size(0)
            preds.extend(out["prob"].detach().float().cpu().tolist())
            labels.extend(y.detach().cpu().tolist())
            n += y.size(0)
            if train and args.max_steps and n >= args.max_steps * args.batch_size:
                break  # smoke-test cap; never truncates a scored split
        metrics = calculate_metrics(labels, preds)
        metrics["loss"] = total / max(n, 1)
        return metrics

    set_seed(seed)
    device = get_device()
    model = MolecularGNN_DDI(in_atom_features=24, hidden_dim=args.hidden_dim,
                             num_gnn_layers=args.layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)
    criterion = nn.BCEWithLogitsLoss()
    train_loader, val_loader, test_loader = loader(train_df, True), loader(val_df, False), loader(test_df, False)

    best_auroc, best_state, bad, epochs_run = -1.0, None, 0, 0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr = epoch(model, train_loader, optimizer, criterion, device, True)
        va = epoch(model, val_loader, None, criterion, device, False)
        scheduler.step(va["auroc"])
        epochs_run = ep
        log(f"    epoch {ep:02d} train_loss={tr['loss']:.4f} val_auroc={va['auroc']:.4f} ({time.time()-t0:.0f}s)")
        if va["auroc"] > best_auroc:
            best_auroc, bad = va["auroc"], 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= args.patience:
                log(f"    early stop at epoch {ep}")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    test = epoch(model, test_loader, None, criterion, device, False)
    test["best_val_auroc"] = best_auroc
    test["epochs_run"] = epochs_run
    test["device"] = str(device)
    return test


def summarize(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": round(float(arr.mean()), 4),
        "sd": round(float(arr.std(ddof=1)), 4) if arr.size > 1 else 0.0,
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tdc_drugbank_ddi_structkeyed.csv")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--acyclic", default="stratify", choices=["stratify", "exclude"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden_dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seeds", default="42",
                    help="comma-separated training seeds; each fold is retrained once per seed")
    ap.add_argument("--max_steps", type=int, default=0, help="cap steps per epoch (smoke runs)")
    ap.add_argument("--skip_xgb", action="store_true")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true", help="report fold sizes and exit")
    ap.add_argument("--out", default="runs_local/scaffold_kfold_cv.json")
    args = ap.parse_args()
    seeds = [int(v) for v in str(args.seeds).split(",") if v.strip()]
    if not seeds:
        raise SystemExit("--seeds parsed to an empty list")
    args.seed = seeds[0]

    data_path = ROOT / args.data
    if not data_path.is_file():
        raise SystemExit(f"{args.data} missing (gitignored); rebuild it with data/build_tdc_dataset.py")
    df = pd.read_csv(data_path)
    log(f"dataset {args.data}: {df.shape}")

    t0 = time.time()
    plan = build_folds(df, args.folds, args.acyclic)
    log(f"folds built in {time.time()-t0:.0f}s: {plan['families']} families "
        f"({plan['acyclic_families']} ringless), {plan['rows_eligible']} eligible rows, "
        f"dropped {plan['rows_dropped']}")
    for r in plan["rounds"]:
        log(f"  fold {r['test_fold']}: train={len(r['train_idx'])} val={len(r['val_idx'])} "
            f"test={len(r['test_idx'])} straddlers={r['straddlers_dropped']}")
    if args.dry_run:
        return

    graph_cache = {}
    t0 = time.time()
    for smiles in pd.unique(pd.concat([df.drug1_smiles, df.drug2_smiles])):
        try:
            graph_cache[smiles] = smiles_to_graph(smiles)
        except ValueError:
            pass
    log(f"graph cache: {len(graph_cache)} molecules in {time.time()-t0:.0f}s")

    per_fold = []
    for r in plan["rounds"]:
        fold = r["test_fold"]
        train_df = df.iloc[r["train_idx"]].reset_index(drop=True)
        val_df = df.iloc[r["val_idx"]].reset_index(drop=True)
        test_df = df.iloc[r["test_idx"]].reset_index(drop=True)
        if len(test_df) < 200 or val_df.empty or train_df.empty:
            raise SystemExit(f"fold {fold} is degenerate (train={len(train_df)} val={len(val_df)} "
                             f"test={len(test_df)}); refusing to report a CV on it")
        log(f"fold {fold}: train={len(train_df)} val={len(val_df)} test={len(test_df)}")
        t_fold = time.time()
        # One retrain per seed: the fold's AUROC is the seed mean, so a fold is
        # never carried by a single lucky initialisation.
        per_seed = {seed: run_gnn(train_df, val_df, test_df, graph_cache, args, seed) for seed in seeds}
        keys = [k for k, v in next(iter(per_seed.values())).items() if isinstance(v, (int, float))]
        gnn = {k: float(np.mean([m[k] for m in per_seed.values()])) for k in keys}
        gnn_spread = {
            "seeds": seeds,
            "per_seed_auroc": {str(s): round(float(m["auroc"]), 6) for s, m in per_seed.items()},
            "auroc_sd_across_seeds": (round(float(np.std([m["auroc"] for m in per_seed.values()], ddof=1)), 6)
                                      if len(seeds) > 1 else 0.0),
        }
        xgb_runs = [] if args.skip_xgb else [run_xgb(train_df, test_df, seed) for seed in seeds]
        xgb_metrics = None if not xgb_runs else {
            k: float(np.mean([m[k] for m in xgb_runs])) for k in xgb_runs[0]
        }
        entry = {
            "test_fold": fold,
            "val_fold": r["val_fold"],
            "n_train": len(train_df),
            "n_val": len(val_df),
            "n_test": len(test_df),
            "test_positive_rate": round(float(test_df.interaction.mean()), 4),
            "straddlers_dropped": r["straddlers_dropped"],
            "gnn": {k: round(float(v), 6) for k, v in gnn.items() if isinstance(v, (int, float))},
            "gnn_seeds": gnn_spread,
            "xgb": None if xgb_metrics is None else {k: round(float(v), 6) for k, v in xgb_metrics.items()},
            "seconds": round(time.time() - t_fold, 1),
        }
        if xgb_metrics is not None:
            entry["gnn_minus_xgb_auroc"] = round(float(gnn["auroc"] - xgb_metrics["auroc"]), 6)
        log(f"  fold {fold} GNN auroc={gnn['auroc']:.4f}"
            + ("" if xgb_metrics is None else f" | XGB auroc={xgb_metrics['auroc']:.4f}"
                                              f" | diff={entry['gnn_minus_xgb_auroc']:+.4f}")
            + f" ({entry['seconds']:.0f}s)")
        per_fold.append(entry)

    gnn_auroc = [e["gnn"]["auroc"] for e in per_fold]
    artifact = {
        "why": ("Replace the single fixed Bemis-Murcko partition behind the scaffold claim with "
                f"{args.folds} scaffold-disjoint folds, so the GNN-over-fingerprint margin is "
                "reported as a paired across-fold distribution instead of one draw."),
        "dataset": args.data,
        "folds": args.folds,
        "acyclic_protocol": args.acyclic,
        "config": {
            "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
            "hidden_dim": args.hidden_dim, "layers": args.layers, "patience": args.patience,
            "seed": seeds[0], "seeds": seeds, "max_steps": args.max_steps,
        },
        "scaffold_families": plan["families"],
        "ringless_families": plan["acyclic_families"],
        "rows_eligible": plan["rows_eligible"],
        "rows_dropped": plan["rows_dropped"],
        "per_fold": per_fold,
        "gnn_auroc": summarize(gnn_auroc),
    }
    if not args.skip_xgb:
        from scipy import stats

        xgb_auroc = [e["xgb"]["auroc"] for e in per_fold]
        diffs = [e["gnn_minus_xgb_auroc"] for e in per_fold]
        t_stat, p_value = stats.ttest_rel(gnn_auroc, xgb_auroc)
        arr = np.asarray(diffs, dtype=float)
        half = float(stats.t.ppf(0.975, len(arr) - 1) * arr.std(ddof=1) / np.sqrt(len(arr)))
        artifact.update({
            "xgb_auroc": summarize(xgb_auroc),
            "gnn_minus_xgb_auroc": summarize(diffs),
            "paired_t": {
                "t": round(float(t_stat), 4),
                "df": len(arr) - 1,
                "p_value": round(float(p_value), 6),
                "mean_diff": round(float(arr.mean()), 6),
                "ci95": [round(float(arr.mean() - half), 6), round(float(arr.mean() + half), 6)],
                "folds_favouring_gnn": int((arr > 0).sum()),
            },
        })

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    log(f"wrote {args.out}")
    if not args.skip_xgb:
        pt = artifact["paired_t"]
        log(f"GNN {artifact['gnn_auroc']['mean']:.4f}+-{artifact['gnn_auroc']['sd']:.4f} vs "
            f"XGB {artifact['xgb_auroc']['mean']:.4f}+-{artifact['xgb_auroc']['sd']:.4f} | "
            f"mean diff {pt['mean_diff']:+.4f} CI {pt['ci95']} | t({pt['df']})={pt['t']} P={pt['p_value']}")


if __name__ == "__main__":
    main()
