"""Why classifier re-training cannot fix the DDI type tail: four parameter-free probes.

`retrain_type_head.py` shows every rebalanced head losing to the shipped one. That
result says cRT fails but not why, so this script tests the mechanism directly on the
cached 64-dim bottleneck. Nothing here trains a classifier on the type labels, so none
of it can be explained by a fitting artifact.

  1. Nearest-class-mean (NCM) on L2-normalised `h_mol`. Class means are the only
     parameters and they come from the training split, so head weight norms, biases
     and class priors are all stripped out. Comparing NCM on train positives against
     NCM on S2 val/test separates two very different diagnoses: high train recall with
     low test recall means rare-type directions memorised training scaffolds that do
     not transfer to unseen drugs, whereas uniformly low recall means `h_mol` never
     held the separability that a rebalanced head would need.

  2. Shipped head row norms against log class frequency. Norm-rebalancing methods
     assume head classes own larger weight vectors. If the correlation is already flat
     or inverted, there is no norm imbalance left to correct.

  3. Singular spectrum and effective rank of the 134,901 x 64 positive feature matrix.
     If the binary BCE objective and post-LeakyReLU clamping collapsed `h_mol` into a
     low-rank cone, 80-way linear separation is dimension-starved whatever the loss.

  4. False-positive routing into the 42 classes that are trainable but absent from the
     evaluation labels. Both macro-F1 conventions are blind here: those classes have
     TP=0 and FN=0, so their F1 is 0 whether the model predicts them never or often.
     This is also why `macro_f1_trainable` carries no information beyond
     `macro_f1_present` -- it is exactly that number times (n_present / n_trainable).

Usage:
    .venv/bin/python diagnose_type_head_limits.py --split cold_start
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evaluate_type_logit_adjustment import BUCKETS, load_model, train_type_counts
from retrain_type_head import cache_embeddings
from src.dataset import NUM_TDC_DDI_TYPES, split_dataset


def log(msg: str) -> None:
    print(msg, flush=True)


def per_bucket_recall(labels: np.ndarray, pred: np.ndarray, counts: np.ndarray) -> dict:
    """Macro recall within each training-frequency bucket.

    Recall is exact under slicing by true label; precision would not be, because a head
    pair mispredicted as a tail class is a tail false positive sitting in a head row.
    """
    out = {}
    for name, lo, hi in BUCKETS:
        classes = [c for c in sorted(set(labels.tolist())) if lo <= counts[c] < hi]
        if not classes:
            out[name] = {"n": 0, "n_classes": 0}
            continue
        recalls = [float((pred[labels == c] == c).mean()) for c in classes]
        out[name] = {
            "n": int(sum(int((labels == c).sum()) for c in classes)),
            "n_classes": len(classes),
            "macro_recall": round(float(np.mean(recalls)), 5),
        }
    return out


def ncm_predict(train_feats: np.ndarray, train_labels: np.ndarray, feats: np.ndarray,
                counts: np.ndarray) -> np.ndarray:
    """Cosine nearest-class-mean over the trainable classes, on L2-normalised features."""
    def unit(a):
        return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)

    trainable = [c for c in range(NUM_TDC_DDI_TYPES) if counts[c] > 0]
    xt = unit(train_feats)
    means = np.zeros((NUM_TDC_DDI_TYPES, train_feats.shape[1]), dtype=np.float64)
    means[:] = -np.inf
    for c in trainable:
        sel = train_labels == c
        means[c] = xt[sel].mean(axis=0) if sel.any() else 0.0
    valid = np.array([c in set(trainable) for c in range(NUM_TDC_DDI_TYPES)])
    m = unit(np.where(np.isfinite(means), means, 0.0))
    sims = unit(feats) @ m.T
    sims[:, ~valid] = -np.inf
    return sims.argmax(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/tdc_drugbank_ddi.csv")
    ap.add_argument("--split", default="cold_start", choices=["random", "scaffold", "cold_start"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cache", default=None, help="npz path to reuse or create the h_mol cache")
    a = ap.parse_args()

    ckpt_path = a.ckpt or os.path.join("runs_kaggle_multiclass", a.split, "best_model.pt")
    out_path = a.out or os.path.join("runs_kaggle_multiclass", a.split, "type_head_limits.json")
    cache_path = a.cache or os.path.join("runs_kaggle_multiclass", a.split, "h_mol_cache.npz")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(a.data)
    train_df, val_df, test_df = split_dataset(df, a.split, require_holdout=True)
    counts = train_type_counts(train_df)
    model = load_model(ckpt_path, device)

    def _file_sig(p: str) -> str:
        st = Path(p).resolve().stat()
        return f"{Path(p).resolve()}:{st.st_size}:{st.st_mtime_ns}"

    expected_meta = json.dumps(
        {"split": a.split, "ckpt": _file_sig(ckpt_path), "data": _file_sig(a.data)},
        sort_keys=True,
    )
    cache = None
    if Path(cache_path).exists():
        z = np.load(cache_path)
        stored_meta = str(z["meta"].item()) if "meta" in z.files else None
        if stored_meta == expected_meta:
            cache = {n: (z[f"{n}_x"], z[f"{n}_y"]) for n in ("train", "val", "test")}
            log(f"[cache] reused {cache_path}")
        else:
            log(f"[cache] stale or unkeyed cache at {cache_path}; rebuilding")
    if cache is None:
        cache = {}
        for name, d in (("train", train_df), ("val", val_df), ("test", test_df)):
            cache[name] = cache_embeddings(model, d, device, 512)
            log(f"[cache] {name}: {cache[name][0].shape}")
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            meta=np.array(expected_meta),
            **{f"{n}_{k}": v for n, (x, y) in cache.items() for k, v in (("x", x), ("y", y))},
        )
        log(f"[cache] wrote {cache_path}")

    report = {"split": a.split, "ckpt": ckpt_path}

    # --- Probe 1: nearest-class-mean -------------------------------------------------
    log("\n=== probe 1: cosine nearest-class-mean on L2-normalised h_mol ===")
    log("  (class means fitted on TRAIN positives; no classifier is trained)")
    tx, ty = cache["train"]
    report["ncm"] = {}
    for name in ("train", "val", "test"):
        f, l = cache[name]
        pred = ncm_predict(tx, ty, f, counts)
        buckets = per_bucket_recall(l, pred, counts)
        entry = {
            "top1": round(float((pred == l).mean()), 5),
            "macro_recall": round(
                float(np.mean([float((pred[l == c] == c).mean()) for c in sorted(set(l.tolist()))])), 5
            ),
            "buckets": buckets,
        }
        report["ncm"][name] = entry
        parts = " | ".join(
            f"{bn:>6} n={buckets[bn]['n']:>6} rec={buckets[bn].get('macro_recall', float('nan')):.4f}"
            for bn, _, _ in BUCKETS
        )
        log(f"  {name:<5} top1={entry['top1']:.4f} macroRec={entry['macro_recall']:.4f}\n      {parts}")

    # --- Probe 2: head row norms vs class frequency ----------------------------------
    log("\n=== probe 2: shipped head row norms vs log class frequency ===")
    W = model.type_classifier.weight.detach().cpu().numpy()
    b = model.type_classifier.bias.detach().cpu().numpy()
    seen = counts > 0
    norms = np.linalg.norm(W, axis=1)
    lc = np.log(np.maximum(counts[seen], 1.0))
    r_norm = float(np.corrcoef(lc, norms[seen])[0, 1])
    r_bias = float(np.corrcoef(lc, b[seen])[0, 1])
    report["head_geometry"] = {
        "pearson_r_rownorm_vs_logcount": round(r_norm, 5),
        "pearson_r_bias_vs_logcount": round(r_bias, 5),
        "rownorm_by_bucket": {},
    }
    log(f"  pearson r(||W_c||, log n_c) = {r_norm:+.4f}   r(b_c, log n_c) = {r_bias:+.4f}")
    for bn, lo, hi in BUCKETS:
        idx = [c for c in range(NUM_TDC_DDI_TYPES) if counts[c] > 0 and lo <= counts[c] < hi]
        mn = round(float(norms[idx].mean()), 5)
        report["head_geometry"]["rownorm_by_bucket"][bn] = {"n_classes": len(idx), "mean_rownorm": mn}
        log(f"  {bn:>6}: {len(idx):>2} classes, mean ||W_c|| = {mn:.4f}, mean b_c = {b[idx].mean():+.4f}")

    # --- Probe 3: effective rank of h_mol --------------------------------------------
    log("\n=== probe 3: singular spectrum of the positive feature matrix ===")
    xc = tx - tx.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(xc, compute_uv=False)
    energy = sv**2 / (sv**2).sum()
    p = energy[energy > 0]
    eff_rank = float(np.exp(-(p * np.log(p)).sum()))
    k90 = int(np.searchsorted(np.cumsum(energy), 0.90) + 1)
    k99 = int(np.searchsorted(np.cumsum(energy), 0.99) + 1)
    report["feature_geometry"] = {
        "shape": list(tx.shape),
        "effective_rank_entropy": round(eff_rank, 4),
        "dims_for_90pct_variance": k90,
        "dims_for_99pct_variance": k99,
        "top5_energy_fraction": [round(float(v), 5) for v in energy[:5]],
        "frac_nonneg_entries": round(float((tx >= 0).mean()), 5),
    }
    log(f"  shape={tx.shape}  effective rank (entropy) = {eff_rank:.2f} of 64")
    log(f"  dims for 90% variance = {k90};  for 99% = {k99}")
    log(f"  top-5 component energy = {[round(float(v), 4) for v in energy[:5]]}")
    log(f"  fraction of non-negative entries = {(tx >= 0).mean():.4f} (LeakyReLU cone check)")

    # --- Probe 4: false positives routed into absent-but-trainable classes -----------
    log("\n=== probe 4: predictions landing in trainable-but-absent classes ===")
    report["absent_class_routing"] = {}
    for name in ("val", "test"):
        f, l = cache[name]
        with torch.no_grad():
            lg = model.type_classifier(torch.from_numpy(f).float().to(device)).cpu()
        pred = lg.argmax(dim=-1).numpy()
        mass = torch.softmax(lg, dim=-1).numpy()
        present = set(l.tolist())
        absent_trainable = [c for c in range(NUM_TDC_DDI_TYPES) if counts[c] > 0 and c not in present]
        n_fp = int(np.isin(pred, absent_trainable).sum())
        report["absent_class_routing"][name] = {
            "n_rows": int(l.shape[0]),
            "n_present_classes": len(present),
            "n_absent_trainable_classes": len(absent_trainable),
            "n_rows_predicted_into_absent": n_fp,
            "frac_rows_predicted_into_absent": round(float(n_fp / max(l.shape[0], 1)), 5),
            "mean_softmax_mass_on_absent": round(float(mass[:, absent_trainable].sum(axis=1).mean()), 5),
            "macro_f1_rescale_factor": round(float(len(present) / int(seen.sum())), 5),
        }
        r = report["absent_class_routing"][name]
        log(
            f"  {name}: {r['n_absent_trainable_classes']} absent-but-trainable classes;"
            f" {n_fp}/{r['n_rows']} rows ({100 * r['frac_rows_predicted_into_absent']:.2f}%)"
            f" predicted into them; mean softmax mass there ="
            f" {r['mean_softmax_mass_on_absent']:.4f}"
        )
        log(
            f"         macro_f1_trainable == macro_f1_present * {r['macro_f1_rescale_factor']:.4f}"
            f"  -> adds no information, and neither sees these false positives"
        )

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(report, indent=2))
    log(f"\n[write] {out_path}")


if __name__ == "__main__":
    main()
