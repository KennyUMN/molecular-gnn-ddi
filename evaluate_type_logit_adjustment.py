"""Frequency-stratified evaluation of the 86-class DDI type head, with post-hoc logit adjustment.

Three things this measures that the training-time metrics in `summary.json` do not:

  1. A majority-class baseline, so `type_top1_acc` can be read against the score
     of always predicting the single most frequent training type.
  2. Head / medium / tail buckets keyed on *training* frequency, so tail collapse
     is visible instead of being averaged away by the head classes.
  3. Post-hoc logit adjustment (Menon et al., ICLR 2021, arXiv:2007.07314):
     subtract `tau * log(train_prior)` from the type logits at inference. `tau` is
     tuned on validation and then applied unchanged to test. The model is not
     retrained, so this reuses an existing checkpoint.

`tau` is swept rather than fixed at 1.0 on purpose. The checkpoint was trained with
dampened inverse-frequency class weights (`compute_class_weights`, power 0.35) and
label smoothing, so its logits already carry a partial prior correction. The residual
prior is not the raw training prior, and sweeping lets validation pick the exponent
instead of assuming one.

The zero-support mask is derived only from training counts, never from evaluation
labels, so it leaks nothing: it removes classes the softmax could never have learned.

Usage:
    .venv/bin/python evaluate_type_logit_adjustment.py --split cold_start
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
from sklearn.metrics import f1_score, recall_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset import (
    NUM_TDC_DDI_TYPES,
    DDIDataset,
    collate_ddi_batch,
    parse_ddi_type_id,
    split_dataset,
)
from src.model import MolecularGNN_DDI

# Negative tau is included deliberately: if the training-time class weights already
# over-corrected the prior, the best inference-time correction points the other way.
# ANALYTIC_TAU is the Bayes-optimal value under weighted cross-entropy alone, where
# weights w_y propto pi_y**-power leave a residual prior of (1 - power) * log(pi_y).
# Label smoothing breaks that derivation, so it is a reference point, not a default.
TAU_GRID = [-0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.25, 1.5]
ANALYTIC_TAU = 0.65  # 1 - weight_power, with the trainer's default weight_power 0.35
# Bucket edges on training examples per class. The tail bound of 100 matches the
# 31 classes below it; 1000 separates the ten mid-frequency classes from the head.
BUCKETS = (("tail", 0, 100), ("medium", 100, 1000), ("head", 1000, 10**9))


def log(msg: str) -> None:
    print(msg, flush=True)


def train_type_counts(train_df: pd.DataFrame) -> np.ndarray:
    counts = np.zeros(NUM_TDC_DDI_TYPES, dtype=np.float64)
    for row in train_df.itertuples():
        tid = parse_ddi_type_id(getattr(row, "description", ""), getattr(row, "interaction", 0))
        if 0 <= tid < NUM_TDC_DDI_TYPES:
            counts[tid] += 1.0
    return counts


def load_model(ckpt_path: str, device) -> MolecularGNN_DDI:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    model = MolecularGNN_DDI(
        in_atom_features=int(cfg.get("in_atom_features", 24)),
        hidden_dim=int(cfg.get("hidden_dim", 64)),
        num_gnn_layers=int(cfg.get("num_gnn_layers", 3)),
        num_substructures=int(cfg.get("num_substructures", 4)),
        dropout=float(cfg.get("dropout", 0.15)),
        edge_dim=cfg.get("edge_dim", None),
        num_interaction_types=int(cfg.get("num_interaction_types", NUM_TDC_DDI_TYPES)),
        asymmetric_type_head=bool(cfg.get("asymmetric_type_head", False)),
    )
    model.load_state_dict(state)
    return model.to(device).eval()


def collect_logits(model, df: pd.DataFrame, device, batch_size: int = 256):
    """Return (logits, labels) for the positive pairs only, as 0-indexed type ids."""
    loader = DataLoader(
        DDIDataset(df), batch_size=batch_size, shuffle=False, collate_fn=collate_ddi_batch
    )
    logits_all, labels_all = [], []
    with torch.no_grad():
        for batch in loader:
            y_type = batch["type_labels"].numpy().astype(np.int64)
            keep = y_type >= 0
            if not keep.any():
                continue
            d1 = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch["d1"].items()}
            d2 = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch["d2"].items()}
            out = model(d1, d2)
            logits_all.append(out["type_logits"].float().cpu().numpy()[keep])
            labels_all.append(y_type[keep])
    if not logits_all:
        raise ValueError("no positive pairs found in this split")
    return np.concatenate(logits_all), np.concatenate(labels_all)


def score(logits: np.ndarray, labels: np.ndarray, counts: np.ndarray, tau: float, mask_zero: bool) -> dict:
    """Apply logit adjustment, then report overall and per-bucket accuracy and macro-F1.

    Macro-F1 is reported under both averaging conventions, because they disagree
    sharply once adjustment widens the set of predicted classes:

      `macro_f1_present` restricts averaging to the classes that occur in `labels`,
      matching `train_multiclass_stage1.py` and therefore `summary.json`. Predicting
      a class that never occurs in the split costs nothing under this convention.

      `macro_f1_union` averages over every class in `labels` or `pred`, so each
      spuriously predicted class enters as an F1 of zero. This is the stricter
      reading and the one that penalises scattering probability across the tail.

      `macro_f1_trainable` fixes the denominator at the 80 classes with non-zero
      training support, which makes it stable across splits where
      `macro_f1_present` is not. It carries no information of its own, though: a
      class absent from `labels` has TP=0 and FN=0, so its F1 is 0 however often
      it is predicted, and the metric reduces exactly to
      `macro_f1_present * n_present / n_trainable` (measured: 0.3458 * 38/80 =
      0.1643 on cold_start test). It is kept because the rescale factor is the
      honest denominator to quote, not because it detects anything new. Neither
      convention sees false positives dumped into the absent classes, so
      `diagnose_type_head_limits.py` counts those separately.

    Per-bucket figures report recall, never F1 or precision. Recall for a class
    depends only on rows whose true label is that class, so restricting to a
    frequency bucket leaves it exact. Precision does not: a head pair mispredicted
    as a tail class is a tail false positive living in a head row, and slicing by
    true label would discard it and inflate apparent tail precision.
    """
    adj = logits.copy()
    if tau != 0.0:
        prior = np.maximum(counts, 1.0) / max(counts.sum(), 1.0)
        adj = adj - tau * np.log(prior)[None, :]
    if mask_zero:
        adj[:, counts == 0] = -np.inf
    pred = adj.argmax(axis=1)
    present = sorted(set(labels.tolist()))
    trainable = sorted(int(i) for i in np.where(counts > 0)[0])

    res = {
        "top1": round(float((pred == labels).mean()), 5),
        "macro_f1_present": round(
            float(f1_score(labels, pred, labels=present, average="macro", zero_division=0)), 5
        ),
        "macro_f1_trainable": round(
            float(f1_score(labels, pred, labels=trainable, average="macro", zero_division=0)), 5
        ),
        "macro_f1_union": round(float(f1_score(labels, pred, average="macro", zero_division=0)), 5),
        "macro_recall_present": round(
            float(recall_score(labels, pred, labels=present, average="macro", zero_division=0)), 5
        ),
        "weighted_f1": round(
            float(f1_score(labels, pred, labels=present, average="weighted", zero_division=0)), 5
        ),
        "n_distinct_predicted": int(len(set(pred.tolist()))),
        "buckets": {},
    }
    for name, lo, hi in BUCKETS:
        in_bucket = np.array([lo <= counts[c] < hi for c in labels])
        n = int(in_bucket.sum())
        if n == 0:
            res["buckets"][name] = {"n": 0}
            continue
        bucket_present = sorted(set(labels[in_bucket].tolist()))
        res["buckets"][name] = {
            "n": n,
            "top1": round(float((pred[in_bucket] == labels[in_bucket]).mean()), 5),
            "macro_recall": round(
                float(
                    recall_score(
                        labels[in_bucket],
                        pred[in_bucket],
                        labels=bucket_present,
                        average="macro",
                        zero_division=0,
                    )
                ),
                5,
            ),
            "n_classes": len(bucket_present),
        }
    return res


def fmt(tag: str, s: dict) -> str:
    b = s["buckets"]
    parts = [
        f"{name:>6} n={b[name]['n']:>4} rec={b[name].get('macro_recall', float('nan')):.4f}"
        for name, _, _ in BUCKETS
    ]
    return (
        f"  {tag:<22} top1={s['top1']:.4f} mF1(train80)={s['macro_f1_trainable']:.4f} "
        f"mF1(present)={s['macro_f1_present']:.4f} mRec={s['macro_recall_present']:.4f} "
        f"nPred={s['n_distinct_predicted']:>2}\n      " + " | ".join(parts)
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/tdc_drugbank_ddi.csv")
    ap.add_argument("--split", default="cold_start", choices=["random", "scaffold", "cold_start"])
    ap.add_argument("--ckpt", default=None, help="defaults to runs_kaggle_multiclass/<split>/best_model.pt")
    ap.add_argument("--out", default=None, help="where to write the JSON report")
    ap.add_argument("--batch_size", type=int, default=256)
    a = ap.parse_args()

    ckpt_path = a.ckpt or os.path.join("runs_kaggle_multiclass", a.split, "best_model.pt")
    out_path = a.out or os.path.join("runs_kaggle_multiclass", a.split, "type_logit_adjustment.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(a.data)
    train_df, val_df, test_df = split_dataset(df, a.split, require_holdout=True)
    counts = train_type_counts(train_df)
    log(
        f"[prior] train positives={int(counts.sum()):,} classes_present={int((counts > 0).sum())}"
        f" zero_support={sorted(int(i) + 1 for i in np.where(counts == 0)[0])}"
    )
    for name, lo, hi in BUCKETS:
        ks = [i for i in range(NUM_TDC_DDI_TYPES) if lo <= counts[i] < hi and counts[i] > 0]
        log(f"[prior] {name:>6} bucket [{lo},{hi if hi < 10**9 else 'inf'}): {len(ks)} classes")

    model = load_model(ckpt_path, device)
    log(f"[model] loaded {ckpt_path} on {device}")

    data = {}
    for name, d in (("val", val_df), ("test", test_df)):
        lg, lb = collect_logits(model, d, device, a.batch_size)
        data[name] = (lg, lb)
        log(f"[logits] {name}: {lg.shape[0]:,} positive pairs, {len(set(lb.tolist()))} classes present")

    # Majority-class baseline: always predict the most frequent training type.
    maj = int(counts.argmax())
    report = {
        "split": a.split,
        "ckpt": ckpt_path,
        "majority_class_1indexed": maj + 1,
        "baselines": {},
        "tau_sweep": {},
        "chosen": {},
    }
    # The zero-feature baseline for top-k is the k most frequent TRAINING classes,
    # not the single majority class repeated. Comparing type_top3_acc against a
    # top-1 baseline overstates the model's top-3 lift by roughly the mass of
    # training classes 2 and 3, which here is about 30 points.
    prior_rank = list(np.argsort(-counts))
    for name, (lg, lb) in data.items():
        b = {
            "n_positive": int(lb.shape[0]),
            "n_classes_present": int(len(set(lb.tolist()))),
            "rows_with_zero_support_type": int(sum(1 for c in lb if counts[c] == 0)),
        }
        for k in (1, 3, 5):
            topk = set(int(c) for c in prior_rank[:k])
            b[f"prior_top{k}"] = round(float(np.mean([int(c) in topk for c in lb])), 5)
        report["baselines"][name] = b
    log("\n=== zero-feature prior baseline (k most frequent TRAINING types) ===")
    log(f"  majority class = type {maj + 1}; prior rank = {[int(c) + 1 for c in prior_rank[:5]]}")
    for name, b in report["baselines"].items():
        log(
            f"  {name}: n_pos={b['n_positive']:,} prior_top1={b['prior_top1']:.4f}"
            f" prior_top3={b['prior_top3']:.4f} prior_top5={b['prior_top5']:.4f}"
            f" classes_present={b['n_classes_present']}"
            f" zero_support_rows={b['rows_with_zero_support_type']}"
        )

    # Did the 6 zero-support classes collapse toward -inf, or did clamping count to 1
    # inside compute_class_weights hand them the largest weights and a smoothing floor?
    zero_idx = np.where(counts == 0)[0]
    log("\n=== probability mass on the 6 zero-support classes ===")
    for name, (lg, _) in data.items():
        p = torch.softmax(torch.from_numpy(lg), dim=-1).numpy()
        report["baselines"][name]["zero_support_mean_prob_mass"] = round(
            float(p[:, zero_idx].sum(axis=1).mean()), 6
        )
        report["baselines"][name]["zero_support_argmax_rows"] = int(
            sum(1 for c in lg.argmax(axis=1) if c in set(int(i) for i in zero_idx))
        )
        log(
            f"  {name}: mean mass on types {[int(i) + 1 for i in zero_idx]}"
            f" = {report['baselines'][name]['zero_support_mean_prob_mass']:.6f}"
            f" (vs uniform {len(zero_idx) / NUM_TDC_DDI_TYPES:.4f});"
            f" rows argmaxing into them = {report['baselines'][name]['zero_support_argmax_rows']}"
        )

    log("\n=== tau sweep on VALIDATION (tau is tuned here only) ===")
    val_lg, val_lb = data["val"]
    for tau in TAU_GRID:
        s = score(val_lg, val_lb, counts, tau, mask_zero=False)
        report["tau_sweep"][f"{tau:g}"] = s
        log(fmt(f"tau={tau:g}", s))

    sweep = report["tau_sweep"]
    best_trainable = max(TAU_GRID, key=lambda t: sweep[f"{t:g}"]["macro_f1_trainable"])
    best_recall = max(TAU_GRID, key=lambda t: sweep[f"{t:g}"]["macro_recall_present"])
    best_top1 = max(TAU_GRID, key=lambda t: sweep[f"{t:g}"]["top1"])
    # Tail recall bought at the cost of collapsing head accuracy is not a real gain,
    # so also select under a hard floor: the largest tau whose top-1 stays within
    # 2 points of the unadjusted model.
    floor = sweep["0"]["top1"] - 0.02
    capped = [t for t in TAU_GRID if sweep[f"{t:g}"]["top1"] >= floor]
    best_capped = max(capped, key=lambda t: sweep[f"{t:g}"]["macro_recall_present"])
    report["chosen_tau"] = {
        "by_macro_f1_trainable": best_trainable,
        "by_macro_recall": best_recall,
        "by_top1": best_top1,
        "by_macro_recall_within_2pt_top1": best_capped,
        "analytic_1_minus_power": ANALYTIC_TAU,
    }
    log(
        f"\n[select] tau* by val: macroF1(trainable)={best_trainable:g}"
        f"  macroRecall={best_recall:g}  top1={best_top1:g}"
        f"  macroRecall|top1>={floor:.4f} -> {best_capped:g}"
        f"  (analytic 1-power={ANALYTIC_TAU:g})"
    )

    log("\n=== TEST, tau fixed from validation ===")
    test_lg, test_lb = data["test"]
    variants = [("baseline tau=0", 0.0, False), ("tau=0 +mask", 0.0, True)]
    seen_tau = {0.0}
    for label, tau in (
        ("macroF1(trainable)", best_trainable),
        ("macroRecall", best_recall),
        ("macroRec|top1 floor", best_capped),
        ("top1", best_top1),
        ("analytic 1-power", ANALYTIC_TAU),
    ):
        if tau not in seen_tau:
            seen_tau.add(tau)
            variants.append((f"{label} tau={tau:g}", tau, False))
    for tag, tau, mask in variants:
        s = score(test_lg, test_lb, counts, tau, mask)
        report["chosen"][tag] = {"tau": tau, "mask_zero_support": mask, **s}
        log(fmt(tag, s))

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(report, indent=2))
    log(f"\n[write] {out_path}")


if __name__ == "__main__":
    main()
