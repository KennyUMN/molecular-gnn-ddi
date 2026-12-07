"""Classifier re-training (cRT) for the 86-class DDI type head on the long tail.

Post-hoc logit adjustment does not help this checkpoint (see
`evaluate_type_logit_adjustment.py`: tau* = 0 under top-1 and under both macro-F1
conventions), because the trainer already applied dampened inverse-frequency class
weights and label smoothing. Fixing the tail therefore has to happen in the
classifier's weights, not in a shift applied to its outputs.

The type head is a single `nn.Linear(64, 86)` reading the frozen 64-dim bottleneck
`h_mol`, so re-training it is cheap in the way Kang et al. (ICLR 2020,
arXiv:1910.09217) describe: freeze the representation, rebalance only the classifier.
`h_mol` is cached once with a single GNN pass, after which every variant trains on the
same 64-dim vectors in seconds. `h_mol` is never modified, so the downstream MIMIC-IV
fusion head that consumes it is unaffected.

Variants compared on identical cached features:
    control    the shipped head, copied, not retrained (sanity anchor)
    instance   plain CE, instance-balanced sampling
    cb_loss    class-balanced loss, effective number of samples (Cui et al., 2019)
    resample   plain CE, class-balanced sampling
    ldam       label-distribution-aware margin (Cao et al., NeurIPS 2019)
    focal_tail tail-aware focal loss, focal modulation x effective-number weights
    drw        deferred re-weighting: plain CE, then cb_loss weights partway through

Usage:
    .venv/bin/python retrain_type_head.py --split cold_start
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evaluate_type_logit_adjustment import (
    BUCKETS,
    load_model,
    score,
    train_type_counts,
)
from src.dataset import (
    NUM_TDC_DDI_TYPES,
    DDIDataset,
    collate_ddi_batch,
    split_dataset,
)

CB_BETA = 0.999  # Cui et al. effective-number beta for cb_loss / drw
FOCAL_BETA = 0.99  # Venkatesh et al. tail-aware focal configuration
FOCAL_GAMMA = 2.0
LDAM_MAX_MARGIN = 0.5
DRW_START_FRAC = 0.6  # fraction of epochs of plain CE before weights switch on


def log(msg: str) -> None:
    print(msg, flush=True)


def effective_number_weights(counts: np.ndarray, beta: float) -> np.ndarray:
    """Cui et al. (2019) class weights: (1 - beta) / (1 - beta**n), mean-normalised."""
    n = np.maximum(counts, 0.0)
    eff = np.where(n > 0, (1.0 - np.power(beta, n)) / (1.0 - beta), 0.0)
    w = np.where(eff > 0, 1.0 / np.maximum(eff, 1e-12), 0.0)
    seen = w > 0
    w[seen] = w[seen] / w[seen].mean()
    return w


def cache_embeddings(model, df: pd.DataFrame, device, batch_size: int = 512):
    """One GNN pass: return (h_mol [N,64], type labels [N]) for positive pairs only."""
    loader = DataLoader(
        DDIDataset(df), batch_size=batch_size, shuffle=False, collate_fn=collate_ddi_batch
    )
    feats, labels = [], []
    with torch.no_grad():
        for batch in loader:
            y = batch["type_labels"].numpy().astype(np.int64)
            keep = y >= 0
            if not keep.any():
                continue
            d1 = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch["d1"].items()}
            d2 = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch["d2"].items()}
            h_mol, _ = model.extract_pair_embedding(d1, d2)
            feats.append(h_mol.float().cpu().numpy()[keep])
            labels.append(y[keep])
    return np.concatenate(feats), np.concatenate(labels)


class LDAMLoss(nn.Module):
    """Cao et al. (NeurIPS 2019): per-class margin proportional to n_c**-0.25."""

    def __init__(self, counts: np.ndarray, max_margin: float, weight: torch.Tensor | None = None):
        super().__init__()
        m = np.where(counts > 0, 1.0 / np.power(np.maximum(counts, 1.0), 0.25), 0.0)
        if m.max() > 0:
            m = m * (max_margin / m.max())
        self.register_buffer("margins", torch.tensor(m, dtype=torch.float32))
        self.weight = weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        adjusted = logits - F.one_hot(target, logits.size(-1)).float() * self.margins[None, :]
        return F.cross_entropy(adjusted, target, weight=self.weight)


def focal_tail_loss(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor,
                    gamma: float) -> torch.Tensor:
    """Tail-aware focal loss: focal modulation times effective-number class weights."""
    logp = F.log_softmax(logits, dim=-1)
    logp_t = logp.gather(1, target[:, None]).squeeze(1)
    p_t = logp_t.exp()
    w_t = weight[target]
    return -(w_t * (1.0 - p_t).pow(gamma) * logp_t).mean()


def train_head(
    variant: str,
    feats: np.ndarray,
    labels: np.ndarray,
    counts: np.ndarray,
    init_state: dict,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    device,
) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)

    # `mlp_*` variants probe capacity rather than balance: if a non-linear head on the
    # same frozen features still cannot beat the shipped linear head, the tail
    # information is absent from `h_mol` and no head-side rebalancing can recover it.
    if variant.startswith("mlp_"):
        head = nn.Sequential(
            nn.Linear(feats.shape[1], 128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(128, NUM_TDC_DDI_TYPES),
        ).to(device)
        loss_kind = variant[len("mlp_"):]
    else:
        head = nn.Linear(feats.shape[1], NUM_TDC_DDI_TYPES).to(device)
        head.load_state_dict(init_state)  # start from the shipped head, not from scratch
        loss_kind = variant

    x = torch.from_numpy(feats).float()
    y = torch.from_numpy(labels).long()
    ds = TensorDataset(x, y)

    if loss_kind == "resample":
        # Class-balanced sampling: each class drawn with probability independent of its size.
        per_class = np.maximum(counts, 1.0)
        sample_w = np.array([1.0 / per_class[c] for c in labels], dtype=np.float64)
        sampler = WeightedRandomSampler(
            torch.from_numpy(sample_w), num_samples=len(labels), replacement=True
        )
        loader = DataLoader(ds, batch_size=batch_size, sampler=sampler)
    else:
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    cb_w = torch.from_numpy(effective_number_weights(counts, CB_BETA)).float().to(device)
    focal_w = torch.from_numpy(effective_number_weights(counts, FOCAL_BETA)).float().to(device)

    if loss_kind == "ldam":
        criterion = LDAMLoss(counts, LDAM_MAX_MARGIN).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    drw_start = int(epochs * DRW_START_FRAC)

    head.train()
    for epoch in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = head(xb)
            if loss_kind in ("instance", "resample"):
                loss = F.cross_entropy(logits, yb)
            elif loss_kind == "cb_loss":
                loss = F.cross_entropy(logits, yb, weight=cb_w)
            elif loss_kind == "drw":
                loss = F.cross_entropy(logits, yb, weight=cb_w if epoch >= drw_start else None)
            elif loss_kind == "ldam":
                loss = criterion(logits, yb)
            elif loss_kind == "focal_tail":
                loss = focal_tail_loss(logits, yb, focal_w, FOCAL_GAMMA)
            else:
                raise ValueError(f"unknown loss {loss_kind!r} in variant {variant!r}")
            opt.zero_grad()
            loss.backward()
            opt.step()
    head.eval()
    return head


def head_logits(head: nn.Module, feats: np.ndarray, device) -> np.ndarray:
    with torch.no_grad():
        return head(torch.from_numpy(feats).float().to(device)).float().cpu().numpy()


def fmt(tag: str, s: dict) -> str:
    b = s["buckets"]
    parts = [
        f"{n:>6} n={b[n]['n']:>4} rec={b[n].get('macro_recall', float('nan')):.4f}"
        for n, _, _ in BUCKETS
    ]
    return (
        f"  {tag:<11} top1={s['top1']:.4f} mF1(train80)={s['macro_f1_trainable']:.4f} "
        f"mF1(present)={s['macro_f1_present']:.4f} mRec={s['macro_recall_present']:.4f} "
        f"nPred={s['n_distinct_predicted']:>2}\n      " + " | ".join(parts)
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/tdc_drugbank_ddi.csv")
    ap.add_argument("--split", default="cold_start", choices=["random", "scaffold", "cold_start"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument(
        "--variants",
        nargs="+",
        default=["instance", "resample", "cb_loss", "ldam", "focal_tail", "drw"],
    )
    a = ap.parse_args()

    ckpt_path = a.ckpt or os.path.join("runs_kaggle_multiclass", a.split, "best_model.pt")
    out_path = a.out or os.path.join("runs_kaggle_multiclass", a.split, "type_head_crt.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(a.data)
    train_df, val_df, test_df = split_dataset(df, a.split, require_holdout=True)
    counts = train_type_counts(train_df)
    model = load_model(ckpt_path, device)
    init_state = {k: v.clone() for k, v in model.type_classifier.state_dict().items()}
    log(f"[model] {ckpt_path} on {device}; type head = {tuple(init_state['weight'].shape)}")

    cache = {}
    for name, d in (("train", train_df), ("val", val_df), ("test", test_df)):
        f, l = cache_embeddings(model, d, device, a.batch_size)
        cache[name] = (f, l)
        log(f"[cache] {name}: {f.shape[0]:,} positives x {f.shape[1]}-dim, {len(set(l.tolist()))} classes")

    report = {"split": a.split, "ckpt": ckpt_path, "epochs": a.epochs, "seeds": a.seeds,
              "variants": {}}

    # Control: the shipped head, untouched. Confirms the cache reproduces the
    # published metrics, so any later difference comes from retraining and not
    # from a mismatch between cached features and the live forward pass.
    log("\n=== control: shipped head, not retrained ===")
    for sname in ("val", "test"):
        f, l = cache[sname]
        s = score(head_logits(model.type_classifier, f, device), l, counts, 0.0, False)
        report["variants"].setdefault("control", {})[sname] = s
        log(fmt(f"control/{sname}", s))

    for variant in a.variants:
        log(f"\n=== {variant} ({len(a.seeds)} seeds) ===")
        per_seed = {"val": [], "test": []}
        for seed in a.seeds:
            head = train_head(
                variant, cache["train"][0], cache["train"][1], counts, init_state,
                a.epochs, a.lr, a.batch_size, seed, device,
            )
            for sname in ("val", "test"):
                f, l = cache[sname]
                per_seed[sname].append(score(head_logits(head, f, device), l, counts, 0.0, False))
        entry = {}
        for sname in ("val", "test"):
            runs = per_seed[sname]
            agg = {}
            for key in ("top1", "macro_f1_trainable", "macro_f1_present", "macro_recall_present"):
                vals = [r[key] for r in runs]
                agg[key] = round(float(np.mean(vals)), 5)
                agg[f"{key}_std"] = round(float(np.std(vals)), 5)
            agg["n_distinct_predicted"] = int(np.mean([r["n_distinct_predicted"] for r in runs]))
            agg["buckets"] = {
                bn: {
                    "n": runs[0]["buckets"][bn]["n"],
                    "macro_recall": round(
                        float(np.mean([r["buckets"][bn].get("macro_recall", 0.0) for r in runs])), 5
                    ),
                }
                for bn, _, _ in BUCKETS
            }
            entry[sname] = agg
            log(fmt(f"{variant}/{sname}", agg))
        report["variants"][variant] = entry

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(report, indent=2))
    log(f"\n[write] {out_path}")


if __name__ == "__main__":
    main()
