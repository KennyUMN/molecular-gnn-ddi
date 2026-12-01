"""Stage 1 Multi-Class (86 TDC DrugBank DDI Types) + Binary Dual-Head Trainer.

Trains MolecularGNN_DDI(..., num_interaction_types=86) jointly on:
  - Binary interaction detection (BCEWithLogitsLoss over all pairs)
  - 86-class pharmacological mechanism classification (temperature-dampened
    class-weighted CrossEntropyLoss with label smoothing over positive pairs)

Both heads share the exact 64-dim MLP bottleneck (`classifier[:6]`), so the
frozen 64-dim molecular embedding (`h_mol`) carries rich 86-class mechanism
knowledge downstream into the MIMIC-IV Multimodal Fusion Head.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset import (
    BOND_FEATURE_DIM,
    DDIDataset,
    NUM_TDC_DDI_TYPES,
    collate_ddi_batch,
    parse_ddi_type_id,
    smiles_to_graph,
    split_dataset,
)
from src.model import MolecularGNN_DDI
from src.utils import calculate_metrics, get_device, set_seed


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_loader(df, graph_cache, batch_size, shuffle, workers):
    ds = DDIDataset(df)
    ds.graph_cache = graph_cache
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_ddi_batch,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=torch.cuda.is_available(),
    )


def to_device(batch, device):
    def move(g):
        return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in g.items()}

    return (
        move(batch["d1"]),
        move(batch["d2"]),
        batch["labels"].to(device, non_blocking=True),
        batch["type_labels"].to(device, non_blocking=True),
    )


def compute_class_weights(train_df: pd.DataFrame, power: float = 0.35, clip_max: float = 8.0) -> torch.Tensor:
    """Dampened inverse-frequency class weights over 86 positive DDI types."""
    counts = np.zeros(NUM_TDC_DDI_TYPES, dtype=np.float64)
    for row in train_df.itertuples():
        tid = parse_ddi_type_id(getattr(row, "description", ""), getattr(row, "interaction", 0))
        if 0 <= tid < NUM_TDC_DDI_TYPES:
            counts[tid] += 1.0
    total = max(counts.sum(), 1.0)
    raw = np.where(counts > 0, (total / (NUM_TDC_DDI_TYPES * np.maximum(counts, 1.0))) ** power, 1.0)
    raw = np.clip(raw, 0.25, clip_max)
    raw = raw / max(raw.mean(), 1e-8)
    return torch.tensor(raw, dtype=torch.float32)


def run_epoch(
    model,
    loader,
    optimizer,
    bin_criterion,
    type_criterion,
    type_loss_weight: float,
    device,
    train: bool,
    max_steps: int = 0,
):
    model.train(train)
    total_loss = 0.0
    total_bin_loss = 0.0
    total_type_loss = 0.0
    n_total = 0
    n_pos_seen = 0

    bin_preds, bin_labels = [], []
    pos_true, pos_top1, pos_top3_hits, pos_top5_hits = [], [], 0, 0
    joint_true, joint_pred = [], []

    for step, batch in enumerate(loader, start=1):
        d1, d2, y_bin, y_type = to_device(batch, device)
        pos_mask = y_type >= 0
        with torch.set_grad_enabled(train):
            out = model(d1, d2)
            loss_bin = bin_criterion(out["logits"], y_bin)
            if pos_mask.any():
                loss_type = type_criterion(out["type_logits"][pos_mask], y_type[pos_mask])
            else:
                loss_type = out["type_logits"].sum() * 0.0
            loss = loss_bin + type_loss_weight * loss_type
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

        bs = y_bin.size(0)
        total_loss += loss.item() * bs
        total_bin_loss += loss_bin.item() * bs
        if pos_mask.any():
            np_bs = int(pos_mask.sum().item())
            total_type_loss += loss_type.item() * np_bs
            n_pos_seen += np_bs

        probs = out["prob"].detach().float().cpu().numpy()
        yb_np = y_bin.detach().cpu().numpy()
        yt_np = y_type.detach().cpu().numpy()
        tl_cpu = out["type_logits"].detach().float().cpu()

        bin_preds.extend(probs.tolist())
        bin_labels.extend(yb_np.tolist())

        # Joint 87-class prediction: 0 = No Interaction, 1..86 = predicted TDC type
        top1_all = tl_cpu.argmax(dim=-1).numpy()
        j_true = np.where(yt_np >= 0, yt_np + 1, 0)
        j_pred = np.where(probs >= 0.5, top1_all + 1, 0)
        joint_true.extend(j_true.tolist())
        joint_pred.extend(j_pred.tolist())

        # Positive-only 86-class mechanism metrics
        pos_idx = np.where(yt_np >= 0)[0]
        if len(pos_idx) > 0:
            sub_logits = tl_cpu[pos_idx]
            sub_true = yt_np[pos_idx]
            top5 = torch.topk(sub_logits, k=min(5, sub_logits.size(-1)), dim=-1).indices.numpy()
            pos_true.extend(sub_true.tolist())
            pos_top1.extend(top5[:, 0].tolist())
            pos_top3_hits += int(np.any(top5[:, :3] == sub_true[:, None], axis=1).sum())
            pos_top5_hits += int(np.any(top5[:, :5] == sub_true[:, None], axis=1).sum())

        n_total += bs
        if max_steps and step >= max_steps:
            break

    metrics = calculate_metrics(bin_labels, bin_preds)
    metrics["loss"] = round(total_loss / max(n_total, 1), 5)
    metrics["bin_loss"] = round(total_bin_loss / max(n_total, 1), 5)
    metrics["type_loss"] = round(total_type_loss / max(n_pos_seen, 1), 5)
    metrics["brier"] = round(float(brier_score_loss(bin_labels, bin_preds)), 5)

    if pos_true:
        present = sorted(set(pos_true))
        metrics["n_pos"] = len(pos_true)
        metrics["n_present_classes"] = len(present)
        metrics["type_top1_acc"] = round(float(accuracy_score(pos_true, pos_top1)), 5)
        metrics["type_top3_acc"] = round(float(pos_top3_hits / len(pos_true)), 5)
        metrics["type_top5_acc"] = round(float(pos_top5_hits / len(pos_true)), 5)
        metrics["type_micro_f1"] = round(float(f1_score(pos_true, pos_top1, average="micro", zero_division=0)), 5)
        metrics["type_macro_f1"] = round(
            float(f1_score(pos_true, pos_top1, labels=present, average="macro", zero_division=0)), 5
        )
        metrics["type_weighted_f1"] = round(
            float(f1_score(pos_true, pos_top1, labels=present, average="weighted", zero_division=0)), 5
        )
    else:
        for k in ("type_top1_acc", "type_top3_acc", "type_top5_acc", "type_micro_f1", "type_macro_f1", "type_weighted_f1"):
            metrics[k] = 0.0
        metrics["n_pos"] = 0
        metrics["n_present_classes"] = 0

    present_j = sorted(set(joint_true))
    metrics["joint87_acc"] = round(float(accuracy_score(joint_true, joint_pred)), 5)
    metrics["joint87_macro_f1"] = round(
        float(f1_score(joint_true, joint_pred, labels=present_j, average="macro", zero_division=0)), 5
    )
    metrics["joint87_weighted_f1"] = round(
        float(f1_score(joint_true, joint_pred, labels=present_j, average="weighted", zero_division=0)), 5
    )
    metrics["selection_score"] = round(
        0.5 * float(metrics["auroc"]) + 0.3 * float(metrics["type_top1_acc"]) + 0.2 * float(metrics["type_macro_f1"]),
        5,
    )
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Stage 1 MolecularGNN_DDI with Binary + 86-Class DDI Head")
    ap.add_argument("--data", default="data/tdc_drugbank_ddi.csv")
    ap.add_argument("--split", default="cold_start", choices=["random", "scaffold", "cold_start"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--hidden_dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--type_loss_weight", type=float, default=0.5)
    ap.add_argument("--weight_power", type=float, default=0.35)
    ap.add_argument("--label_smoothing", type=float, default=0.05)
    ap.add_argument("--edge_features", action="store_true")
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--out", default="runs_multiclass/cold_start")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(a.seed)
    device = get_device()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    log(f"device={device} gpus={torch.cuda.device_count()} split={a.split} seed={a.seed}")

    df = pd.read_csv(a.data)
    train_df, val_df, test_df = split_dataset(df, a.split, require_holdout=True)
    log(f"split[{a.split}] train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    t0 = time.time()
    graph_cache = {}
    for s in pd.unique(pd.concat([df.drug1_smiles, df.drug2_smiles])):
        try:
            graph_cache[s] = smiles_to_graph(s)
        except ValueError:
            pass
    log(f"graph cache: {len(graph_cache)} unique drugs in {time.time() - t0:.1f}s")

    train_loader = make_loader(train_df, graph_cache, a.batch_size, True, a.workers)
    val_loader = make_loader(val_df, graph_cache, a.batch_size, False, a.workers)
    test_loader = make_loader(test_df, graph_cache, a.batch_size, False, a.workers)

    edge_dim = BOND_FEATURE_DIM if a.edge_features else None
    config = {
        "in_atom_features": 24,
        "hidden_dim": a.hidden_dim,
        "num_gnn_layers": a.layers,
        "num_substructures": 4,
        "dropout": a.dropout,
        "edge_dim": edge_dim,
        "num_interaction_types": NUM_TDC_DDI_TYPES,
    }
    model = MolecularGNN_DDI(**config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"params={n_params} (86-class dual-head on 64-dim bottleneck)")

    class_weights = compute_class_weights(train_df, power=a.weight_power).to(device)
    bin_criterion = nn.BCEWithLogitsLoss()
    type_criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=a.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_score = -1.0
    best_path = out_dir / "best_model.pt"
    bad = 0
    history = []

    for epoch in range(1, a.epochs + 1):
        t = time.time()
        tr = run_epoch(model, train_loader, optimizer, bin_criterion, type_criterion, a.type_loss_weight, device, True, a.max_steps)
        va = run_epoch(model, val_loader, None, bin_criterion, type_criterion, a.type_loss_weight, device, False, a.max_steps)
        scheduler.step(va["selection_score"])
        dt = time.time() - t
        log(
            f"ep {epoch:02d} ({dt:.0f}s) | tr_loss={tr['loss']:.4f} va_loss={va['loss']:.4f} | "
            f"va_auroc={va['auroc']:.4f} va_top1={va['type_top1_acc']:.4f} va_top3={va['type_top3_acc']:.4f} "
            f"va_macF1={va['type_macro_f1']:.4f} j87_acc={va['joint87_acc']:.4f} score={va['selection_score']:.4f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )
        history.append({"epoch": epoch, "train": tr, "val": va, "seconds": round(dt, 1)})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        if va["selection_score"] > best_score:
            best_score = va["selection_score"]
            bad = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "split": a.split,
                    "seed": a.seed,
                    "epoch": epoch,
                    "val_metrics": va,
                },
                best_path,
            )
            log(f"  -> new best score={best_score:.4f} saved to {best_path}")
        else:
            bad += 1
            if bad >= a.patience:
                log(f"early stop at epoch {epoch} (patience={a.patience})")
                break

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    test = run_epoch(model, test_loader, None, bin_criterion, type_criterion, a.type_loss_weight, device, False, a.max_steps)
    log(
        f"TEST[{a.split}] auroc={test['auroc']:.4f} auprc={test['auprc']:.4f} "
        f"top1={test['type_top1_acc']:.4f} top3={test['type_top3_acc']:.4f} top5={test['type_top5_acc']:.4f} "
        f"macF1={test['type_macro_f1']:.4f} wF1={test['type_weighted_f1']:.4f} "
        f"j87_acc={test['joint87_acc']:.4f} j87_wF1={test['joint87_weighted_f1']:.4f}"
    )

    summary = {
        "split": a.split,
        "seed": a.seed,
        "config": config,
        "n_params": n_params,
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "best_epoch": ckpt["epoch"],
        "val": ckpt["val_metrics"],
        "test": test,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    # Also persist test metrics inside checkpoint for self-contained serving
    ckpt["test_metrics"] = test
    torch.save(ckpt, best_path)
    log(f"DONE -> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
