"""Kaggle 2x Tesla T4 head-to-head GNN baseline runner with 100% PharmaGNN protocol parity.

Trains 5 seeds (42..46) of SSI-DDI (GPU 0) and GMPNN-CS (GPU 1) concurrently across
the exact RDKit 2023.09.6 structure-keyed cold_start (255,893 / 2,050 / 3,469) and
scaffold (199,496 / 4,840 / 8,873) splits with exact PharmaGNN hyperparameters:
  - batch_size = 256
  - AdamW(lr=1e-3, weight_decay=1e-4)
  - ReduceLROnPlateau(mode='max', factor=0.5, patience=1) on validation AUROC
  - BCEWithLogitsLoss, gradient norm clip 2.0
  - max_epochs = 60, early_stop patience = 10 on validation AUROC
  - hidden_dim = 64, dropout = 0.15, 24-dim atom features
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def calculate_metrics(y_true: np.ndarray, y_pred_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    y_pred_prob = np.asarray(y_pred_prob)
    y_pred_binary = (y_pred_prob >= threshold).astype(int)
    if len(np.unique(y_true)) < 2:
        raise ValueError(f"degenerate evaluation set: only one class present (n={len(y_true)})")
    return {
        "auroc": float(roc_auc_score(y_true, y_pred_prob)),
        "auprc": float(average_precision_score(y_true, y_pred_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred_binary)),
        "f1": float(f1_score(y_true, y_pred_binary, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred_binary, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred_binary, zero_division=0)),
    }


class FastGATv2Layer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        self.head_dim = out_dim // heads
        self.lin_src = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.att = nn.Parameter(torch.Tensor(1, heads, self.head_dim))
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)
        nn.init.xavier_uniform_(self.lin_src.weight)
        nn.init.xavier_uniform_(self.lin_dst.weight)
        nn.init.xavier_uniform_(self.att)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n_nodes = x.size(0)
        h_src = self.lin_src(x).view(n_nodes, self.heads, self.head_dim)
        h_dst = self.lin_dst(x).view(n_nodes, self.heads, self.head_dim)
        flat_src = h_src.view(n_nodes, self.out_dim)
        if edge_index.numel() == 0:
            return flat_src
        src, dst = edge_index[0], edge_index[1]
        score = self.leaky_relu(h_src[src] + h_dst[dst])
        alpha = torch.clamp((score * self.att).sum(dim=-1), -10.0, 10.0)
        exp_alpha = torch.exp(alpha)
        denom = torch.zeros(n_nodes, self.heads, device=x.device, dtype=x.dtype).index_add(0, dst, exp_alpha) + 1e-9
        norm_alpha = self.dropout(exp_alpha / denom[dst])
        msg = (h_src[src] * norm_alpha.unsqueeze(-1)).reshape(-1, self.out_dim)
        out = torch.zeros(n_nodes, self.out_dim, device=x.device, dtype=x.dtype).index_add(0, dst, msg)
        # Atoms with no incoming edge receive no message, so index_add leaves their
        # row at exactly zero and erases their identity. Fall back to the node's own
        # transformed features, matching the per-node fallback in src/model.py:73-76.
        # The batch-level guard above only fires for an all-edgeless batch, so inside
        # a packed batch a lone atom was silently zeroed.
        ones = torch.ones(dst.size(0), dtype=x.dtype, device=x.device)
        in_degree = torch.zeros(n_nodes, dtype=x.dtype, device=x.device).index_add(0, dst, ones)
        isolated = (in_degree == 0).to(out.dtype).unsqueeze(-1)
        return out + flat_src * isolated


def _attention_pool_fast(h: torch.Tensor, att_lin: nn.Linear, batch_idx: torch.Tensor, num_graphs: int) -> torch.Tensor:
    scores = torch.clamp(att_lin(h).squeeze(-1), -10.0, 10.0)
    exp_s = torch.exp(scores)
    denom = torch.zeros(num_graphs, device=h.device, dtype=h.dtype).index_add(0, batch_idx, exp_s) + 1e-9
    weights = exp_s / denom[batch_idx]
    weighted = h * weights.unsqueeze(-1)
    return torch.zeros(num_graphs, h.size(-1), device=h.device, dtype=h.dtype).index_add(0, batch_idx, weighted)


class CoAttentionPairHead(nn.Module):
    def __init__(self, hidden_dim: int = 64, num_layers: int = 4, dropout: float = 0.15):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.w_att = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.rel_mat = nn.Parameter(torch.empty(hidden_dim, hidden_dim))
        nn.init.xavier_uniform_(self.rel_mat)
        self.layer_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, sub_a: torch.Tensor, sub_b: torch.Tensor) -> torch.Tensor:
        qa = self.w_att(sub_a)
        qb = self.w_att(sub_b)
        scale = math.sqrt(self.hidden_dim)
        gamma = torch.tanh(torch.bmm(qa, qb.transpose(1, 2)) / scale)
        m_sym = 0.5 * (self.rel_mat + self.rel_mat.t())
        bilin = torch.bmm(torch.matmul(sub_a, m_sym), sub_b.transpose(1, 2))
        bilin_score = (gamma * bilin).sum(dim=(1, 2)) / (self.num_layers * self.num_layers)
        w_a = F.softmax(gamma.sum(dim=2), dim=-1)
        w_b = F.softmax(gamma.sum(dim=1), dim=-1)
        u_a = (sub_a * w_a.unsqueeze(-1)).sum(dim=1)
        u_b = (sub_b * w_b.unsqueeze(-1)).sum(dim=1)
        sym_feat = torch.cat([u_a * u_b, torch.abs(u_a - u_b)], dim=-1)
        return bilin_score + self.layer_mlp(sym_feat).squeeze(-1) + self.bias


class SSIDDI(nn.Module):
    def __init__(self, in_dim: int = 24, hidden_dim: int = 64, num_layers: int = 4, heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.num_layers = num_layers
        self.atom_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
        )
        self.gat_layers = nn.ModuleList([
            FastGATv2Layer(hidden_dim, hidden_dim, heads=heads, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.pool_atts = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(num_layers)])
        self.head = CoAttentionPairHead(hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)

    def encode_unique_graphs(self, x: torch.Tensor, edge_index: torch.Tensor, batch_idx: torch.Tensor, num_graphs: int) -> torch.Tensor:
        h = self.atom_proj(x)
        layer_subs = []
        for gat, norm, att in zip(self.gat_layers, self.norms, self.pool_atts):
            h = norm(h + F.elu(gat(h, edge_index)))
            layer_subs.append(_attention_pool_fast(h, att, batch_idx, num_graphs))
        return torch.stack(layer_subs, dim=1)

    def forward_indexed(self, x, edge_index, batch_idx, num_graphs, idx_a, idx_b):
        subs = self.encode_unique_graphs(x, edge_index, batch_idx, num_graphs)
        return self.head(subs[idx_a], subs[idx_b])


class FastGatedMPLayer(nn.Module):
    def __init__(self, hidden_dim: int = 64, dropout: float = 0.15):
        super().__init__()
        self.lin_msg = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_gate = nn.Linear(2 * hidden_dim, hidden_dim)
        self.gru_cell = nn.GRUCell(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, inv_deg: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            # The batched path still runs a learned self-update on an isolated atom
            # (agg is zero, not skipped), so returning h unchanged here made a lone
            # edgeless graph disagree with the same graph inside a packed batch.
            return self.norm(h + self.gru_cell(torch.zeros_like(h), h))
        src, dst = edge_index[0], edge_index[1]
        h_src, h_dst = h[src], h[dst]
        edge_gate = torch.sigmoid(self.lin_gate(torch.cat([h_src, h_dst], dim=-1)))
        msg = self.dropout(edge_gate * self.lin_msg(h_src))
        agg = torch.zeros_like(h).index_add(0, dst, msg) * inv_deg
        return self.norm(h + self.gru_cell(agg, h))


class GMPNNCS(nn.Module):
    def __init__(self, in_dim: int = 24, hidden_dim: int = 64, num_layers: int = 4, dropout: float = 0.15):
        super().__init__()
        self.num_layers = num_layers
        self.atom_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
        )
        self.mp_layers = nn.ModuleList([
            FastGatedMPLayer(hidden_dim=hidden_dim, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.pool_atts = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(num_layers)])
        self.head = CoAttentionPairHead(hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)

    def encode_unique_graphs(self, x: torch.Tensor, edge_index: torch.Tensor, batch_idx: torch.Tensor, num_graphs: int, inv_deg: torch.Tensor) -> torch.Tensor:
        h = self.atom_proj(x)
        layer_subs = []
        for mp, att in zip(self.mp_layers, self.pool_atts):
            h = mp(h, edge_index, inv_deg)
            layer_subs.append(_attention_pool_fast(h, att, batch_idx, num_graphs))
        return torch.stack(layer_subs, dim=1)

    def forward_indexed(self, x, edge_index, batch_idx, num_graphs, idx_a, idx_b, inv_deg=None):
        subs = self.encode_unique_graphs(x, edge_index, batch_idx, num_graphs, inv_deg)
        return self.head(subs[idx_a], subs[idx_b])


def unpack_graphs(bundle: np.lib.npyio.NpzFile) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
    x_all = bundle["x_all"]
    ei_all = bundle["ei_all"]
    x_ptr = bundle["x_ptr"]
    e_ptr = bundle["e_ptr"]
    graphs = []
    for i in range(len(x_ptr) - 1):
        x = torch.from_numpy(x_all[x_ptr[i]:x_ptr[i + 1]].copy())
        ei = torch.from_numpy(ei_all[:, e_ptr[i]:e_ptr[i + 1]].copy())
        graphs.append((x, ei, int(x.size(0))))
    return graphs


def prepare_static_from_arrays(id1_np: np.ndarray, id2_np: np.ndarray, y_np: np.ndarray, graphs: list, device: torch.device) -> dict:
    uniq, inv = np.unique(np.concatenate([id1_np, id2_np]), return_inverse=True)
    n = len(y_np)
    loc_a = torch.from_numpy(inv[:n]).long().to(device)
    loc_b = torch.from_numpy(inv[n:]).long().to(device)
    y_t = torch.from_numpy(y_np.astype(np.float32)).to(device)

    xs, eis, batches = [], [], []
    offset = 0
    for local_idx, gid in enumerate(uniq):
        x, ei, nnodes = graphs[int(gid)]
        xs.append(x)
        if ei.numel() > 0:
            eis.append(ei + offset)
        batches.append(torch.full((nnodes,), local_idx, dtype=torch.long))
        offset += nnodes

    x_cat = torch.cat(xs, dim=0).to(device)
    ei_cat = torch.cat(eis, dim=1).to(device) if eis else torch.empty((2, 0), dtype=torch.long, device=device)
    b_cat = torch.cat(batches, dim=0).to(device)
    deg = torch.zeros(x_cat.size(0), device=device, dtype=x_cat.dtype)
    if ei_cat.numel() > 0:
        deg = deg.index_add(0, ei_cat[1], torch.ones(ei_cat.size(1), device=device, dtype=x_cat.dtype))
    inv_deg = (1.0 / deg.clamp(min=1.0)).unsqueeze(-1)
    return {
        "x": x_cat,
        "ei": ei_cat,
        "b": b_cat,
        "inv_deg": inv_deg,
        "ng": len(uniq),
        "loc_a": loc_a,
        "loc_b": loc_b,
        "y": y_t,
        "y_np": y_np.astype(np.float32),
    }


def run_epoch_static(model: nn.Module, sp: dict, batch_size: int, optimizer, criterion, train: bool, gen: torch.Generator):
    model.train(train)
    n = sp["y"].size(0)
    if not train:
        with torch.no_grad():
            if isinstance(model, GMPNNCS):
                subs = model.encode_unique_graphs(sp["x"], sp["ei"], sp["b"], sp["ng"], sp["inv_deg"])
            else:
                subs = model.encode_unique_graphs(sp["x"], sp["ei"], sp["b"], sp["ng"])
            logits = model.head(subs[sp["loc_a"]], subs[sp["loc_b"]])
            loss = float(criterion(logits, sp["y"]).item())
            probs_np = torch.sigmoid(logits).detach().cpu().numpy()
        metrics = calculate_metrics(sp["y_np"], probs_np)
        metrics["loss"] = loss
        return metrics, sp["y_np"], probs_np

    perm = torch.randperm(n, generator=gen, device="cpu").to(sp["y"].device)
    total_loss_t = torch.zeros((), device=sp["y"].device, dtype=torch.float64)
    probs_gpu = torch.empty(n, device=sp["y"].device, dtype=torch.float32)
    labels_gpu = sp["y"][perm]

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        idx = perm[start:end]
        optimizer.zero_grad(set_to_none=True)
        if isinstance(model, GMPNNCS):
            logits = model.forward_indexed(sp["x"], sp["ei"], sp["b"], sp["ng"], sp["loc_a"][idx], sp["loc_b"][idx], sp["inv_deg"])
        else:
            logits = model.forward_indexed(sp["x"], sp["ei"], sp["b"], sp["ng"], sp["loc_a"][idx], sp["loc_b"][idx])
        loss = criterion(logits, sp["y"][idx])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        total_loss_t += loss.detach().to(torch.float64) * (end - start)
        probs_gpu[start:end] = torch.sigmoid(logits.detach())

    probs_all = probs_gpu.cpu().numpy()
    labels_all = labels_gpu.cpu().numpy()
    metrics = calculate_metrics(labels_all, probs_all)
    metrics["loss"] = float(total_loss_t.item()) / max(n, 1)
    return metrics, labels_all, probs_all


def make_model(arch: str, hidden_dim: int = 64, dropout: float = 0.15) -> nn.Module:
    if arch == "ssi_ddi":
        return SSIDDI(in_dim=24, hidden_dim=hidden_dim, num_layers=4, heads=4, dropout=dropout)
    if arch == "gmpnn_cs":
        return GMPNNCS(in_dim=24, hidden_dim=hidden_dim, num_layers=4, dropout=dropout)
    raise ValueError(f"Unknown arch: {arch}")


def summarize_seeds(per_seed_metrics: dict) -> dict:
    t_crit = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
    out = {}
    for k in ("auroc", "auprc", "accuracy", "f1", "precision", "recall"):
        vals = [m[k] for m in per_seed_metrics.values() if k in m]
        n = len(vals)
        mean = statistics.fmean(vals)
        sd = statistics.stdev(vals) if n > 1 else 0.0
        ci = t_crit.get(n - 1, 1.96) * sd / math.sqrt(n) if n > 1 else 0.0
        out[k] = {"mean": round(mean, 4), "sd": round(sd, 4), "n": n, "ci95_half_width": round(ci, 4)}
    return out


def find_bundle(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
    for root in (Path("/kaggle/input"), Path(".")):
        if root.exists():
            hits = list(root.rglob("structkeyed_h2h_rdkit2023096.npz"))
            if hits:
                return hits[0]
    raise FileNotFoundError("structkeyed_h2h_rdkit2023096.npz not found")


def run_worker(arch: str, bundle_path: Path, out_dir: Path, seeds: list[int], epochs: int, patience: int, batch_size: int, lr: float) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[worker {arch}] device={device} ({gpu_name}) bs={batch_size} lr={lr} epochs={epochs} patience={patience} seeds={seeds}", flush=True)

    bundle = np.load(bundle_path)
    graphs = unpack_graphs(bundle)
    preds_dir = out_dir / "head_to_head_preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"head_to_head_{arch}_structkeyed.json"

    results = {}
    for split in ("cold_start", "scaffold"):
        sp_tr = prepare_static_from_arrays(bundle[f"{split}_train_id1"], bundle[f"{split}_train_id2"], bundle[f"{split}_train_y"], graphs, device)
        sp_va = prepare_static_from_arrays(bundle[f"{split}_val_id1"], bundle[f"{split}_val_id2"], bundle[f"{split}_val_y"], graphs, device)
        sp_te = prepare_static_from_arrays(bundle[f"{split}_test_id1"], bundle[f"{split}_test_id2"], bundle[f"{split}_test_y"], graphs, device)
        print(f"[{arch} | split={split}] train={len(sp_tr['y_np'])} ({sp_tr['ng']} drugs) | val={len(sp_va['y_np'])} | test={len(sp_te['y_np'])}", flush=True)

        per_seed = {}
        epochs_run = {}
        best_epochs = {}
        n_params = None
        t_arch = time.time()

        for seed in seeds:
            set_seed(seed)
            gen = torch.Generator(device="cpu").manual_seed(seed)
            model = make_model(arch, hidden_dim=64, dropout=0.15).to(device)
            n_params = sum(p.numel() for p in model.parameters())
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            # Exact parity with PharmaGNN kaggle_train.py line 140: patience=1
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)
            criterion = nn.BCEWithLogitsLoss()

            best_val = -1.0
            best_ep = 0
            best_state = None
            bad = 0
            ep_used = 0
            t_seed = time.time()

            for ep in range(1, epochs + 1):
                ep_used = ep
                t_ep = time.time()
                tr_m, _, _ = run_epoch_static(model, sp_tr, batch_size, optimizer, criterion, True, gen)
                va_m, _, _ = run_epoch_static(model, sp_va, batch_size, None, criterion, False, gen)
                scheduler.step(va_m["auroc"])
                if ep == 1 or ep % 5 == 0 or va_m["auroc"] > best_val:
                    print(
                        f"  [{arch}|{split}|s{seed}] ep={ep:02d} tr={tr_m['auroc']:.4f} "
                        f"va={va_m['auroc']:.4f} lr={optimizer.param_groups[0]['lr']:.2e} ({time.time()-t_ep:.1f}s)",
                        flush=True,
                    )
                if va_m["auroc"] > best_val:
                    best_val = va_m["auroc"]
                    best_ep = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= patience:
                        break

            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            te_m, y_true, y_prob = run_epoch_static(model, sp_te, batch_size, None, criterion, False, gen)
            per_seed[str(seed)] = {k: round(float(v), 4) for k, v in te_m.items()}
            epochs_run[str(seed)] = ep_used
            best_epochs[str(seed)] = best_ep
            np.savez_compressed(
                preds_dir / f"structkeyed_{arch}_{split}_s{seed}.npz",
                y_true=y_true,
                y_prob=y_prob,
            )
            print(
                f"  => [{arch}|{split}|s{seed}] ep={ep_used:02d} (best={best_ep:02d} val={best_val:.4f}) "
                f"test_auroc={te_m['auroc']:.4f} test_auprc={te_m['auprc']:.4f} ({time.time()-t_seed:.1f}s)",
                flush=True,
            )

        summary = summarize_seeds(per_seed)
        summary["params"] = n_params
        summary["seeds"] = list(seeds)
        summary["epochs_run"] = epochs_run
        summary["best_epoch"] = best_epochs
        summary["protocol"] = {
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": 1e-4,
            "scheduler": "ReduceLROnPlateau(mode=max, factor=0.5, patience=1)",
            "early_stop_patience": patience,
            "max_epochs": epochs,
            "grad_clip": 2.0,
            "rdkit_split_version": "2023.09.6",
            "gpu": gpu_name,
        }
        summary["per_seed"] = per_seed
        summary["per_seed_auroc"] = {s: m["auroc"] for s, m in per_seed.items()}
        summary["train_rows"] = int(len(sp_tr["y_np"]))
        summary["val_rows"] = int(len(sp_va["y_np"]))
        summary["test_rows"] = int(len(sp_te["y_np"]))
        summary["elapsed_sec"] = round(time.time() - t_arch, 1)
        results[split] = {arch: summary}
        out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(
            f"=== SUMMARY [{arch} | {split}] AUROC={summary['auroc']['mean']:.4f} +/- {summary['auroc']['sd']:.4f} "
            f"AUPRC={summary['auprc']['mean']:.4f} +/- {summary['auprc']['sd']:.4f} ({summary['elapsed_sec']}s) ===",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker_arch", choices=["ssi_ddi", "gmpnn_cs"], default=None)
    ap.add_argument("--bundle", default=None)
    ap.add_argument("--out_dir", default="/kaggle/working" if Path("/kaggle/working").exists() else ".")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    bundle_path = find_bundle(args.bundle)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.worker_arch:
        run_worker(args.worker_arch, bundle_path, out_dir, args.seeds, args.epochs, args.patience, args.batch_size, args.lr)
        return

    t0 = time.time()
    n_gpus = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)]
    print(f"[coordinator] torch={torch.__version__} n_gpus={n_gpus} gpus={gpu_names} bundle={bundle_path}", flush=True)

    seed_args = [str(s) for s in args.seeds]
    common = [
        "--bundle", str(bundle_path),
        "--out_dir", str(out_dir),
        "--epochs", str(args.epochs),
        "--patience", str(args.patience),
        "--batch_size", str(args.batch_size),
        "--lr", str(args.lr),
        "--seeds", *seed_args,
    ]

    if n_gpus >= 2:
        print("[coordinator] Launching concurrent 2xT4 workers: GPU 0 -> ssi_ddi, GPU 1 -> gmpnn_cs", flush=True)
        log_ssi = open(out_dir / "worker_ssi_ddi.log", "w", encoding="utf-8")
        log_gmp = open(out_dir / "worker_gmpnn_cs.log", "w", encoding="utf-8")
        p0 = subprocess.Popen(
            [sys.executable, "-u", os.path.abspath(__file__), "--worker_arch", "ssi_ddi", *common],
            stdout=log_ssi, stderr=subprocess.STDOUT,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
        )
        p1 = subprocess.Popen(
            [sys.executable, "-u", os.path.abspath(__file__), "--worker_arch", "gmpnn_cs", *common],
            stdout=log_gmp, stderr=subprocess.STDOUT,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"},
        )
        while p0.poll() is None or p1.poll() is None:
            time.sleep(15)
            for label, lp in (("ssi_ddi", out_dir / "worker_ssi_ddi.log"), ("gmpnn_cs", out_dir / "worker_gmpnn_cs.log")):
                if lp.exists():
                    lines = lp.read_text(encoding="utf-8").strip().splitlines()
                    if lines:
                        print(f"  [{label}] {lines[-1]}", flush=True)
        rc0, rc1 = p0.wait(), p1.wait()
        log_ssi.close()
        log_gmp.close()
        print("\n=== FULL GPU 0 LOG (SSI-DDI) ===", flush=True)
        print((out_dir / "worker_ssi_ddi.log").read_text(encoding="utf-8"), flush=True)
        print("\n=== FULL GPU 1 LOG (GMPNN-CS) ===", flush=True)
        print((out_dir / "worker_gmpnn_cs.log").read_text(encoding="utf-8"), flush=True)
        if rc0 != 0 or rc1 != 0:
            sys.exit(f"Worker failure: rc0={rc0}, rc1={rc1}")
    else:
        print(f"[coordinator] Sequential mode (n_gpus={n_gpus})", flush=True)
        for arch in ("ssi_ddi", "gmpnn_cs"):
            run_worker(arch, bundle_path, out_dir, args.seeds, args.epochs, args.patience, args.batch_size, args.lr)

    meta = {
        "torch_version": torch.__version__,
        "cuda_device_count": n_gpus,
        "gpu_names": gpu_names,
        "elapsed_total_sec": round(time.time() - t0, 1),
        "bundle": str(bundle_path),
    }
    (out_dir / "gpu_run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[coordinator] ALL DONE in {meta['elapsed_total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
