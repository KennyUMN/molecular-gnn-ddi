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
    if arch == "pharmagnn":
        return PharmaGNNStatic(MolecularGNN_DDI(in_atom_features=24, hidden_dim=hidden_dim,
                                              num_gnn_layers=3, num_substructures=4,
                                              dropout=dropout, edge_dim=None))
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


def run_worker(arch: str, bundle_path: Path, out_dir: Path, seeds: list[int], epochs: int, patience: int, batch_size: int, lr: float,
               splits: tuple[str, ...] = ("cold_start", "scaffold"), suffix: str = "") -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[worker {arch}] device={device} ({gpu_name}) bs={batch_size} lr={lr} epochs={epochs} patience={patience} seeds={seeds}", flush=True)

    bundle = np.load(bundle_path)
    graphs = unpack_graphs(bundle)
    preds_dir = out_dir / "head_to_head_preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"head_to_head_{arch}_structkeyed{suffix}.json"

    results = {}
    for split in splits:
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


# === BEGIN verbatim src/model.py (regenerate: python scripts/build_accel_parity_kernel.py --arch pharmagnn --splits cold_start) ===
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Dynamic Graph Attention Network v2 (GATv2) Layer
# Implements out-of-place message passing for 100% autograd compatibility
# ---------------------------------------------------------------------------
class GATv2Layer(nn.Module):
    def __init__(self, in_dim, out_dim, heads=4, dropout=0.1, edge_dim=None):
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        self.head_dim = out_dim // heads
        self.edge_dim = edge_dim

        self.lin_src = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.att = nn.Parameter(torch.Tensor(1, heads, self.head_dim))
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)

        nn.init.xavier_uniform_(self.lin_src.weight)
        nn.init.xavier_uniform_(self.lin_dst.weight)
        nn.init.xavier_uniform_(self.att)

        # edge_dim=None reproduces the original attention exactly: no parameters
        # are created and edge_attr is ignored even when the batch carries it.
        if edge_dim is not None:
            self.lin_edge = nn.Linear(edge_dim, out_dim, bias=False)
            nn.init.xavier_uniform_(self.lin_edge.weight)

    def forward(self, x, edge_index, edge_attr=None):
        # x: [num_nodes, in_dim]
        # edge_index: [2, num_edges]
        # edge_attr: [num_edges, edge_dim], used only when edge_dim is set
        N = x.size(0)
        h_src = self.lin_src(x).view(N, self.heads, self.head_dim)
        h_dst = self.lin_dst(x).view(N, self.heads, self.head_dim)

        src_nodes, dst_nodes = edge_index[0], edge_index[1]

        # Dynamic attention score: a^T * LeakyReLU(W_src * x_i + W_dst * x_j [+ W_e * e_ij])
        pre_act = h_src[src_nodes] + h_dst[dst_nodes]
        if self.edge_dim is not None and edge_attr is not None:
            pre_act = pre_act + self.lin_edge(edge_attr).view(-1, self.heads, self.head_dim)
        score = self.leaky_relu(pre_act)
        alpha = torch.clamp((score * self.att).sum(dim=-1), -10.0, 10.0) # [E, heads]
        exp_alpha = torch.exp(alpha)

        # Out-of-place scatter_reduce for normalization denominator.
        # include_self=True on a zero-initialised tensor is numerically identical
        # to False (adding zeros) and is the form the ONNX exporter accepts.
        denom_idx = dst_nodes.unsqueeze(1).expand(-1, self.heads)
        denom = torch.zeros(N, self.heads, device=x.device).scatter_reduce(
            0, denom_idx, exp_alpha, reduce="sum", include_self=True
        ) + 1e-9

        norm_alpha = self.dropout(exp_alpha / denom[dst_nodes])
        msg = h_src[src_nodes] * norm_alpha.unsqueeze(-1) # [E, heads, head_dim]

        # Out-of-place scatter_reduce for message aggregation (zeros init, so
        # include_self=True is numerically identical and ONNX-exportable)
        msg_idx = dst_nodes.view(-1, 1, 1).expand(-1, self.heads, self.head_dim)
        out = torch.zeros(N, self.heads, self.head_dim, device=x.device).scatter_reduce(
            0, msg_idx, msg, reduce="sum", include_self=True
        )

        # Isolated nodes (no incoming message: single-atom molecules) fall back to
        # the projected features. Derived from the edge list, not from the tensor
        # shape: a shape comparison yields a SymBool under torch.export and gets
        # baked in as a constant under jit tracing.
        edge_weights = torch.ones(dst_nodes.size(0), dtype=x.dtype, device=x.device)
        in_degree = torch.zeros(N, dtype=x.dtype, device=x.device).index_add(0, dst_nodes, edge_weights)
        isolated = (in_degree == 0).to(out.dtype).unsqueeze(-1)  # [N, 1]
        return out.view(N, self.out_dim) + h_src.view(N, self.out_dim) * isolated

# ---------------------------------------------------------------------------
# Substructure Cluster Pooling Layer
# Groups atom-level embeddings into K functional pharmacophore tokens
# ---------------------------------------------------------------------------
class SubstructurePooler(nn.Module):
    """Groups atom embeddings into K functional pharmacophore tokens.

    tokens[g, k] = sum_i w_ik * h_i / sum_i w_ik  (weighted mean over the atoms
    of molecule g), with w = softmax(assign_lin(h)). Written as matmuls rather
    than scatter_reduce so the token scale stays invariant to atom count and the
    graph survives ONNX export (ScatterND with a reduction is not portable).
    """
    def __init__(self, hidden_dim, num_substructures=4):
        super().__init__()
        self.num_substructures = num_substructures
        self.assign_lin = nn.Linear(hidden_dim, num_substructures)

    def forward(self, h_nodes, batch_mapping, num_graphs):
        # h_nodes: [total_nodes, D]
        # batch_mapping: [total_nodes]
        N, D = h_nodes.shape
        K = self.num_substructures

        # Soft assignment of atoms to K substructure clusters: [N, K]
        assign_weights = F.softmax(self.assign_lin(h_nodes), dim=-1)

        # One-hot molecule membership: [N, B].
        # Built from a comparison rather than F.one_hot because one_hot needs a
        # Python int for its class count, which tracing bakes in as a constant and
        # breaks dynamic batching in the exported graph.
        graph_ids = torch.arange(num_graphs, device=h_nodes.device)
        mask = (batch_mapping.unsqueeze(1) == graph_ids.unsqueeze(0)).to(h_nodes.dtype)
        mask_t = mask.t()  # [B, N]

        weighted = (assign_weights.unsqueeze(-1) * h_nodes.unsqueeze(1)).reshape(N, K * D)
        sums = mask_t @ weighted                                              # [B, K*D]
        counts = (mask_t @ assign_weights).clamp(min=1e-9)                    # [B, K]

        tokens = (sums / counts.unsqueeze(-1).expand(-1, -1, D).reshape(-1, K * D)).view(-1, K, D)
        return tokens, assign_weights

# ---------------------------------------------------------------------------
# Bi-Directional Cross-Attention Layer
# Models chemical interaction between substructure tokens of Drug A and Drug B
# ---------------------------------------------------------------------------
class BiDirectionalCrossAttention(nn.Module):
    """Cross-attention between the substructure tokens of Drug A and Drug B.

    One shared attention module (and one shared norm) serves both directions.
    Two separate modules would make the pair (attn_ab(A,B), attn_ba(B,A)) depend
    on the input order, which breaks f(A,B) == f(B,A) even with a commutative
    fusion head. Sharing is the encoder-side analogue of the Siamese weights.
    """
    def __init__(self, hidden_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, tokens_a, tokens_b):
        # tokens_a: [B, K, D], tokens_b: [B, K, D]
        attended_a, weights_ab = self.attn(tokens_a, tokens_b, tokens_b)
        attended_b, weights_ba = self.attn(tokens_b, tokens_a, tokens_a)

        out_a = self.norm(tokens_a + attended_a)
        out_b = self.norm(tokens_b + attended_b)

        return out_a, out_b, weights_ab, weights_ba

# ---------------------------------------------------------------------------
# Complete Dual-Branch Molecular GNN with Cross-Attention Architecture
# ---------------------------------------------------------------------------
class MolecularGNN_DDI(nn.Module):
    def __init__(self, in_atom_features=24, hidden_dim=64, num_gnn_layers=3, num_substructures=4, dropout=0.15,
                 edge_dim=None, num_interaction_types=0, asymmetric_type_head=False):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_substructures = num_substructures
        # edge_dim=None (default) keeps the shipped architecture and state_dict
        # byte-identical; set it to BOND_FEATURE_DIM to feed bond descriptors
        # into attention.
        self.edge_dim = edge_dim
        # num_interaction_types=0 (default) keeps binary checkpoints byte-identical.
        # Set to 86 for joint Binary + 86-class TDC DrugBank mechanism prediction.
        # Set asymmetric_type_head=True so directional 86-class templates (#Drug1 -> #Drug2)
        # receive order-sensitive [flat_1, flat_2, flat_1*flat_2, flat_1-flat_2] while
        # binary interaction existence remains strictly commutative f(A,B) == f(B,A).
        self.num_interaction_types = int(num_interaction_types or 0)
        self.asymmetric_type_head = bool(asymmetric_type_head)

        # 1. Atom Embedding Projection
        self.atom_proj = nn.Sequential(
            nn.Linear(in_atom_features, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout)
        )

        # 2. Dual-Branch Shared GATv2 Backbone
        self.gnn_layers = nn.ModuleList([
            GATv2Layer(hidden_dim, hidden_dim, heads=4, dropout=dropout, edge_dim=edge_dim)
            for _ in range(num_gnn_layers)
        ])
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_gnn_layers)
        ])

        # 3. Substructure Pharmacophore Pooling
        self.substructure_pooler = SubstructurePooler(hidden_dim, num_substructures=num_substructures)

        # 4. Bi-Directional Cross-Attention
        self.cross_attention = BiDirectionalCrossAttention(hidden_dim, num_heads=4, dropout=dropout)

        # 5. Prediction Head
        # Feature dimension: 2 molecules * num_substructures * hidden_dim
        total_dim = 2 * num_substructures * hidden_dim
        self.classifier = nn.Sequential(
            nn.Linear(total_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1)
        )
        if self.num_interaction_types > 0:
            if self.asymmetric_type_head:
                asym_dim = 4 * num_substructures * hidden_dim
                self.type_classifier = nn.Sequential(
                    nn.Linear(asym_dim, hidden_dim * 2),
                    nn.LayerNorm(hidden_dim * 2),
                    nn.LeakyReLU(0.2),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim * 2, self.num_interaction_types),
                )
            else:
                self.type_classifier = nn.Linear(hidden_dim, self.num_interaction_types)
        else:
            self.type_classifier = None

    def encode_molecular_graph(self, x, edge_index, edge_attr=None):
        h = self.atom_proj(x)
        for gnn, ln in zip(self.gnn_layers, self.layer_norms):
            h_res = h
            h = gnn(h, edge_index, edge_attr)
            h = ln(h + h_res)
            h = F.leaky_relu(h, 0.2)
        return h

    def _encode_pair_representation(self, g1, g2):
        """Encode both molecular graphs through GATv2, substructure pooling, cross-attention, and symmetric fusion."""
        # 1. Encode both graphs via shared GATv2
        # edge_attr is only consulted when the model was built with edge_dim.
        e1 = g1.get('edge_attr') if self.edge_dim is not None else None
        e2 = g2.get('edge_attr') if self.edge_dim is not None else None
        h1 = self.encode_molecular_graph(g1['x'], g1['edge_index'], e1)
        h2 = self.encode_molecular_graph(g2['x'], g2['edge_index'], e2)

        # 2. Extract K substructure tokens per drug: [B, K, D]
        #    Derived from the batch tensor rather than trusting a caller-supplied
        #    count: under DataParallel each replica only sees its shard, and a
        #    full-batch count would build an oversized membership mask.
        num_graphs = g1['batch'].max() + 1
        tokens_1, assign_1 = self.substructure_pooler(h1, g1['batch'], num_graphs)
        tokens_2, assign_2 = self.substructure_pooler(h2, g2['batch'], num_graphs)

        # 3. Bi-Directional Cross-Attention (Inter-Molecular Communication)
        attended_1, attended_2, cross_weights_12, cross_weights_21 = self.cross_attention(tokens_1, tokens_2)

        # 4. Symmetric (commutative) fusion of the interacted pharmacophore tokens.
        # f(A,B) == f(B,A) bitwise: swapping inputs swaps attended_1<->attended_2
        # (same ops, same weights, different order), and both product and
        # abs-difference are commutative. No extra parameters -> total_dim
        # unchanged (2 * K * D).
        flat_1 = attended_1.reshape(num_graphs, -1)
        flat_2 = attended_2.reshape(num_graphs, -1)
        pair_representation = torch.cat([flat_1 * flat_2, torch.abs(flat_1 - flat_2)], dim=-1)
        self._last_asym_pair = torch.cat([flat_1, flat_2, flat_1 * flat_2, flat_1 - flat_2], dim=-1) if self.asymmetric_type_head else None
        return pair_representation, cross_weights_12, assign_1, assign_2, h1, h2

    def extract_pair_embedding(self, g1, g2):
        """Return (h_mol [B, hidden_dim=64], unimodal_logit [B]) at the 64-dim MLP bottleneck.

        `classifier[:6]` runs 512 -> 128 -> LayerNorm -> LeakyReLU -> Dropout -> 64 -> LeakyReLU.
        `classifier[6]` runs 64 -> 1 (the original unimodal head).
        """
        pair_representation, _, _, _, _, _ = self._encode_pair_representation(g1, g2)
        h_mol = self.classifier[:6](pair_representation)
        unimodal_logit = self.classifier[6](h_mol).squeeze(-1)
        return h_mol, unimodal_logit

    def forward(self, g1, g2):
        pair_representation, cross_weights_12, assign_1, assign_2, h1, h2 = (
            self._encode_pair_representation(g1, g2)
        )

        # 5. Classification (shared 64-dim bottleneck `h_mol`)
        h_mol = self.classifier[:6](pair_representation)
        logits = self.classifier[6](h_mol).squeeze(-1)
        prob = torch.sigmoid(logits)

        out = {
            "logits": logits,
            "prob": prob,
            "h_mol": h_mol,
            "cross_weights": cross_weights_12,
            "assign_1": assign_1,
            "assign_2": assign_2,
            "h1": h1,
            "h2": h2
        }
        if self.type_classifier is not None:
            type_in = self._last_asym_pair if (self.asymmetric_type_head and self._last_asym_pair is not None) else h_mol
            type_logits = self.type_classifier(type_in)
            out["type_logits"] = type_logits
            out["type_probs"] = torch.softmax(type_logits, dim=-1)
        return out
# === END verbatim src/model.py ===


class PharmaGNNStatic(nn.Module):
    """Static-batch adapter around the repo MolecularGNN_DDI.

    Exposes the encode_unique_graphs / head / forward_indexed surface that
    run_epoch_static drives for SSI-DDI and GMPNN-CS, so the three architectures
    share one batching path, one optimiser schedule and one device. The maths is
    MolecularGNN_DDI._encode_pair_representation followed by its classifier: GATv2
    encode -> K substructure tokens -> shared bi-directional cross-attention ->
    commutative [product, abs-difference] fusion -> MLP head.
    """

    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def encode_unique_graphs(self, x, ei, b, ng):
        h = self.core.encode_molecular_graph(x, ei, None)
        tokens, _ = self.core.substructure_pooler(h, b, ng)
        return tokens

    def head(self, tok_a, tok_b):
        att_a, att_b, _, _ = self.core.cross_attention(tok_a, tok_b)
        flat_a = att_a.reshape(att_a.size(0), -1)
        flat_b = att_b.reshape(att_b.size(0), -1)
        pair = torch.cat([flat_a * flat_b, torch.abs(flat_a - flat_b)], dim=-1)
        return self.core.classifier(pair).squeeze(-1)

    def forward_indexed(self, x, ei, b, ng, idx_a, idx_b):
        subs = self.encode_unique_graphs(x, ei, b, ng)
        return self.head(subs[idx_a], subs[idx_b])

    def forward(self, x, ei, b, ng, idx_a, idx_b):
        return self.forward_indexed(x, ei, b, ng, idx_a, idx_b)

# Kaggle script kernels take no command line, so the run scope lives here. It is
# whatever --splits the regenerate command above passed; one split per run stays
# inside the session time limit.
DEFAULT_SPLITS = ("cold_start",)


def merge_worker_jsons(arch: str, out_dir: Path, parts: list[Path]) -> dict:
    """Fold per-GPU seed shards of one architecture back into one summary file."""
    merged: dict = {}
    for part in parts:
        if not part.exists():
            continue
        shard = json.loads(part.read_text(encoding="utf-8"))
        for split, by_arch in shard.items():
            block = by_arch[arch]
            tgt = merged.setdefault(split, {}).setdefault(arch, None)
            if tgt is None:
                merged[split][arch] = json.loads(json.dumps(block))
                continue
            tgt["per_seed"].update(block["per_seed"])
            tgt["epochs_run"].update(block["epochs_run"])
            tgt["best_epoch"].update(block["best_epoch"])
            tgt["elapsed_sec"] = max(tgt["elapsed_sec"], block["elapsed_sec"])
    for split, by_arch in merged.items():
        block = by_arch[arch]
        per_seed = {k: block["per_seed"][k] for k in sorted(block["per_seed"], key=int)}
        block["per_seed"] = per_seed
        block["seeds"] = [int(k) for k in per_seed]
        block["per_seed_auroc"] = {s: m["auroc"] for s, m in per_seed.items()}
        block.update({k: v for k, v in summarize_seeds(per_seed).items()})
    path = out_dir / f"head_to_head_{arch}_structkeyed.json"
    path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker_arch", choices=["ssi_ddi", "gmpnn_cs", "pharmagnn"], default=None)
    ap.add_argument("--arch", choices=["ssi_ddi", "gmpnn_cs", "pharmagnn"], default="pharmagnn")
    ap.add_argument("--bundle", default=None)
    ap.add_argument("--out_dir", default="/kaggle/working" if Path("/kaggle/working").exists() else ".")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS), choices=["cold_start", "scaffold"])
    ap.add_argument("--suffix", default="")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    bundle_path = find_bundle(args.bundle)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.worker_arch:
        run_worker(args.worker_arch, bundle_path, out_dir, args.seeds, args.epochs, args.patience,
                   args.batch_size, args.lr, splits=tuple(args.splits), suffix=args.suffix)
        return

    t0 = time.time()
    n_gpus = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)]
    print(f"[coordinator] torch={torch.__version__} n_gpus={n_gpus} gpus={gpu_names} bundle={bundle_path}", flush=True)
    print(f"[coordinator] arch={args.arch} seeds={args.seeds} splits={args.splits}", flush=True)

    lanes = max(n_gpus, 1)
    groups = [args.seeds[i::lanes] for i in range(lanes)]
    groups = [g for g in groups if g]
    common = [
        "--bundle", str(bundle_path),
        "--out_dir", str(out_dir),
        "--epochs", str(args.epochs),
        "--patience", str(args.patience),
        "--batch_size", str(args.batch_size),
        "--lr", str(args.lr),
        "--splits", *args.splits,
    ]

    procs = []
    logs = []
    for gpu, seeds in enumerate(groups):
        suffix = f"_g{gpu}"
        log_path = out_dir / f"worker_{args.arch}{suffix}.log"
        handle = open(log_path, "w", encoding="utf-8")
        cmd = [sys.executable, "-u", os.path.abspath(__file__), "--worker_arch", args.arch,
               "--suffix", suffix, "--seeds", *[str(s) for s in seeds], *common]
        print(f"[coordinator] GPU {gpu} -> {args.arch} seeds={seeds}", flush=True)
        procs.append(subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT,
                                      env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}))
        logs.append((log_path, handle))

    while any(p.poll() is None for p in procs):
        time.sleep(15)
        for log_path, _ in logs:
            if log_path.exists():
                lines = log_path.read_text(encoding="utf-8").strip().splitlines()
                if lines:
                    print(f"  [{log_path.stem}] {lines[-1]}", flush=True)

    rcs = [p.wait() for p in procs]
    for _, handle in logs:
        handle.close()
    for log_path, _ in logs:
        print(f"\n=== FULL LOG {log_path.name} ===", flush=True)
        print(log_path.read_text(encoding="utf-8"), flush=True)

    parts = [out_dir / f"head_to_head_{args.arch}_structkeyed_g{i}.json" for i in range(len(groups))]
    merged = merge_worker_jsons(args.arch, out_dir, parts)
    for split, by_arch in merged.items():
        block = by_arch[args.arch]
        print(f"=== MERGED [{args.arch} | {split}] AUROC={block['auroc']['mean']:.4f} +/- "
              f"{block['auroc']['sd']:.4f} over seeds {block['seeds']} ===", flush=True)
    print(f"[coordinator] worker exit codes={rcs} total={time.time()-t0:.0f}s", flush=True)
    sys.exit(0 if all(rc == 0 for rc in rcs) else 1)


if __name__ == "__main__":
    main()
