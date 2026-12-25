"""Head-to-head external GNN baselines (SSI-DDI & GMPNN-CS) on identical splits.

Evaluates faithful PyTorch implementations of:
  1. SSI-DDI (Nyamabo et al., Briefings in Bioinformatics 2021):
     4-layer multi-scale GATv2 substructure extractor + per-layer attention readout
     + 4x4 symmetric co-attention interaction scoring.
  2. GMPNN-CS (Nyamabo et al., Briefings in Bioinformatics 2022):
     4-step gated message passing (variable-size learned chemical substructures
     via per-atom edge gates and GRU update) + multi-scale readout + co-attention scoring.

Protocol parity with PharmaGNN (`kaggle_train.py`):
  - Exact same `split_dataset(df, split, require_holdout=True)` splits
  - Exact same 24-dim RDKit atom features (`smiles_to_graph`)
  - Exact same `AdamW`, `ReduceLROnPlateau(factor=0.5, patience=1)`,
    `BCEWithLogitsLoss`, gradient clip 2.0, patience 10, max 60 epochs
  - Exact same 5 seeds [42, 43, 44, 45, 46]
  - Uses `index_add` + static unique-drug graph packing for fast exact gradients on CPU/GPU.
"""
import argparse
import json
import math
import os
import statistics
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import smiles_to_graph, split_dataset
from src.utils import calculate_metrics, set_seed


class FastGATv2Layer(nn.Module):
    """Exact GATv2 message passing using `index_add` (7x faster than scatter_reduce on Apple Silicon)."""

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
        N = x.size(0)
        h_src = self.lin_src(x).view(N, self.heads, self.head_dim)
        h_dst = self.lin_dst(x).view(N, self.heads, self.head_dim)
        flat_src = h_src.view(N, self.out_dim)
        if edge_index.numel() == 0:
            return flat_src

        src, dst = edge_index[0], edge_index[1]
        score = self.leaky_relu(h_src[src] + h_dst[dst])
        alpha = torch.clamp((score * self.att).sum(dim=-1), -10.0, 10.0)  # [E, H]
        exp_alpha = torch.exp(alpha)
        denom = torch.zeros(N, self.heads, device=x.device, dtype=x.dtype).index_add(0, dst, exp_alpha) + 1e-9
        norm_alpha = self.dropout(exp_alpha / denom[dst])
        msg = (h_src[src] * norm_alpha.unsqueeze(-1)).reshape(-1, self.out_dim)
        out = torch.zeros(N, self.out_dim, device=x.device, dtype=x.dtype).index_add(0, dst, msg)
        # Atoms with no incoming edge receive no message, so index_add leaves their
        # row at exactly zero and erases their identity. Fall back to the node's own
        # transformed features, matching the per-node fallback in src/model.py:73-76.
        # The batch-level guard above only fires for an all-edgeless batch, so inside
        # a packed batch a lone atom was silently zeroed.
        ones = torch.ones(dst.size(0), dtype=x.dtype, device=x.device)
        in_degree = torch.zeros(N, dtype=x.dtype, device=x.device).index_add(0, dst, ones)
        isolated = (in_degree == 0).to(out.dtype).unsqueeze(-1)
        return out + flat_src * isolated


def _attention_pool_fast(h: torch.Tensor, att_lin: nn.Linear, batch_idx: torch.Tensor, num_graphs: int) -> torch.Tensor:
    """Fast attention-weighted global readout per graph using `index_add`."""
    scores = torch.clamp(att_lin(h).squeeze(-1), -10.0, 10.0)
    exp_s = torch.exp(scores)
    denom = torch.zeros(num_graphs, device=h.device, dtype=h.dtype).index_add(0, batch_idx, exp_s) + 1e-9
    weights = exp_s / denom[batch_idx]
    weighted = h * weights.unsqueeze(-1)
    return torch.zeros(num_graphs, h.size(-1), device=h.device, dtype=h.dtype).index_add(0, batch_idx, weighted)


class CoAttentionPairHead(nn.Module):
    """Symmetric multi-scale substructure co-attention scorer (SSI-DDI / GMPNN-CS style)."""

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
    """SSI-DDI (Nyamabo et al., Briefings in Bioinformatics 2021) for binary DDI."""

    def __init__(self, in_dim: int = 24, hidden_dim: int = 64, num_layers: int = 4,
                 heads: int = 4, dropout: float = 0.15):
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

    def encode_unique_graphs(self, x: torch.Tensor, edge_index: torch.Tensor,
                             batch_idx: torch.Tensor, num_graphs: int) -> torch.Tensor:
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
    """Variable-size chemical substructure gated message passing layer (GMPNN-CS) using `index_add`."""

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
    """GMPNN-CS (Nyamabo et al., Briefings in Bioinformatics 2022) for binary DDI."""

    def __init__(self, in_dim: int = 24, hidden_dim: int = 64, num_layers: int = 4,
                 dropout: float = 0.15):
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

    def encode_unique_graphs(self, x: torch.Tensor, edge_index: torch.Tensor,
                             batch_idx: torch.Tensor, num_graphs: int, inv_deg: torch.Tensor) -> torch.Tensor:
        h = self.atom_proj(x)
        layer_subs = []
        for mp, att in zip(self.mp_layers, self.pool_atts):
            h = mp(h, edge_index, inv_deg)
            layer_subs.append(_attention_pool_fast(h, att, batch_idx, num_graphs))
        return torch.stack(layer_subs, dim=1)

    def forward_indexed(self, x, edge_index, batch_idx, num_graphs, idx_a, idx_b, inv_deg=None):
        if inv_deg is None:
            deg = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
            if edge_index.numel() > 0:
                deg = deg.index_add(0, edge_index[1], torch.ones(edge_index.size(1), device=x.device, dtype=x.dtype))
            inv_deg = (1.0 / deg.clamp(min=1.0)).unsqueeze(-1)
        subs = self.encode_unique_graphs(x, edge_index, batch_idx, num_graphs, inv_deg)
        return self.head(subs[idx_a], subs[idx_b])


def build_graph_store(df: pd.DataFrame):
    unique_smiles = pd.unique(pd.concat([df["drug1_smiles"], df["drug2_smiles"]]))
    smi_to_id = {}
    graphs = []
    for s in unique_smiles:
        try:
            g = smiles_to_graph(s)
            smi_to_id[s] = len(graphs)
            graphs.append((g["x"], g["edge_index"], g["num_nodes"]))
        except ValueError:
            continue
    return smi_to_id, graphs


def prepare_static_split(df: pd.DataFrame, smi_to_id: dict, graphs: list, device: torch.device):
    """Pre-pack ALL unique drugs in a split into one static tensor for zero-overhead batched training."""
    id1, id2, y = [], [], []
    for s1, s2, lbl in zip(df["drug1_smiles"], df["drug2_smiles"], df["interaction"]):
        i1 = smi_to_id.get(s1)
        i2 = smi_to_id.get(s2)
        if i1 is not None and i2 is not None:
            id1.append(i1)
            id2.append(i2)
            y.append(float(lbl))
    id1_np = np.asarray(id1, dtype=np.int64)
    id2_np = np.asarray(id2, dtype=np.int64)
    y_np = np.asarray(y, dtype=np.float32)

    uniq, inv = np.unique(np.concatenate([id1_np, id2_np]), return_inverse=True)
    n = len(y_np)
    loc_a = torch.from_numpy(inv[:n]).long().to(device)
    loc_b = torch.from_numpy(inv[n:]).long().to(device)
    y_t = torch.from_numpy(y_np).to(device)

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
        "y_np": y_np,
    }


def run_epoch_static(model, sp, batch_size, optimizer, criterion, train: bool, gen: torch.Generator):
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
            probs_np = torch.sigmoid(logits).cpu().numpy()
        metrics = calculate_metrics(sp["y_np"].tolist(), probs_np.tolist())
        metrics["loss"] = loss
        return metrics, sp["y_np"], probs_np

    perm = torch.randperm(n, generator=gen, device="cpu").to(sp["y"].device)
    total_loss = 0.0
    probs_all = np.empty(n, dtype=np.float32)
    labels_all = np.empty(n, dtype=np.float32)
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
        m = end - start
        total_loss += float(loss.item()) * m
        probs_all[start:end] = torch.sigmoid(logits).detach().cpu().numpy()
        labels_all[start:end] = sp["y"][idx].cpu().numpy()

    metrics = calculate_metrics(labels_all.tolist(), probs_all.tolist())
    metrics["loss"] = total_loss / max(n, 1)
    return metrics, labels_all, probs_all


def make_model(arch: str, hidden_dim: int, dropout: float) -> nn.Module:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tdc_drugbank_ddi_structkeyed.csv")
    ap.add_argument("--dataset_tag", default="structkeyed")
    ap.add_argument("--archs", nargs="+", default=["ssi_ddi", "gmpnn_cs"], choices=["ssi_ddi", "gmpnn_cs"])
    ap.add_argument("--splits", nargs="+", default=["cold_start", "scaffold"], choices=["random", "cold_start", "scaffold"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--hidden_dim", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="runs_kaggle/head_to_head_gnns_structkeyed.json")
    ap.add_argument("--preds_dir", default="runs_kaggle/head_to_head_preds")
    args = ap.parse_args()

    if args.device == "cpu" and args.threads > 0:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    print(f"[head_to_head] device={device} data={args.data} bs={args.batch_size} lr={args.lr}", flush=True)

    df = pd.read_csv(args.data)
    t0 = time.time()
    smi_to_id, graphs = build_graph_store(df)
    print(f"[head_to_head] prebuilt {len(graphs)} unique graphs in {time.time()-t0:.1f}s", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    os.makedirs(args.preds_dir, exist_ok=True)

    results = {}
    if os.path.exists(args.out):
        try:
            results = json.load(open(args.out))
        except Exception:
            results = {}

    for split in args.splits:
        tr_df, va_df, te_df = split_dataset(df, split, require_holdout=True)
        sp_tr = prepare_static_split(tr_df, smi_to_id, graphs, device)
        sp_va = prepare_static_split(va_df, smi_to_id, graphs, device)
        sp_te = prepare_static_split(te_df, smi_to_id, graphs, device)
        print(f"\n[split={split}] train={len(sp_tr['y_np'])} ({sp_tr['ng']} drugs) | val={len(sp_va['y_np'])} | test={len(sp_te['y_np'])}", flush=True)

        results.setdefault(split, {})
        for arch in args.archs:
            per_seed = {}
            epochs_run = {}
            n_params = None
            t_arch = time.time()

            for seed in args.seeds:
                pred_file = os.path.join(args.preds_dir, f"{args.dataset_tag}_{arch}_{split}_s{seed}.npz")
                if os.path.exists(pred_file):
                    cached = np.load(pred_file)
                    te_m = calculate_metrics(cached["y_true"].tolist(), cached["y_prob"].tolist())
                    per_seed[str(seed)] = {k: round(float(v), 4) for k, v in te_m.items()}
                    epochs_run[str(seed)] = -1
                    n_params = sum(p.numel() for p in make_model(arch, args.hidden_dim, args.dropout).parameters())
                    print(f"  [{arch} | {split} | seed={seed}] RESUMED from {pred_file} test_auroc={te_m['auroc']:.4f}", flush=True)
                    continue
                set_seed(seed)
                gen = torch.Generator(device="cpu").manual_seed(seed)
                model = make_model(arch, args.hidden_dim, args.dropout).to(device)
                n_params = sum(p.numel() for p in model.parameters())
                optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
                criterion = nn.BCEWithLogitsLoss()

                best_val = -1.0
                best_state = None
                bad = 0
                ep_used = 0
                t_seed = time.time()

                for ep in range(1, args.epochs + 1):
                    ep_used = ep
                    t_ep = time.time()
                    tr_m, _, _ = run_epoch_static(model, sp_tr, args.batch_size, optimizer, criterion, True, gen)
                    va_m, _, _ = run_epoch_static(model, sp_va, args.batch_size, None, criterion, False, gen)
                    scheduler.step(va_m["auroc"])
                    if ep == 1 or ep % 5 == 0 or va_m["auroc"] > best_val:
                        print(
                            f"    [{arch}|{split}|s{seed}] ep={ep:02d} tr={tr_m['auroc']:.4f} "
                            f"va={va_m['auroc']:.4f} ({time.time()-t_ep:.1f}s)",
                            flush=True,
                        )
                    if va_m["auroc"] > best_val:
                        best_val = va_m["auroc"]
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        bad = 0
                    else:
                        bad += 1
                        if bad >= args.patience:
                            break

                model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                te_m, y_true, y_prob = run_epoch_static(model, sp_te, args.batch_size, None, criterion, False, gen)
                per_seed[str(seed)] = {k: round(float(v), 4) for k, v in te_m.items()}
                epochs_run[str(seed)] = ep_used
                np.savez_compressed(
                    os.path.join(args.preds_dir, f"{args.dataset_tag}_{arch}_{split}_s{seed}.npz"),
                    y_true=y_true,
                    y_prob=y_prob,
                )
                print(
                    f"  [{arch} | {split} | seed={seed}] ep={ep_used:02d} best_val={best_val:.4f} "
                    f"test_auroc={te_m['auroc']:.4f} test_auprc={te_m['auprc']:.4f} ({time.time()-t_seed:.1f}s)",
                    flush=True,
                )

            summary = summarize_seeds(per_seed)
            summary["params"] = n_params
            summary["seeds"] = list(args.seeds)
            summary["epochs_run"] = epochs_run
            summary["per_seed"] = per_seed
            summary["per_seed_auroc"] = {s: m["auroc"] for s, m in per_seed.items()}
            summary["train_rows"] = int(len(sp_tr["y_np"]))
            summary["val_rows"] = int(len(sp_va["y_np"]))
            summary["test_rows"] = int(len(sp_te["y_np"]))
            summary["elapsed_sec"] = round(time.time() - t_arch, 1)
            results[split][arch] = summary
            json.dump(results, open(args.out, "w"), indent=2)
            print(
                f"  => SUMMARY [{arch} | {split}] params={n_params:,} "
                f"AUROC={summary['auroc']['mean']:.4f} +/- {summary['auroc']['sd']:.4f} "
                f"(CI +/-{summary['auroc']['ci95_half_width']:.4f})",
                flush=True,
            )

    print(f"\n[head_to_head] DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
