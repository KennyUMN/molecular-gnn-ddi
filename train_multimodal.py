"""Train and ablate HybridMultimodalDDI on MIMIC-IV proven interacting-drug patient cohorts.

Freezes the pretrained MolecularGNN_DDI backbone up through the 64-dim MLP bottleneck (`h_mol`),
and trains the MIMIC-IV patient encoder + fusion head on real-world clinical ADE outcomes.

Runs a 4-arm, multi-seed ablation on strictly patient-disjoint splits (+ cold-pair test subset):
  1. mol_only       : frozen 64-dim h_mol -> MLP -> 1 (no patient features)
  2. patient_only   : MIMIC-IV patient features -> MLP -> 1 (no drug structure)
  3. hybrid_concat  : frozen 64-dim h_mol + patient encoder -> concat -> MLP -> 1
  4. hybrid_gated   : frozen 64-dim h_mol + patient encoder -> FiLM gated + concat -> MLP -> 1

Saves:
  - Best hybrid checkpoint: `runs_multimodal/best_hybrid_model.pt`
  - DUA-safe aggregate metrics & ablation report: `data/mimic_multimodal_results.json`
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.multimodal import (
    PATIENT_FEATURE_NAMES,
    PATIENT_INPUT_DIM,
    MultimodalFusionHead,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_MIMIC_HOSP = Path(os.environ.get("MIMIC_DIR", str(Path.home() / "data/mimiciv/3.1/hosp")))
DEFAULT_DERIVED_DIR = DEFAULT_MIMIC_HOSP.parent / "derived"
DEFAULT_OUT_DIR = ROOT / "runs_multimodal"
DEFAULT_RESULTS_PATH = ROOT / "data" / "mimic_multimodal_results.json"


def _select_device(device_arg: str = "auto") -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _compute_ece(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
    sample_weight: np.ndarray | None = None,
) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    w = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    w_total = float(w.sum())
    if w_total <= 0.0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            w_bin = w[mask]
            w_bin_sum = float(w_bin.sum())
            if w_bin_sum > 0.0:
                avg_y = float(np.average(y_true[mask], weights=w_bin))
                avg_p = float(np.average(probs[mask], weights=w_bin))
                ece += (w_bin_sum / w_total) * abs(avg_y - avg_p)
    return float(ece)


def _evaluate_predictions(y_true: np.ndarray, probs: np.ndarray, sample_weight: np.ndarray | None = None) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    if len(np.unique(y)) < 2:
        return {"auroc": float("nan"), "auprc": float("nan"), "brier": float("nan"), "ece": float("nan")}
    return {
        "auroc": float(roc_auc_score(y, p, sample_weight=sample_weight)),
        "auprc": float(average_precision_score(y, p, sample_weight=sample_weight)),
        "brier": float(brier_score_loss(y, p, sample_weight=sample_weight)),
        "ece": _compute_ece(y, p, sample_weight=sample_weight),
    }


def _apply_patient_feature_dropout(x_pat: torch.Tensor, p_drop: float) -> torch.Tensor:
    """Randomly mask out individual clinical features (value + mask = 0) during training.

    Ensures graceful degradation when a mobile/clinical caller supplies only a subset of patient fields.
    """
    if p_drop <= 0.0:
        return x_pat
    n_feat = x_pat.size(1) // 2
    keep = (torch.rand((x_pat.size(0), n_feat), device=x_pat.device) >= p_drop).to(x_pat.dtype)
    # Never drop ALL features simultaneously on a row
    all_dropped = keep.sum(dim=1) == 0
    if all_dropped.any():
        keep[all_dropped, 0] = 1.0
    full_mask = torch.cat([keep, keep], dim=1)
    return x_pat * full_mask


class MolOnlyProbe(nn.Module):
    """Ablation arm 1: frozen 64-dim h_mol only -> MLP -> 1 (no patient features)."""

    def __init__(self, mol_dim: int = 64, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(mol_dim),
            nn.Linear(mol_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h_mol: torch.Tensor, x_pat: torch.Tensor) -> torch.Tensor:
        return self.net(h_mol).squeeze(-1)


class PatientOnlyMLP(nn.Module):
    """Ablation arm 2: MIMIC-IV patient features only -> MLP -> 1 (no molecular embedding)."""

    def __init__(self, patient_input_dim: int = PATIENT_INPUT_DIM, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(patient_input_dim, 32),
            nn.LayerNorm(32),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(32, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h_mol: torch.Tensor, x_pat: torch.Tensor) -> torch.Tensor:
        return self.net(x_pat).squeeze(-1)


def _build_arm_model(arm: str, mol_dim: int, patient_input_dim: int, dropout: float) -> nn.Module:
    if arm == "mol_only":
        return MolOnlyProbe(mol_dim=mol_dim, hidden_dim=64, dropout=dropout)
    if arm == "patient_only":
        return PatientOnlyMLP(patient_input_dim=patient_input_dim, hidden_dim=64, dropout=dropout)
    if arm == "hybrid_concat":
        return MultimodalFusionHead(
            mol_dim=mol_dim,
            patient_input_dim=patient_input_dim,
            patient_hidden_dim=32,
            fusion_hidden_dim=64,
            fusion_mode="concat",
            dropout=dropout,
        )
    if arm == "hybrid_gated":
        return MultimodalFusionHead(
            mol_dim=mol_dim,
            patient_input_dim=patient_input_dim,
            patient_hidden_dim=32,
            fusion_hidden_dim=64,
            fusion_mode="gated",
            dropout=dropout,
        )
    raise ValueError(f"Unknown arm: {arm}")


@torch.no_grad()
def _predict_probs(
    model: nn.Module,
    pair_h_mol: torch.Tensor,
    pair_ids: torch.Tensor,
    x_pat: torch.Tensor,
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    n = len(indices)
    out = np.empty(n, dtype=np.float32)
    idx_t = torch.from_numpy(indices).long()
    for start in range(0, n, batch_size):
        b_idx = idx_t[start : start + batch_size]
        h_b = pair_h_mol[pair_ids[b_idx]].to(device, non_blocking=True)
        x_b = x_pat[b_idx].to(device, non_blocking=True)
        logits = model(h_b, x_b)
        out[start : start + batch_size] = torch.sigmoid(logits).cpu().numpy()
    return out


def train_single_run(
    arm: str,
    seed: int,
    pair_h_mol: torch.Tensor,
    pair_ids: torch.Tensor,
    x_pat: torch.Tensor,
    y: torch.Tensor,
    weights: torch.Tensor,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    test_cold_idx: np.ndarray,
    device: torch.device,
    epochs: int = 25,
    batch_size: int = 2048,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.2,
    feature_dropout: float = 0.15,
    patience: int = 5,
) -> Tuple[nn.Module, Dict[str, object]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = _build_arm_model(arm, mol_dim=pair_h_mol.size(1), patient_input_dim=x_pat.size(1), dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    y_val_np = y[val_idx].numpy()
    w_val_np = weights[val_idx].numpy()
    y_test_np = y[test_idx].numpy()
    w_test_np = weights[test_idx].numpy()
    y_cold_np = y[test_cold_idx].numpy() if len(test_cold_idx) > 0 else np.array([])
    w_cold_np = weights[test_cold_idx].numpy() if len(test_cold_idx) > 0 else np.array([])

    best_val_auroc = -1.0
    best_state = None
    best_epoch = 0
    stale = 0
    rng = np.random.default_rng(seed)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(train_idx)
        perm_t = torch.from_numpy(perm).long()
        running_loss = 0.0
        total_w = 0.0

        for start in range(0, len(perm), batch_size):
            b_idx = perm_t[start : start + batch_size]
            h_b = pair_h_mol[pair_ids[b_idx]].to(device)
            x_b = x_pat[b_idx].to(device)
            y_b = y[b_idx].to(device)
            w_b = weights[b_idx].to(device)

            if arm != "mol_only" and feature_dropout > 0:
                x_b = _apply_patient_feature_dropout(x_b, feature_dropout)

            optimizer.zero_grad(set_to_none=True)
            logits = model(h_b, x_b)
            loss_vec = bce(logits, y_b) * w_b
            loss = loss_vec.sum() / w_b.sum().clamp_min(1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            running_loss += float(loss_vec.sum().item())
            total_w += float(w_b.sum().item())

        scheduler.step()

        val_probs = _predict_probs(model, pair_h_mol, pair_ids, x_pat, val_idx, batch_size * 2, device)
        val_m = _evaluate_predictions(y_val_np, val_probs, sample_weight=w_val_np)
        if val_m["auroc"] > best_val_auroc + 1e-5:
            best_val_auroc = val_m["auroc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)

    val_probs = _predict_probs(model, pair_h_mol, pair_ids, x_pat, val_idx, batch_size * 2, device)
    test_probs = _predict_probs(model, pair_h_mol, pair_ids, x_pat, test_idx, batch_size * 2, device)
    val_metrics = _evaluate_predictions(y_val_np, val_probs, sample_weight=w_val_np)
    test_metrics = _evaluate_predictions(y_test_np, test_probs, sample_weight=w_test_np)

    cold_metrics = None
    if len(test_cold_idx) >= 20 and len(np.unique(y_cold_np)) == 2:
        cold_probs = _predict_probs(model, pair_h_mol, pair_ids, x_pat, test_cold_idx, batch_size * 2, device)
        cold_metrics = _evaluate_predictions(y_cold_np, cold_probs, sample_weight=w_cold_np)

    # Also evaluate partial-profile robustness (only age + eGFR observed, all other labs masked out!)
    x_pat_partial = x_pat.clone()
    n_feat = x_pat.size(1) // 2
    keep_cols = [0, 2]  # age, egfr
    drop_cols = [c for c in range(n_feat) if c not in keep_cols]
    for c in drop_cols:
        x_pat_partial[:, c] = 0.0
        x_pat_partial[:, n_feat + c] = 0.0
    partial_probs = _predict_probs(model, pair_h_mol, pair_ids, x_pat_partial, test_idx, batch_size * 2, device)
    partial_metrics = _evaluate_predictions(y_test_np, partial_probs, sample_weight=w_test_np)

    # Compute validation risk quantiles for transparent risk banding on MIMIC-IV clinical ADE scale
    val_q = {
        "p50": round(float(np.quantile(val_probs, 0.50)), 4),
        "p75": round(float(np.quantile(val_probs, 0.75)), 4),
        "p90": round(float(np.quantile(val_probs, 0.90)), 4),
        "mean_prevalence": round(float(np.average(y_val_np, weights=w_val_np)), 4),
    }

    summary = {
        "arm": arm,
        "seed": seed,
        "best_epoch": best_epoch,
        "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "val": {k: round(v, 4) for k, v in val_metrics.items()},
        "test": {k: round(v, 4) for k, v in test_metrics.items()},
        "test_cold_pair": {k: round(v, 4) for k, v in cold_metrics.items()} if cold_metrics else None,
        "test_partial_age_egfr_only": {k: round(v, 4) for k, v in partial_metrics.items()},
        "val_prob_quantiles": val_q,
    }
    return model.cpu(), summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & ablate HybridMultimodalDDI on MIMIC-IV.")
    parser.add_argument("--backbone-name", type=str, default="cold_start", choices=["cold_start", "random"])
    parser.add_argument("--backbone-ckpt", type=str, default=None, help="Relative path to backbone checkpoint stored in metadata.")
    parser.add_argument("--derived-dir", type=Path, default=DEFAULT_DERIVED_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--results-path", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    t0 = time.time()
    device = _select_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cache_path = args.derived_dir / f"mimic_multimodal_{args.backbone_name}.npz"
    norm_path = args.derived_dir / f"normalizer_{args.backbone_name}.json"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Missing cohort cache {cache_path}. Run `python -m data.build_mimic_multimodal_dataset` first."
        )

    data = np.load(cache_path)
    normalizer_dict = json.loads(norm_path.read_text(encoding="utf-8"))

    pair_h_mol = torch.from_numpy(data["pair_h_mol"]).float()
    pair_ids = torch.from_numpy(data["pair_ids"]).long()
    x_pat = torch.from_numpy(data["x_pat"]).float()
    y = torch.from_numpy(data["y"]).float()
    weights = torch.from_numpy(data["weights"]).float()
    splits = data["splits"]
    is_cold_pair = data["is_cold_pair"]

    train_idx = np.where(splits == 0)[0]
    val_idx = np.where(splits == 1)[0]
    test_idx = np.where(splits == 2)[0]
    test_cold_idx = np.where((splits == 2) & is_cold_pair)[0]

    print(
        f"[{time.time()-t0:.1f}s] Loaded MIMIC-IV cache ({args.backbone_name}) on {device}: "
        f"train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}, test_cold_pair={len(test_cold_idx)}"
    )

    backbone_ckpt_rel = args.backbone_ckpt or f"runs_kaggle/{args.backbone_name}/best_model.pt"

    arms = ["mol_only", "patient_only", "hybrid_concat", "hybrid_gated"]
    all_runs: Dict[str, List[Dict[str, object]]] = {arm: [] for arm in arms}
    best_hybrid_val = -1.0
    best_hybrid_payload = None

    for arm in arms:
        for seed in args.seeds:
            t_run = time.time()
            model, summary = train_single_run(
                arm=arm,
                seed=seed,
                pair_h_mol=pair_h_mol,
                pair_ids=pair_ids,
                x_pat=x_pat,
                y=y,
                weights=weights,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                test_cold_idx=test_cold_idx,
                device=device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
            )
            all_runs[arm].append(summary)
            print(
                f"  [{time.time()-t_run:4.1f}s] {arm:14s} seed={seed} | "
                f"val AUROC={summary['val']['auroc']:.4f} AUPRC={summary['val']['auprc']:.4f} | "
                f"test AUROC={summary['test']['auroc']:.4f} AUPRC={summary['test']['auprc']:.4f} "
                f"ECE={summary['test']['ece']:.4f} | partial(age+egfr)={summary['test_partial_age_egfr_only']['auroc']:.4f}"
            )
            if arm in ("hybrid_concat", "hybrid_gated") and summary["val"]["auroc"] > best_hybrid_val:
                best_hybrid_val = float(summary["val"]["auroc"])
                fusion_mode = "gated" if arm == "hybrid_gated" else "concat"
                best_hybrid_payload = {
                    "format_version": "pharmagnn_hybrid_multimodal_v1",
                    "backbone_checkpoint": backbone_ckpt_rel,
                    "backbone_frozen_through": "classifier[:6] (64-dim MLP bottleneck)",
                    "arm": arm,
                    "seed": seed,
                    "fusion_head_config": {
                        "mol_dim": int(pair_h_mol.size(1)),
                        "patient_input_dim": int(x_pat.size(1)),
                        "patient_hidden_dim": 32,
                        "fusion_hidden_dim": 64,
                        "fusion_mode": fusion_mode,
                        "dropout": 0.2,
                    },
                    "fusion_head_state_dict": model.state_dict(),
                    "normalizer": normalizer_dict,
                    "patient_feature_names": list(PATIENT_FEATURE_NAMES),
                    "metrics": summary,
                    # Clinical risk bands calibrated to MIMIC-IV ADE risk distribution (val quantiles)
                    "risk_thresholds": {
                        "medium": summary["val_prob_quantiles"]["p50"],
                        "high": summary["val_prob_quantiles"]["p90"],
                        "cohort_mean_prevalence": summary["val_prob_quantiles"]["mean_prevalence"],
                    },
                }

    # Aggregate mean +/- std across seeds per arm
    ablation_summary = {}
    for arm, runs in all_runs.items():
        test_aurocs = [r["test"]["auroc"] for r in runs]
        test_auprcs = [r["test"]["auprc"] for r in runs]
        test_briers = [r["test"]["brier"] for r in runs]
        test_eces = [r["test"]["ece"] for r in runs]
        partial_aurocs = [r["test_partial_age_egfr_only"]["auroc"] for r in runs]
        cold_aurocs = [r["test_cold_pair"]["auroc"] for r in runs if r["test_cold_pair"] is not None]
        ablation_summary[arm] = {
            "n_seeds": len(runs),
            "trainable_params": runs[0]["trainable_params"],
            "test_auroc_mean": round(float(np.mean(test_aurocs)), 4),
            "test_auroc_std": round(float(np.std(test_aurocs, ddof=0)), 4),
            "test_auprc_mean": round(float(np.mean(test_auprcs)), 4),
            "test_auprc_std": round(float(np.std(test_auprcs, ddof=0)), 4),
            "test_brier_mean": round(float(np.mean(test_briers)), 4),
            "test_ece_mean": round(float(np.mean(test_eces)), 4),
            "test_partial_age_egfr_auroc_mean": round(float(np.mean(partial_aurocs)), 4),
            "test_cold_pair_auroc_mean": round(float(np.mean(cold_aurocs)), 4) if cold_aurocs else None,
        }

    assert best_hybrid_payload is not None
    ckpt_path = args.out_dir / "best_hybrid_model.pt"
    torch.save(best_hybrid_payload, ckpt_path)

    report = {
        "backbone_checkpoint": backbone_ckpt_rel,
        "backbone_frozen": True,
        "frozen_layer": "MolecularGNN_DDI.classifier[:6] (512 -> 128 -> 64)",
        "unimodal_branch": "MolecularGNN_DDI.classifier[6] (64 -> 1, TDC DrugBank)",
        "multimodal_branch": "frozen 64-dim h_mol + MIMIC-IV PatientEncoder -> MultimodalFusionHead -> 1 (MIMIC-IV proven ADE)",
        "selected_best_hybrid": {
            "arm": best_hybrid_payload["arm"],
            "seed": best_hybrid_payload["seed"],
            "checkpoint": str(ckpt_path.relative_to(ROOT)),
            "metrics": best_hybrid_payload["metrics"],
            "risk_thresholds": best_hybrid_payload["risk_thresholds"],
        },
        "ablation_summary": ablation_summary,
        "per_seed_runs": all_runs,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    args.results_path.parent.mkdir(parents=True, exist_ok=True)
    args.results_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== ABLATION SUMMARY (MIMIC-IV Patient-Disjoint Test Set) ===")
    for arm, m in ablation_summary.items():
        print(
            f"  {arm:14s}: AUROC={m['test_auroc_mean']:.4f}±{m['test_auroc_std']:.4f} | "
            f"AUPRC={m['test_auprc_mean']:.4f}±{m['test_auprc_std']:.4f} | "
            f"ECE={m['test_ece_mean']:.4f} | cold_pair={m['test_cold_pair_auroc_mean']} | "
            f"partial(age+egfr)={m['test_partial_age_egfr_auroc_mean']:.4f}"
        )
    print(f"Saved best hybrid checkpoint -> {ckpt_path}")
    print(f"Saved ablation report        -> {args.results_path}")


if __name__ == "__main__":
    main()
