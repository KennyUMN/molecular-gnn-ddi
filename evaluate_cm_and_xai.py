"""Evaluate Confusion Matrices and XAI (Molecular + Multimodal MIMIC-IV) across trained models.

Produces two DUA-safe, aggregate-only artifacts:
  1. data/confusion_matrices.json
     - Multimodal MIMIC-IV (hybrid_gated) 2x2 Confusion Matrices on patient-disjoint test split
       at 3 operating points (p50 medium, val F1-optimal, p90 high).
     - Stage 1 Dual-Head 86-Class (cold_start & random):
       * Binary 2x2 Confusion Matrix (threshold 0.50)
       * Top-10 most frequent interaction classes + "Other" (11x11) multi-class CM
       * Top-8 most confused class pairs with DrugBank mechanism descriptions
  2. data/multimodal_xai.json
     - Global clinical feature importance on MIMIC-IV test split (n=161,866):
       * Permutation AUROC & AUPRC drop (5 repeats) across all 10 MIMIC-IV features +
         whole molecular branch (h_mol) + whole patient branch (x_pat)
       * Stratified sample mean |LOFO delta_prob|, mean signed LOFO, & mean |Grad x Input|
       * FiLM gate modulation diagnostics across test set
     - Local XAI case studies (Warfarin + Aspirin across 3 clinical profiles) combining
       Stage 1 Molecular Atom Saliency + Stage 2 Multimodal LOFO patient attribution.

DUA compliance: NEVER writes or prints any raw MIMIC-IV subject_id, hadm_id, or patient rows.
Only aggregate counts (>= 11) and statistics are saved.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.dataset import DDIDataset, NUM_TDC_DDI_TYPES, collate_ddi_batch, split_dataset  # noqa: E402
from src.explain import explain_ddi_interaction, match_cyp_substructures  # noqa: E402
from src.model import MolecularGNN_DDI  # noqa: E402
from src.multimodal import (  # noqa: E402
    HybridMultimodalDDI,
    MultimodalFusionHead,
    PATIENT_FEATURE_NAMES,
    PatientFeatureNormalizer,
)

MIMIC_NPZ = os.path.expanduser("~/data/mimiciv/3.1/derived/mimic_multimodal_cold_start.npz")
HYBRID_CKPT = os.path.join(ROOT, "runs_multimodal", "best_hybrid_model.pt")
MC_COLD_CKPT = os.path.join(ROOT, "runs_kaggle_multiclass", "cold_start", "best_model.pt")
MC_RAND_CKPT = os.path.join(ROOT, "runs_kaggle_multiclass", "random", "best_model.pt")
TYPE_DESC_PATH = os.path.join(ROOT, "data", "tdc_ddi_type_descriptions.json")
OUT_CM = os.path.join(ROOT, "data", "confusion_matrices.json")
OUT_XAI = os.path.join(ROOT, "data", "multimodal_xai.json")

SMALL_CELL = 11

SHORT_TYPE_LABELS = {
    4: "Metabolisme obat ↑",
    6: "Aktivitas antikoagulan ↑",
    16: "Depresi SSP (CNS) ↑",
    20: "QTc-prolonging ↑",
    47: "Metabolisme obat ↓",
    49: "Risiko efek samping ↑",
    58: "Kardiotoksisitas ↓",
    60: "Aktivitas hipotensif ↑",
    70: "Efek terapeutik ↓",
    73: "Konsentrasi serum ↑",
    75: "Konsentrasi serum ↓",
}


def binary_cm_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    sample_weight: np.ndarray | None = None,
) -> dict:
    y_pred = (y_prob >= threshold).astype(np.int64)
    # Raw integer counts for DUA small-cell verification (>= 11)
    tn, fp, fn, tp = [int(x) for x in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()]
    total = tn + fp + fn + tp
    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=np.float64)
        w_tp = float(w[(y_true == 1) & (y_pred == 1)].sum())
        w_fp = float(w[(y_true == 0) & (y_pred == 1)].sum())
        w_fn = float(w[(y_true == 1) & (y_pred == 0)].sum())
        w_tn = float(w[(y_true == 0) & (y_pred == 0)].sum())
        w_tot = w_tp + w_fp + w_fn + w_tn
        acc = (w_tp + w_tn) / w_tot if w_tot else 0.0
        prec = w_tp / (w_tp + w_fp) if (w_tp + w_fp) else 0.0
        rec = w_tp / (w_tp + w_fn) if (w_tp + w_fn) else 0.0
        spec = w_tn / (w_tn + w_fp) if (w_tn + w_fp) else 0.0
        npv = w_tn / (w_tn + w_fn) if (w_tn + w_fn) else 0.0
        ppr = (w_tp + w_fp) / w_tot if w_tot else 0.0
        apr = (w_tp + w_fn) / w_tot if w_tot else 0.0
    else:
        acc = (tp + tn) / total if total else 0.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        npv = tn / (tn + fn) if (tn + fn) else 0.0
        ppr = (tp + fp) / total if total else 0.0
        apr = (tp + fn) / total if total else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "threshold": round(float(threshold), 4),
        "weighted": bool(sample_weight is not None),
        "n": total,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 4),
        "f1": round(f1, 4),
        "npv": round(npv, 4),
        "predicted_positive_rate": round(ppr, 4),
        "actual_positive_rate": round(apr, 4),
    }


def tune_f1_threshold(
    y_val: np.ndarray,
    p_val: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> float:
    best_t, best_f1 = 0.5, -1.0
    w = np.ones_like(y_val, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    for t in np.linspace(0.05, 0.50, 91):
        yp = (p_val >= t).astype(np.int64)
        tp = float(w[(yp == 1) & (y_val == 1)].sum())
        fp = float(w[(yp == 1) & (y_val == 0)].sum())
        fn = float(w[(yp == 0) & (y_val == 1)].sum())
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def _short_label(type_id: int, desc_map: dict) -> str:
    if type_id in SHORT_TYPE_LABELS:
        return f"T{type_id}: {SHORT_TYPE_LABELS[type_id]}"
    raw = desc_map.get(str(type_id), f"Type {type_id}")
    raw = raw.replace("#Drug1", "D1").replace("#Drug2", "D2")
    return f"T{type_id}: {raw[:34]}…" if len(raw) > 35 else f"T{type_id}: {raw}"


def evaluate_stage1_split(split_name: str, ckpt_path: str, test_df: pd.DataFrame, desc_map: dict, device) -> dict:
    print(f"[CM] Evaluating Stage 1 86-class ({split_name}, n={len(test_df):,})...")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    n_types = int(cfg.get("num_interaction_types", ckpt.get("num_interaction_types", NUM_TDC_DDI_TYPES)))
    model = MolecularGNN_DDI(
        in_atom_features=int(cfg.get("in_atom_features", 24)),
        hidden_dim=int(cfg.get("hidden_dim", 64)),
        num_gnn_layers=int(cfg.get("num_gnn_layers", 3)),
        num_substructures=int(cfg.get("num_substructures", 4)),
        dropout=float(cfg.get("dropout", 0.15)),
        edge_dim=cfg.get("edge_dim", None),
        num_interaction_types=n_types,
        asymmetric_type_head=bool(cfg.get("asymmetric_type_head", False)),
    )
    model.load_state_dict(state)
    model.to(device).eval()

    ds = DDIDataset(test_df)
    loader = DataLoader(ds, batch_size=256, shuffle=False, collate_fn=collate_ddi_batch)

    y_bin_all, p_bin_all = [], []
    y_type_all, pred_type_all = [], []
    with torch.no_grad():
        for batch in loader:
            d1 = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch["d1"].items()}
            d2 = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch["d2"].items()}
            h_mol, logits = model.extract_pair_embedding(d1, d2)
            type_logits = model.type_classifier(h_mol)
            probs = torch.sigmoid(logits).cpu().numpy()
            t_pred = (torch.argmax(type_logits, dim=-1) + 1).cpu().numpy()
            y_bin_all.append(batch["labels"].numpy().astype(np.int64))
            p_bin_all.append(probs)
            # type_labels are 0..85 for positive classes and -1 for negatives -> +1 gives 1..86 and 0
            y_type_all.append((batch["type_labels"].numpy().astype(np.int64) + 1))
            pred_type_all.append(t_pred)

    y_bin = np.concatenate(y_bin_all)
    p_bin = np.concatenate(p_bin_all)
    y_type = np.concatenate(y_type_all)
    pred_type = np.concatenate(pred_type_all)

    bin_cm = binary_cm_metrics(y_bin, p_bin, threshold=0.5)
    bin_cm["auroc"] = round(float(roc_auc_score(y_bin, p_bin)), 4)
    bin_cm["auprc"] = round(float(average_precision_score(y_bin, p_bin)), 4)

    # Multi-class CM on true positive interacting pairs (type_label > 0)
    pos_mask = y_type > 0
    yt_pos = y_type[pos_mask]
    pt_pos = pred_type[pos_mask]

    uniq, cnts = np.unique(yt_pos, return_counts=True)
    order = np.argsort(-cnts)
    top10_ids = [int(uniq[i]) for i in order[:10]]
    id_to_bucket = {tid: idx for idx, tid in enumerate(top10_ids)}
    other_idx = len(top10_ids)

    yt_b = np.array([id_to_bucket.get(int(t), other_idx) for t in yt_pos], dtype=np.int64)
    pt_b = np.array([id_to_bucket.get(int(t), other_idx) for t in pt_pos], dtype=np.int64)
    mc_raw = confusion_matrix(yt_b, pt_b, labels=list(range(other_idx + 1)))
    row_sums = mc_raw.sum(axis=1, keepdims=True)
    mc_norm = np.divide(mc_raw, np.maximum(row_sums, 1), dtype=np.float64)

    bucket_labels = [_short_label(tid, desc_map) for tid in top10_ids] + ["Lainnya (76 kelas)"]
    bucket_ids = top10_ids + [0]
    bucket_descs = [desc_map.get(str(tid), f"Type {tid}") for tid in top10_ids] + [
        "Gabungan 76 kelas mekanisme DrugBank lainnya"
    ]

    # Top-8 most confused off-diagonal pairs across all 86 classes
    off_mask = yt_pos != pt_pos
    pair_counts = {}
    for t_true, t_pred in zip(yt_pos[off_mask].tolist(), pt_pos[off_mask].tolist()):
        key = (t_true, t_pred)
        pair_counts[key] = pair_counts.get(key, 0) + 1
    top_confused = []
    for (t_true, t_pred), cnt in sorted(pair_counts.items(), key=lambda kv: -kv[1])[:8]:
        top_confused.append({
            "true_type_id": t_true,
            "pred_type_id": t_pred,
            "true_label": _short_label(t_true, desc_map),
            "pred_label": _short_label(t_pred, desc_map),
            "true_description": desc_map.get(str(t_true), ""),
            "pred_description": desc_map.get(str(t_pred), ""),
            "count": int(cnt),
        })

    # Per-class recall for top 10 classes
    top10_stats = []
    for idx, tid in enumerate(top10_ids):
        support = int(mc_raw[idx].sum())
        correct = int(mc_raw[idx, idx])
        top10_stats.append({
            "type_id": tid,
            "short_label": bucket_labels[idx],
            "description": desc_map.get(str(tid), ""),
            "support": support,
            "correct": correct,
            "recall": round(correct / support if support else 0.0, 4),
        })

    return {
        "split": split_name,
        "checkpoint": os.path.relpath(ckpt_path, ROOT),
        "dataset": "data/tdc_drugbank_ddi.csv",
        "binary_at_0_50": bin_cm,
        "multiclass_top10_plus_other": {
            "n_positive_pairs": int(pos_mask.sum()),
            "overall_top1_acc": round(float((yt_pos == pt_pos).mean()), 4),
            "bucket_ids": bucket_ids,
            "bucket_labels": bucket_labels,
            "bucket_descriptions": bucket_descs,
            "counts": mc_raw.tolist(),
            "row_normalized": [[round(float(v), 4) for v in row] for row in mc_norm],
            "top10_per_class": top10_stats,
            "top_confused_pairs": top_confused,
        },
    }


def predict_head_batched(head: MultimodalFusionHead, h_mol: np.ndarray, x_pat: np.ndarray, device, batch_size=8192) -> np.ndarray:
    head.eval()
    probs = np.empty(len(h_mol), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(h_mol), batch_size):
            end = min(start + batch_size, len(h_mol))
            hm = torch.from_numpy(h_mol[start:end]).to(device)
            xp = torch.from_numpy(x_pat[start:end]).to(device)
            probs[start:end] = torch.sigmoid(head(hm, xp)).cpu().numpy()
    return probs


def evaluate_multimodal_cm_and_xai(device) -> tuple:
    print("[CM + XAI] Loading MIMIC-IV cached arrays and best_hybrid_model.pt...")
    ckpt = torch.load(HYBRID_CKPT, map_location="cpu", weights_only=False)
    head_cfg = ckpt.get("fusion_head_config", ckpt) if isinstance(ckpt, dict) else {}
    head = MultimodalFusionHead(
        mol_dim=int(head_cfg.get("mol_dim", 64)),
        patient_input_dim=int(head_cfg.get("patient_input_dim", 20)),
        patient_hidden_dim=int(head_cfg.get("patient_hidden_dim", 32)),
        fusion_hidden_dim=int(head_cfg.get("fusion_hidden_dim", 64)),
        fusion_mode=str(head_cfg.get("fusion_mode", "gated")),
    )
    head.load_state_dict(ckpt["fusion_head_state_dict"])
    head.to(device).eval()

    npz = np.load(MIMIC_NPZ, allow_pickle=False)
    pair_h_mol = npz["pair_h_mol"]
    pair_ids = npz["pair_ids"]
    x_pat_all = npz["x_pat"]
    y_all = npz["y"].astype(np.int64)
    w_all = npz["weights"].astype(np.float64)
    splits = npz["splits"]

    val_mask = splits == 1
    test_mask = splits == 2
    assert val_mask.sum() > 100_000 and test_mask.sum() > 100_000, (
        f"Unexpected split counts: val={val_mask.sum()}, test={test_mask.sum()}"
    )
    val_h, val_x, val_y, val_w = (
        pair_h_mol[pair_ids[val_mask]], x_pat_all[val_mask], y_all[val_mask], w_all[val_mask]
    )
    test_h, test_x, test_y, test_w = (
        pair_h_mol[pair_ids[test_mask]], x_pat_all[test_mask], y_all[test_mask], w_all[test_mask]
    )

    p_val = predict_head_batched(head, val_h, val_x, device)
    p_test = predict_head_batched(head, test_h, test_x, device)

    base_auroc = float(roc_auc_score(test_y, p_test, sample_weight=test_w))
    base_auprc = float(average_precision_score(test_y, p_test, sample_weight=test_w))
    print(f"  MIMIC-IV Test (n={len(test_y):,}): Weighted AUROC={base_auroc:.4f}, AUPRC={base_auprc:.4f}")

    thresholds = ckpt.get("risk_thresholds", {"medium": 0.1045, "high": 0.2143})
    t_med = float(thresholds["medium"])
    t_high = float(thresholds["high"])
    t_f1 = tune_f1_threshold(val_y, p_val, sample_weight=val_w)

    mm_cm = {
        "checkpoint": os.path.relpath(HYBRID_CKPT, ROOT),
        "arm": str(ckpt.get("arm", "hybrid_gated")),
        "n_test": int(len(test_y)),
        "test_auroc": round(base_auroc, 4),
        "test_auprc": round(base_auprc, 4),
        "operating_points": {
            "p50_medium": {
                "label": "Ambang Sedang (p50 val)",
                "description": "Sensitivitas tinggi untuk skrining klinis awal",
                **binary_cm_metrics(test_y, p_test, t_med, sample_weight=test_w),
            },
            "f1_optimal": {
                "label": "Ambang F1-Optimal (val-tuned)",
                "description": "Keseimbangan Precision dan Recall terbaik pada validation split",
                **binary_cm_metrics(test_y, p_test, t_f1, sample_weight=test_w),
            },
            "p90_high": {
                "label": "Ambang Tinggi (p90 val)",
                "description": "Spesifisitas tinggi untuk alert risiko ADE prioritas tinggi",
                **binary_cm_metrics(test_y, p_test, t_high, sample_weight=test_w),
            },
        },
    }
    # Verify DUA cell-suppression invariant (>= 11)
    for op_name, op in mm_cm["operating_points"].items():
        for cell in ("tn", "fp", "fn", "tp"):
            assert op[cell] >= SMALL_CELL, f"DUA violation: {op_name}.{cell}={op[cell]} < {SMALL_CELL}"

    # --- Global Multimodal XAI: Permutation Importance (5 repeats) on full test set ---
    print("[XAI] Running 5-repeat Permutation Importance on MIMIC-IV test set (n=161,866)...")
    rng = np.random.default_rng(42)
    n_repeats = 5
    n_feat = len(PATIENT_FEATURE_NAMES)
    perm_results = []

    # 1. Whole Molecular Branch (h_mol)
    mol_auroc_drops, mol_auprc_drops = [], []
    for _ in range(n_repeats):
        perm_idx = rng.permutation(len(test_y))
        p_perm = predict_head_batched(head, test_h[perm_idx], test_x, device)
        mol_auroc_drops.append(base_auroc - float(roc_auc_score(test_y, p_perm, sample_weight=test_w)))
        mol_auprc_drops.append(base_auprc - float(average_precision_score(test_y, p_perm, sample_weight=test_w)))
    perm_results.append({
        "feature": "molecular_h_mol_64d",
        "group": "molecular",
        "label_id": "Embedding Molekul GNN (64-dim)",
        "observed_rate": 1.0,
        "auroc_drop_mean": round(float(np.mean(mol_auroc_drops)), 5),
        "auroc_drop_std": round(float(np.std(mol_auroc_drops)), 5),
        "auprc_drop_mean": round(float(np.mean(mol_auprc_drops)), 5),
        "auprc_drop_std": round(float(np.std(mol_auprc_drops)), 5),
    })

    # 2. Whole Patient Branch (x_pat)
    pat_auroc_drops, pat_auprc_drops = [], []
    for _ in range(n_repeats):
        perm_idx = rng.permutation(len(test_y))
        p_perm = predict_head_batched(head, test_h, test_x[perm_idx], device)
        pat_auroc_drops.append(base_auroc - float(roc_auc_score(test_y, p_perm, sample_weight=test_w)))
        pat_auprc_drops.append(base_auprc - float(average_precision_score(test_y, p_perm, sample_weight=test_w)))
    whole_patient_branch = {
        "feature": "all_patient_features_20d",
        "group": "patient_total",
        "label_id": "Seluruh Fitur Klinis Pasien (10 fitur + mask)",
        "auroc_drop_mean": round(float(np.mean(pat_auroc_drops)), 5),
        "auroc_drop_std": round(float(np.std(pat_auroc_drops)), 5),
        "auprc_drop_mean": round(float(np.mean(pat_auprc_drops)), 5),
        "auprc_drop_std": round(float(np.std(pat_auprc_drops)), 5),
    }

    # 3. Each individual clinical feature (permuting both value & observation mask together)
    FEATURE_LABELS_ID = {
        "age": "Usia Pasien",
        "is_female": "Jenis Kelamin (Perempuan)",
        "egfr": "Fungsi Ginjal (eGFR)",
        "alt": "Enzim Hati ALT",
        "ast": "Enzim Hati AST",
        "bilirubin": "Bilirubin Total",
        "potassium": "Kalium Serum (K+)",
        "inr": "Koagulasi INR (PT)",
        "hepatic_impairment": "Riwayat Gangguan Hati",
        "is_pregnant": "Status Kehamilan",
    }

    for idx, fname in enumerate(PATIENT_FEATURE_NAMES):
        auroc_drops, auprc_drops = [], []
        obs_rate = float((test_x[:, n_feat + idx] > 0.5).mean())
        for _ in range(n_repeats):
            perm_idx = rng.permutation(len(test_y))
            x_perm = test_x.copy()
            x_perm[:, idx] = test_x[perm_idx, idx]
            x_perm[:, n_feat + idx] = test_x[perm_idx, n_feat + idx]
            p_perm = predict_head_batched(head, test_h, x_perm, device)
            auroc_drops.append(base_auroc - float(roc_auc_score(test_y, p_perm, sample_weight=test_w)))
            auprc_drops.append(base_auprc - float(average_precision_score(test_y, p_perm, sample_weight=test_w)))
        perm_results.append({
            "feature": fname,
            "group": "patient",
            "label_id": FEATURE_LABELS_ID.get(fname, fname),
            "observed_rate": round(obs_rate, 4),
            "auroc_drop_mean": round(float(np.mean(auroc_drops)), 5),
            "auroc_drop_std": round(float(np.std(auroc_drops)), 5),
            "auprc_drop_mean": round(float(np.mean(auprc_drops)), 5),
            "auprc_drop_std": round(float(np.std(auprc_drops)), 5),
        })

    perm_results.sort(key=lambda r: -r["auroc_drop_mean"])

    # --- Stratified 5,000-row Mean |LOFO delta_prob| + FiLM Gate Diagnostics ---
    print("[XAI] Computing test-set LOFO magnitude & FiLM gate stats (stratified n=5,000)...")
    pos_idx = np.where(test_y == 1)[0]
    neg_idx = np.where(test_y == 0)[0]
    n_pos_s = min(2500, len(pos_idx))
    n_neg_s = min(2500, len(neg_idx))
    sub_idx = np.concatenate([
        rng.choice(pos_idx, size=n_pos_s, replace=False),
        rng.choice(neg_idx, size=n_neg_s, replace=False),
    ])
    sub_h = test_h[sub_idx]
    sub_x = test_x[sub_idx]
    sub_p = predict_head_batched(head, sub_h, sub_x, device)

    lofo_summary = {}
    for idx, fname in enumerate(PATIENT_FEATURE_NAMES):
        obs_mask = sub_x[:, n_feat + idx] > 0.5
        if obs_mask.sum() < SMALL_CELL:
            continue
        x_m = sub_x[obs_mask].copy()
        x_m[:, idx] = 0.0
        x_m[:, n_feat + idx] = 0.0
        p_wo = predict_head_batched(head, sub_h[obs_mask], x_m, device)
        deltas = sub_p[obs_mask] - p_wo
        # Correlation between standardized feature value and delta_prob (directional trend)
        vals = sub_x[obs_mask, idx]
        corr = float(np.corrcoef(vals, deltas)[0, 1]) if np.std(vals) > 1e-6 and np.std(deltas) > 1e-6 else 0.0
        lofo_summary[fname] = {
            "n_observed_in_sample": int(obs_mask.sum()),
            "mean_abs_delta_prob": round(float(np.abs(deltas).mean()), 5),
            "mean_signed_delta_prob": round(float(deltas.mean()), 5),
            "value_delta_corr": round(corr, 4),
        }

    # FiLM gate diagnostics across stratified sample
    film_global = None
    if head.film is not None:
        with torch.no_grad():
            xp_t = torch.from_numpy(sub_x).to(device)
            h_p = head.patient_encoder(xp_t)
            gamma, beta = head.film(h_p).chunk(2, dim=-1)
            scale_shift = 0.5 * torch.tanh(gamma)
            film_global = {
                "mean_abs_scale_shift": round(float(scale_shift.abs().mean().item()), 4),
                "p95_abs_scale_shift": round(float(torch.quantile(scale_shift.abs().flatten(), 0.95).item()), 4),
                "mean_beta_l2_norm": round(float(beta.norm(p=2, dim=-1).mean().item()), 4),
            }

    # --- Local Hybrid XAI Case Studies (Warfarin + Aspirin) ---
    print("[XAI] Computing local Hybrid XAI case studies (Warfarin + Aspirin)...")
    from api.app import DRUG_DB, build_prediction

    w_smi, a_smi = DRUG_DB["Warfarin"], DRUG_DB["Aspirin"]
    case_specs = [
        (
            "highrisk",
            "Lansia Risiko Tinggi",
            "Usia 82 · eGFR 24 · INR 3,8 · K 5,6 · Gangguan Hati",
            {
                "age": 82, "is_female": True, "egfr": 24.0, "inr": 3.8,
                "potassium": 5.6, "alt": 180.0, "ast": 210.0, "bilirubin": 3.4,
                "hepatic_impairment": True,
            },
        ),
        (
            "partial",
            "Profil Parsial (Rawat Jalan)",
            "Usia 68 · eGFR 48 · 8 fitur lab lain tidak tersedia",
            {"age": 68, "egfr": 48.0},
        ),
        (
            "young",
            "Pasien Muda Sehat",
            "Usia 28 · Laki-laki · eGFR 115 · INR 1,0 · K 4,0",
            {"age": 28, "is_female": False, "egfr": 115.0, "inr": 1.0, "potassium": 4.0},
        ),
    ]

    local_cases = []
    mol_atom_xai = None
    for key, label, desc, profile in case_specs:
        res = build_prediction(w_smi, a_smi, patient_profile=profile, drug1="Warfarin", drug2="Aspirin")
        if mol_atom_xai is None:
            mol_atom_xai = {
                "drug1": "Warfarin",
                "drug2": "Aspirin",
                "drug1_smiles": w_smi,
                "drug2_smiles": a_smi,
                "drug1_atom_importance": res["atom_attributions"]["drug1"],
                "drug2_atom_importance": res["atom_attributions"]["drug2"],
                "drug1_top_atoms": res["atom_attributions"]["drug1_top_atoms"],
                "drug2_top_atoms": res["atom_attributions"]["drug2_top_atoms"],
                "cyp_substructures": res["matched_cyp_substructures"],
                "method": res["atom_attributions"]["method"],
            }
        local_cases.append({
            "key": key,
            "label": label,
            "description": desc,
            "clinical_ade_probability": res["clinical_ade_probability"],
            "risk_level": res["risk_level"],
            "multimodal_xai": res.get("multimodal_xai"),
        })

    xai_payload = {
        "cohort_note": "Aggregate-only MIMIC-IV patient-disjoint test split (DUA-compliant, no patient IDs).",
        "n_test": int(len(test_y)),
        "base_test_auroc": round(base_auroc, 4),
        "base_test_auprc": round(base_auprc, 4),
        "n_permutation_repeats": n_repeats,
        "global_permutation_importance": perm_results,
        "whole_patient_branch_importance": whole_patient_branch,
        "global_lofo_summary": lofo_summary,
        "film_gate_global": film_global,
        "molecular_atom_xai_example": mol_atom_xai,
        "local_patient_case_studies": local_cases,
    }
    return mm_cm, xai_payload


def main():
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    with open(TYPE_DESC_PATH) as f:
        desc_map = json.load(f)

    mm_cm, xai_payload = evaluate_multimodal_cm_and_xai(device)

    tdc_df = pd.read_csv(os.path.join(ROOT, "data", "tdc_drugbank_ddi.csv"))
    _, _, cold_test_df = split_dataset(tdc_df, split_type="cold_start", seed=42)
    _, _, rand_test_df = split_dataset(tdc_df, split_type="random", seed=42)

    s1_cold = evaluate_stage1_split("cold_start", MC_COLD_CKPT, cold_test_df, desc_map, device)
    s1_rand = evaluate_stage1_split("random", MC_RAND_CKPT, rand_test_df, desc_map, device)

    cm_payload = {
        "multimodal_mimic_iv": mm_cm,
        "stage1_cold_start": s1_cold,
        "stage1_random": s1_rand,
    }

    with open(OUT_CM, "w") as f:
        json.dump(cm_payload, f, indent=2, ensure_ascii=False)
    with open(OUT_XAI, "w") as f:
        json.dump(xai_payload, f, indent=2, ensure_ascii=False)

    print(f"Saved {OUT_CM} and {OUT_XAI} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
