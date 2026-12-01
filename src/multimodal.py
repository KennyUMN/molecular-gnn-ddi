"""Hybrid Unimodal / Multimodal DDI model fusing frozen 64-dim GNN embeddings with MIMIC-IV patient data.

Architecture:
  - Unimodal branch (drugs only):
      Drug A, Drug B -> MolecularGNN_DDI -> 512 -> 128 -> 64 (h_mol) -> 1 (unimodal logit, TDC DrugBank)
  - Multimodal branch (drugs + patient data):
      h_mol (64-dim, FROZEN from pretrained MolecularGNN_DDI)
      + PatientEncoder(x_patient) -> h_pat (patient_dim)
      -> Fusion (gated FiLM + concat, or concat) -> Multimodal MLP -> 1 (MIMIC-IV proven ADE logit)

Why this replaces Stage 2 logit penalties:
  The previous Stage 2 added unvalidated literature deltas in logit space. This hybrid model
  learns patient-conditional interaction risk directly from MIMIC-IV patients with proven
  concurrent consumption of interacting drugs and observed clinical adverse drug events (ADEs),
  while preserving the exact unimodal GNN prediction whenever no patient data is provided.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


# Ordered clinical feature schema shared across MIMIC-IV cohort building, training, and API serving.
# Each feature contributes 2 dimensions to the input tensor: [standardized_value, is_observed_mask].
PATIENT_FEATURE_SPECS: Tuple[Dict[str, Any], ...] = (
    {"name": "age", "kind": "continuous", "log1p": False, "clip": (18.0, 100.0)},
    {"name": "is_female", "kind": "binary", "log1p": False, "clip": (0.0, 1.0)},
    {"name": "egfr", "kind": "continuous", "log1p": False, "clip": (5.0, 140.0)},
    {"name": "alt", "kind": "continuous", "log1p": True, "clip": (0.0, 5000.0)},
    {"name": "ast", "kind": "continuous", "log1p": True, "clip": (0.0, 5000.0)},
    {"name": "bilirubin", "kind": "continuous", "log1p": True, "clip": (0.0, 40.0)},
    {"name": "potassium", "kind": "continuous", "log1p": False, "clip": (2.0, 8.0)},
    {"name": "inr", "kind": "continuous", "log1p": True, "clip": (0.5, 15.0)},
    {"name": "hepatic_impairment", "kind": "binary", "log1p": False, "clip": (0.0, 1.0)},
    {"name": "is_pregnant", "kind": "binary", "log1p": False, "clip": (0.0, 1.0)},
)

PATIENT_FEATURE_NAMES: Tuple[str, ...] = tuple(spec["name"] for spec in PATIENT_FEATURE_SPECS)
PATIENT_INPUT_DIM: int = len(PATIENT_FEATURE_SPECS) * 2  # 10 values + 10 observation masks = 20

# Accepted aliases in API/client patient_profile dictionaries
CLINICAL_PROFILE_KEYS = frozenset(
    list(PATIENT_FEATURE_NAMES) + ["sex", "gender", "creatinine"]
)


def egfr_ckd_epi_2021(creatinine_mg_dl: float, age: float, is_female: bool) -> float:
    """Race-free CKD-EPI 2021 eGFR equation (mL/min/1.73 m^2)."""
    scr = max(float(creatinine_mg_dl), 0.1)
    age_val = max(float(age), 18.0)
    kappa = 0.7 if is_female else 0.9
    alpha = -0.241 if is_female else -0.302
    sex_factor = 1.012 if is_female else 1.0
    ratio = scr / kappa
    egfr = 142.0 * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200) * (0.9938 ** age_val) * sex_factor
    return float(np.clip(egfr, 5.0, 140.0))


def _parse_finite_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _parse_bool_flag(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        if not math.isfinite(float(val)):
            return None
        return 1.0 if float(val) > 0 else 0.0
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes", "ya", "f", "female", "perempuan", "wanita"):
            return 1.0
        if s in ("false", "0", "no", "tidak", "m", "male", "laki-laki", "pria"):
            return 0.0
    return None


def parse_patient_profile(profile: Optional[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    """Extract canonical MIMIC-IV clinical features from an arbitrary patient_profile dict."""
    parsed: Dict[str, Optional[float]] = {name: None for name in PATIENT_FEATURE_NAMES}
    if not isinstance(profile, dict):
        return parsed

    parsed["age"] = _parse_finite_float(profile.get("age"))

    # Accept is_female, sex, or gender
    if "is_female" in profile and profile.get("is_female") is not None:
        parsed["is_female"] = _parse_bool_flag(profile.get("is_female"))
    elif "sex" in profile and profile.get("sex") is not None:
        parsed["is_female"] = _parse_bool_flag(profile.get("sex"))
    elif "gender" in profile and profile.get("gender") is not None:
        parsed["is_female"] = _parse_bool_flag(profile.get("gender"))

    parsed["egfr"] = _parse_finite_float(profile.get("egfr"))
    # Derive eGFR from serum creatinine if eGFR was not given directly
    if parsed["egfr"] is None and profile.get("creatinine") is not None:
        creat = _parse_finite_float(profile.get("creatinine"))
        if creat is not None and creat > 0:
            age_for_egfr = parsed["age"] if parsed["age"] is not None else 60.0
            female_for_egfr = bool(parsed["is_female"] == 1.0) if parsed["is_female"] is not None else False
            parsed["egfr"] = egfr_ckd_epi_2021(creat, age_for_egfr, female_for_egfr)

    for lab_key in ("alt", "ast", "bilirubin", "potassium", "inr"):
        val = _parse_finite_float(profile.get(lab_key))
        if val is not None and val >= 0:
            parsed[lab_key] = val

    parsed["hepatic_impairment"] = _parse_bool_flag(profile.get("hepatic_impairment"))
    parsed["is_pregnant"] = _parse_bool_flag(profile.get("is_pregnant"))
    return parsed


def has_clinical_patient_data(profile: Optional[Dict[str, Any]]) -> bool:
    """Return True iff `profile` carries at least one valid MIMIC-IV clinical feature."""
    if not isinstance(profile, dict) or not profile:
        return False
    parsed = parse_patient_profile(profile)
    return any(v is not None for v in parsed.values())


@dataclass
class PatientFeatureNormalizer:
    """Fits per-feature mean/std strictly on the training split and encodes dicts/arrays to 20-dim vectors."""

    means: Dict[str, float]
    stds: Dict[str, float]

    @classmethod
    def fit(cls, raw_matrix: np.ndarray) -> "PatientFeatureNormalizer":
        """Fit normalization stats on (N, 10) float array where NaN indicates missingness."""
        if raw_matrix.ndim != 2 or raw_matrix.shape[1] != len(PATIENT_FEATURE_SPECS):
            raise ValueError(f"Expected shape (N, {len(PATIENT_FEATURE_SPECS)}), got {raw_matrix.shape}")
        means: Dict[str, float] = {}
        stds: Dict[str, float] = {}
        for idx, spec in enumerate(PATIENT_FEATURE_SPECS):
            col = raw_matrix[:, idx].astype(np.float64)
            valid = col[np.isfinite(col)]
            lo, hi = spec["clip"]
            if valid.size == 0:
                means[spec["name"]] = 0.0
                stds[spec["name"]] = 1.0
                continue
            clipped = np.clip(valid, lo, hi)
            if spec["log1p"]:
                clipped = np.log1p(np.maximum(clipped, 0.0))
            if spec["kind"] == "binary":
                means[spec["name"]] = 0.0
                stds[spec["name"]] = 1.0
            else:
                m = float(np.mean(clipped))
                s = float(np.std(clipped))
                means[spec["name"]] = m
                stds[spec["name"]] = s if s > 1e-6 else 1.0
        return cls(means=means, stds=stds)

    def transform_array(self, raw_matrix: np.ndarray) -> np.ndarray:
        """Transform (N, 10) raw float array (NaN = missing) -> (N, 20) float32 [values, masks]."""
        n_rows = raw_matrix.shape[0]
        n_feat = len(PATIENT_FEATURE_SPECS)
        out = np.zeros((n_rows, n_feat * 2), dtype=np.float32)
        for idx, spec in enumerate(PATIENT_FEATURE_SPECS):
            col = raw_matrix[:, idx].astype(np.float64)
            observed = np.isfinite(col)
            out[:, n_feat + idx] = observed.astype(np.float32)
            if not np.any(observed):
                continue
            lo, hi = spec["clip"]
            vals = np.clip(col[observed], lo, hi)
            if spec["log1p"]:
                vals = np.log1p(np.maximum(vals, 0.0))
            if spec["kind"] == "binary":
                normed = vals
            else:
                normed = (vals - self.means[spec["name"]]) / self.stds[spec["name"]]
                normed = np.clip(normed, -6.0, 6.0)
            out[observed, idx] = normed.astype(np.float32)
        return out

    def transform_profile(self, profile: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, float]]:
        """Encode a single patient_profile dict -> ((20,) float32 array, dict of used raw features)."""
        parsed = parse_patient_profile(profile)
        row = np.full((1, len(PATIENT_FEATURE_SPECS)), np.nan, dtype=np.float64)
        used: Dict[str, float] = {}
        for idx, name in enumerate(PATIENT_FEATURE_NAMES):
            val = parsed[name]
            if val is not None:
                row[0, idx] = val
                used[name] = round(float(val), 4)
        vec = self.transform_array(row)[0]
        return vec, used

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_names": list(PATIENT_FEATURE_NAMES),
            "means": dict(self.means),
            "stds": dict(self.stds),
        }

    @classmethod
    def identity(cls) -> "PatientFeatureNormalizer":
        return cls(
            means={name: 0.0 for name in PATIENT_FEATURE_NAMES},
            stds={name: 1.0 for name in PATIENT_FEATURE_NAMES},
        )

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "PatientFeatureNormalizer":
        return cls(
            means={k: float(v) for k, v in payload["means"].items()},
            stds={k: float(v) for k, v in payload["stds"].items()},
        )


class MultimodalFusionHead(nn.Module):
    """Trainable MIMIC-IV patient encoder + fusion head grafted onto the frozen 64-dim GNN layer.

    Takes:
      - h_mol: (B, 64) frozen molecular pair embedding from MolecularGNN_DDI.classifier[:6]
      - x_pat: (B, 20) standardized MIMIC-IV patient features + missingness masks
    Outputs:
      - logit: (B,) predicted log-odds of proven clinical adverse drug interaction in MIMIC-IV
    """

    def __init__(
        self,
        mol_dim: int = 64,
        patient_input_dim: int = PATIENT_INPUT_DIM,
        patient_hidden_dim: int = 32,
        fusion_hidden_dim: int = 64,
        fusion_mode: str = "gated",
        dropout: float = 0.2,
    ):
        super().__init__()
        if fusion_mode not in ("gated", "concat"):
            raise ValueError(f"Unsupported fusion_mode={fusion_mode!r}; expected 'gated' or 'concat'")
        self.mol_dim = mol_dim
        self.patient_input_dim = patient_input_dim
        self.patient_hidden_dim = patient_hidden_dim
        self.fusion_hidden_dim = fusion_hidden_dim
        self.fusion_mode = fusion_mode

        self.patient_encoder = nn.Sequential(
            nn.Linear(patient_input_dim, patient_hidden_dim),
            nn.LayerNorm(patient_hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(patient_hidden_dim, patient_hidden_dim),
            nn.LayerNorm(patient_hidden_dim),
            nn.LeakyReLU(0.2),
        )

        # Normalize the frozen 64-dim molecular embedding so scales match the patient branch
        self.mol_norm = nn.LayerNorm(mol_dim)

        if fusion_mode == "gated":
            # FiLM modulation: patient clinical state modulates molecular interaction channels
            self.film = nn.Linear(patient_hidden_dim, mol_dim * 2)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        else:
            self.film = None

        fused_dim = mol_dim + patient_hidden_dim
        self.head = nn.Sequential(
            nn.Linear(fused_dim, fusion_hidden_dim),
            nn.LayerNorm(fusion_hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, 1),
        )

    def forward(self, h_mol: torch.Tensor, x_pat: torch.Tensor) -> torch.Tensor:
        h_m = self.mol_norm(h_mol)
        h_p = self.patient_encoder(x_pat)
        if self.film is not None:
            gamma, beta = self.film(h_p).chunk(2, dim=-1)
            h_m = h_m * (1.0 + 0.5 * torch.tanh(gamma)) + beta
        fused = torch.cat([h_m, h_p], dim=-1)
        return self.head(fused).squeeze(-1)

    def explain_prediction(
        self,
        h_mol: torch.Tensor,
        x_pat: torch.Tensor,
        raw_values: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Post-hoc XAI for a single multimodal prediction (batch size 1).

        Computes:
          1. Exact Leave-One-Feature-Out (LOFO) occlusion in probability & logit space:
             masks each observed clinical feature (value=0, mask=0) to measure its exact
             marginal contribution inside the trained neural fusion head.
          2. Gradient x Input sensitivity on `x_pat` (value + mask channels).
          3. Modality share (molecular `h_mol` vs clinical `x_pat` vs baseline) & FiLM gate stats.
        """
        if h_mol.dim() == 1:
            h_mol = h_mol.unsqueeze(0)
        if x_pat.dim() == 1:
            x_pat = x_pat.unsqueeze(0)
        if h_mol.shape[0] != 1 or x_pat.shape[0] != 1:
            raise ValueError("explain_prediction expects batch size 1")

        was_training = self.training
        self.eval()
        n_feat = len(PATIENT_FEATURE_NAMES)
        try:
            # 1. Forward + Gradient x Input wrt x_pat and h_mol
            h_m_in = h_mol.detach().clone().requires_grad_(True)
            x_p_in = x_pat.detach().clone().requires_grad_(True)
            logit_full = self.forward(h_m_in, x_p_in)[0]
            prob_full = torch.sigmoid(logit_full)
            logit_full.backward()

            grad_x = x_p_in.grad[0].detach().cpu().numpy()
            val_x = x_p_in[0].detach().cpu().numpy()
            grad_m = h_m_in.grad[0].detach().cpu().numpy()
            val_m = h_m_in[0].detach().cpu().numpy()
            mol_grad_x_input_l1 = float(np.abs(grad_m * val_m).sum())
            pat_grad_x_input_l1 = float(np.abs(grad_x * val_x).sum())

            with torch.no_grad():
                # 2. Modality baselines + FiLM gate diagnostics
                zero_pat = torch.zeros_like(x_pat)
                zero_mol = torch.zeros_like(h_mol)
                logit_mol_only = float(self.forward(h_mol, zero_pat)[0].item())
                prob_mol_only = float(torch.sigmoid(torch.tensor(logit_mol_only)).item())
                logit_pat_only = float(self.forward(zero_mol, x_pat)[0].item())
                prob_pat_only = float(torch.sigmoid(torch.tensor(logit_pat_only)).item())
                logit_empty = float(self.forward(zero_mol, zero_pat)[0].item())
                prob_empty = float(torch.sigmoid(torch.tensor(logit_empty)).item())

                film_stats = None
                if self.film is not None:
                    h_p = self.patient_encoder(x_pat)
                    gamma, beta = self.film(h_p).chunk(2, dim=-1)
                    scale_shift = 0.5 * torch.tanh(gamma)
                    film_stats = {
                        "mean_abs_scale_shift": round(float(scale_shift.abs().mean().item()), 4),
                        "max_abs_scale_shift": round(float(scale_shift.abs().max().item()), 4),
                        "beta_l2_norm": round(float(beta.norm(p=2).item()), 4),
                    }

                # 3. Exact LOFO (masking ablation) + disentangled value-only vs mask-only
                #    counterfactuals so healthcare ordering/missingness bias is separated
                #    from physiological lab deviation (Audit P0-3 fix).
                full_logit_f = float(logit_full.item())
                full_prob_f = float(prob_full.item())
                attributions = []
                for idx, name in enumerate(PATIENT_FEATURE_NAMES):
                    is_obs = bool(val_x[n_feat + idx] > 0.5)
                    if not is_obs:
                        continue
                    # Counterfactual A: neutralize value only (impute train mean 0.0, keep mask=1.0)
                    x_val_neutral = x_pat.clone()
                    x_val_neutral[0, idx] = 0.0
                    l_val_neutral = float(self.forward(h_mol, x_val_neutral)[0].item())
                    p_val_neutral = float(torch.sigmoid(torch.tensor(l_val_neutral)).item())

                    # Counterfactual B: remove observation entirely (val=0.0, mask=0.0)
                    x_masked = x_val_neutral.clone()
                    x_masked[0, n_feat + idx] = 0.0
                    l_wo = float(self.forward(h_mol, x_masked)[0].item())
                    p_wo = float(torch.sigmoid(torch.tensor(l_wo)).item())

                    delta_p = full_prob_f - p_wo
                    delta_l = full_logit_f - l_wo
                    value_only_delta_p = full_prob_f - p_val_neutral
                    mask_only_delta_p = p_val_neutral - p_wo
                    gxi = float(grad_x[idx] * val_x[idx] + grad_x[n_feat + idx] * val_x[n_feat + idx])
                    attributions.append({
                        "feature": name,
                        "raw_value": raw_values.get(name) if raw_values else None,
                        "delta_prob": round(delta_p, 5),
                        "value_only_delta_prob": round(value_only_delta_p, 5),
                        "mask_only_delta_prob": round(mask_only_delta_p, 5),
                        "delta_logit": round(delta_l, 4),
                        "grad_x_input": round(gxi, 4),
                        "direction": "increases_risk" if delta_p > 0 else ("decreases_risk" if delta_p < 0 else "neutral"),
                        "value_direction": "increases_risk" if value_only_delta_p > 0 else ("decreases_risk" if value_only_delta_p < 0 else "neutral"),
                    })

                attributions.sort(key=lambda r: abs(r["delta_prob"]), reverse=True)
                denom = mol_grad_x_input_l1 + pat_grad_x_input_l1
                mol_share = (mol_grad_x_input_l1 / denom) if denom > 1e-12 else 0.5

                return {
                    "enabled": True,
                    "method": "exact_lofo_masking_and_grad_x_input",
                    "full_probability": round(full_prob_f, 5),
                    "baseline_no_patient_probability": round(prob_mol_only, 5),
                    "baseline_no_molecule_probability": round(prob_pat_only, 5),
                    "baseline_empty_probability": round(prob_empty, 5),
                    "net_patient_delta_prob": round(full_prob_f - prob_mol_only, 5),
                    "net_molecule_delta_prob": round(full_prob_f - prob_pat_only, 5),
                    "modality_grad_share": {
                        "molecular_h_mol": round(mol_share, 4),
                        "patient_clinical": round(1.0 - mol_share, 4),
                    },
                    "film_gate": film_stats,
                    "feature_attributions": attributions,
                }
        finally:
            if was_training:
                self.train()


class HybridMultimodalDDI(nn.Module):
    """Hybrid model supporting both unimodal (drugs-only) and multimodal (drugs + MIMIC-IV patient) inference.

    The MolecularGNN_DDI backbone is frozen up through the 64-dim MLP bottleneck (`classifier[:6]`).
    - When `patient_features is None` (UNIMODAL): returns `backbone.classifier[6](h_mol)` (exact TDC DrugBank GNN).
    - When `patient_features is not None` (MULTIMODAL): fuses frozen `h_mol` (64-dim) with patient
      features via `MultimodalFusionHead` trained on MIMIC-IV proven ADE outcomes.
    """

    def __init__(
        self,
        backbone: nn.Module,
        fusion_head: Optional[MultimodalFusionHead] = None,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        self.backbone = backbone
        mol_dim = getattr(backbone, "hidden_dim", 64)
        self.fusion_head = fusion_head if fusion_head is not None else MultimodalFusionHead(mol_dim=mol_dim)
        self._freeze_backbone = freeze_backbone
        if freeze_backbone:
            self.freeze_backbone()

    def freeze_backbone(self) -> None:
        """Freeze all parameters of the molecular GNN backbone through the 64-dim layer."""
        self._freeze_backbone = True
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

    def train(self, mode: bool = True) -> "HybridMultimodalDDI":
        """Keep the frozen backbone strictly in eval() mode during training so Dropout stays off."""
        super().train(mode)
        if self._freeze_backbone:
            self.backbone.eval()
        return self

    def forward(
        self,
        graph1: Dict[str, Any],
        graph2: Dict[str, Any],
        patient_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        with torch.no_grad():
            h_mol, unimodal_logit = self.backbone.extract_pair_embedding(graph1, graph2)
            unimodal_prob = torch.sigmoid(unimodal_logit)
            type_logits = (
                self.backbone.type_classifier(h_mol)
                if getattr(self.backbone, "type_classifier", None) is not None
                else None
            )
            type_probs = torch.softmax(type_logits, dim=-1) if type_logits is not None else None

        if patient_features is None:
            return {
                "mode": "unimodal",
                "outcome_source": "tdc_drugbank",
                "logits": unimodal_logit,
                "prob": unimodal_prob,
                "unimodal_logit": unimodal_logit,
                "unimodal_prob": unimodal_prob,
                "clinical_ade_prob": None,
                "type_logits": type_logits,
                "type_probs": type_probs,
                "h_mol": h_mol,
            }

        multimodal_logit = self.fusion_head(h_mol.detach(), patient_features)
        multimodal_prob = torch.sigmoid(multimodal_logit)
        return {
            "mode": "multimodal",
            "outcome_source": "mimic_iv_proven_ade",
            "logits": multimodal_logit,
            "prob": multimodal_prob,
            "unimodal_logit": unimodal_logit,
            "unimodal_prob": unimodal_prob,
            "clinical_ade_prob": multimodal_prob,
            "type_logits": type_logits,
            "type_probs": type_probs,
            "h_mol": h_mol,
        }

    def explain_multimodal(
        self,
        graph1: Dict[str, Any],
        graph2: Dict[str, Any],
        patient_features: torch.Tensor,
        raw_values: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Extract frozen 64-dim `h_mol` and run post-hoc multimodal XAI on `fusion_head`."""
        with torch.no_grad():
            h_mol, _ = self.backbone.extract_pair_embedding(graph1, graph2)
        return self.fusion_head.explain_prediction(h_mol, patient_features, raw_values=raw_values)
