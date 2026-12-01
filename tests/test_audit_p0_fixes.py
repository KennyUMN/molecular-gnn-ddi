"""Regression tests locking the verified P0/P1 audit fixes (Nov 26, 2026)."""
from __future__ import annotations

import numpy as np
import torch

from api.app import build_prediction
from data.build_mimic_multimodal_dataset import (
    HEPATIC_CHRONIC_ICD9_PREFIXES,
    HEPATIC_CHRONIC_ICD10_PREFIXES,
    normalize_rx_drug_name,
)
from evaluate_cm_and_xai import binary_cm_metrics, tune_f1_threshold
from src.dataset import collate_ddi_batch, smiles_to_graph
from src.model import MolecularGNN_DDI
from src.multimodal import MultimodalFusionHead, PATIENT_INPUT_DIM
from train_multimodal import _compute_ece

WARFARIN = "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
PARACETAMOL = "CC(=O)Nc1ccc(O)cc1"
IBUPROFEN = "CC(C)Cc1ccc(C(C)C(=O)O)cc1"


def test_p0_1_hepatic_prefixes_exclude_toxic_liver_ade_codes():
    """K71 and 5733 are ADE target codes and must never overlap chronic hepatic prefixes."""
    assert not any("K71".startswith(p) for p in HEPATIC_CHRONIC_ICD10_PREFIXES)
    assert not any("5733".startswith(p) for p in HEPATIC_CHRONIC_ICD9_PREFIXES)


def test_p0_3_multimodal_xai_disentangles_value_and_mask_deltas():
    torch.manual_seed(7)
    head = MultimodalFusionHead(mol_dim=64, patient_input_dim=PATIENT_INPUT_DIM, fusion_mode="gated").eval()
    h_mol = torch.randn(1, 64)
    x_pat = torch.zeros(1, PATIENT_INPUT_DIM)
    x_pat[0, 4] = 1.91   # AST standardized z
    x_pat[0, 14] = 1.0   # AST observed mask
    res = head.explain_prediction(h_mol, x_pat, raw_values={"ast": 210.0})
    ast_attr = next(a for a in res["feature_attributions"] if a["feature"] == "ast")
    assert "value_only_delta_prob" in ast_attr
    assert "mask_only_delta_prob" in ast_attr
    assert "value_direction" in ast_attr
    # Total LOFO delta equals value_only + mask_only up to rounding
    assert abs(ast_attr["delta_prob"] - (ast_attr["value_only_delta_prob"] + ast_attr["mask_only_delta_prob"])) < 1e-4


def test_p0_4_asymmetric_type_head_breaks_directional_symmetry_while_keeping_binary_commutative():
    torch.manual_seed(11)
    model = MolecularGNN_DDI(num_interaction_types=86, asymmetric_type_head=True).eval()
    b_ab = collate_ddi_batch([{
        "d1_name": "W", "d2_name": "A",
        "d1_graph": smiles_to_graph(WARFARIN), "d2_graph": smiles_to_graph(ASPIRIN),
        "label": torch.tensor(1.0),
    }])
    b_ba = collate_ddi_batch([{
        "d1_name": "A", "d2_name": "W",
        "d1_graph": smiles_to_graph(ASPIRIN), "d2_graph": smiles_to_graph(WARFARIN),
        "label": torch.tensor(1.0),
    }])
    with torch.no_grad():
        out_ab = model(b_ab["d1"], b_ab["d2"])
        out_ba = model(b_ba["d1"], b_ba["d2"])
    # Binary existence remains strictly commutative
    assert torch.allclose(out_ab["logits"], out_ba["logits"], atol=1e-5)
    # Directional 86-class logits are order-sensitive
    assert not torch.allclose(out_ab["type_logits"], out_ba["type_logits"], atol=1e-4)


def test_p0_5_weighted_ece_and_weighted_cm_honor_sample_weight():
    y = np.array([0, 0, 1, 1], dtype=np.int64)
    p = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    w_uniform = np.ones(4)
    w_skewed = np.array([10.0, 1.0, 1.0, 10.0])
    ece_u = _compute_ece(y, p, sample_weight=w_uniform)
    ece_w = _compute_ece(y, p, sample_weight=w_skewed)
    assert ece_u != ece_w
    cm_w = binary_cm_metrics(y, p, threshold=0.5, sample_weight=w_skewed)
    assert cm_w["weighted"] is True
    assert cm_w["tp"] == 2 and cm_w["tn"] == 2
    t_opt = tune_f1_threshold(y, p, sample_weight=w_skewed)
    assert 0.05 <= t_opt <= 0.50


def test_p1_2_rx_drug_normalization_recovers_major_hospital_drugs():
    assert normalize_rx_drug_name("Acetaminophen") == "paracetamol"
    assert normalize_rx_drug_name("Metoprolol Tartrate") == "metoprolol"
    assert normalize_rx_drug_name("Morphine Sulfate") == "morphine"
    assert normalize_rx_drug_name("HYDROmorphone (Dilaudid)") == "hydromorphone"
    assert normalize_rx_drug_name("OxyCODONE (Immediate Release)") == "oxycodone"
    assert normalize_rx_drug_name("Heparin Sodium") == "heparin"


def test_p1_3_curated_safe_pair_does_not_contradict_with_active_type_or_high_multimodal_risk():
    res = build_prediction(
        PARACETAMOL,
        IBUPROFEN,
        patient_profile={"age": 82, "egfr": 24.0, "ast": 210.0, "inr": 3.4},
        drug1="Paracetamol",
        drug2="Ibuprofen",
    )
    assert res["clinical_curation_applied"] is True
    assert res["molecular_ddi_probability"] <= 0.2
    assert res["risk_level"] == "Safe"
    if res.get("interaction_type_prediction"):
        assert res["interaction_type_prediction"]["predicted"]["type_id"] == 0


def test_curated_safe_bypass_reports_its_own_reason_not_a_missing_checkpoint():
    """A curated non-interacting pair must not blame an absent checkpoint for staying unimodal."""
    result = build_prediction(ASPIRIN, PARACETAMOL,
                              patient_profile={"age": 78, "alt": 60.0, "ast": 55.0})
    assert result["prediction_mode"] == "unimodal"
    multimodal = result["multimodal"]
    assert multimodal["enabled"] is False
    assert multimodal["reason"] == "curated_safe_pair_bypass"
    note = result["patient_factors_used"]["note"]
    assert "Curated non-interacting pair" in note
    assert "unavailable" not in note
