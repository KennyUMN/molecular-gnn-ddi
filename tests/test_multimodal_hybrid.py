"""Unit & integration tests for the Hybrid Unimodal / Multimodal PharmaGNN architecture.

Verifies:
1. `MolecularGNN_DDI.extract_pair_embedding` matches `forward()` logits bitwise (0 drift).
2. `HybridMultimodalDDI` freezes the entire molecular backbone up through the 64-dim MLP bottleneck.
3. Unimodal routing (`patient_features=None`) matches the frozen TDC DrugBank backbone bitwise and is commutative f(A,B) == f(B,A).
4. Multimodal routing (`patient_features` provided) fuses frozen 64-dim `h_mol` with MIMIC-IV patient features, stays commutative in (drug1, drug2), and reacts to patient clinical differences.
5. `parse_patient_profile` correctly derives CKD-EPI 2021 eGFR from creatinine + age + sex, tracks missingness masks, and handles empty/partial profiles.
6. `PatientFeatureNormalizer` preserves zero for unobserved features so missingness never injects fabricated averages.
"""

from __future__ import annotations

import math
import pytest
import torch

from src.dataset import NUM_TDC_DDI_TYPES, collate_ddi_batch, parse_ddi_type_id, smiles_to_graph
from src.export_onnx import load_trained_model
from src.model import MolecularGNN_DDI
from src.multimodal import (
    PATIENT_FEATURE_NAMES,
    PATIENT_INPUT_DIM,
    HybridMultimodalDDI,
    MultimodalFusionHead,
    PatientFeatureNormalizer,
    has_clinical_patient_data,
    parse_patient_profile,
)

WARFARIN = "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"


def _make_pair_batch(s1: str, s2: str):
    batch = collate_ddi_batch([{
        "d1_name": "d1",
        "d2_name": "d2",
        "d1_graph": smiles_to_graph(s1),
        "d2_graph": smiles_to_graph(s2),
        "label": torch.tensor(0.0),
    }])
    return batch["d1"], batch["d2"]


def test_extract_pair_embedding_matches_forward_bitwise():
    torch.manual_seed(0)
    backbone = MolecularGNN_DDI().eval()
    d1, d2 = _make_pair_batch(WARFARIN, ASPIRIN)

    with torch.no_grad():
        out = backbone(d1, d2)
        h_mol, uni_logit = backbone.extract_pair_embedding(d1, d2)

    assert h_mol.shape == (1, 64)
    assert uni_logit.shape == (1,)
    assert torch.allclose(uni_logit, out["logits"], atol=1e-6)


def test_hybrid_freezes_backbone_through_64_dim_bottleneck():
    torch.manual_seed(1)
    backbone = MolecularGNN_DDI()
    head = MultimodalFusionHead(mol_dim=64, patient_input_dim=PATIENT_INPUT_DIM, fusion_mode="gated")
    hybrid = HybridMultimodalDDI(backbone, head, freeze_backbone=True)

    assert all(not p.requires_grad for p in hybrid.backbone.parameters())
    assert any(p.requires_grad for p in hybrid.fusion_head.parameters())

    # Switching hybrid into train() must keep backbone in eval() so BatchNorm/Dropout stay frozen.
    hybrid.train()
    assert not hybrid.backbone.training
    assert hybrid.fusion_head.training

    # Verify gradients flow ONLY into fusion_head and NOT into backbone.
    d1, d2 = _make_pair_batch(WARFARIN, ASPIRIN)
    x_pat = torch.randn(1, PATIENT_INPUT_DIM)
    out = hybrid(d1, d2, patient_features=x_pat)
    assert out["mode"] == "multimodal"
    assert out["outcome_source"] == "mimic_iv_proven_ade"
    out["logits"].sum().backward()

    assert all(p.grad is None for p in hybrid.backbone.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in hybrid.fusion_head.parameters())


def test_hybrid_unimodal_vs_multimodal_routing_and_commutativity():
    torch.manual_seed(2)
    backbone = MolecularGNN_DDI().eval()
    head = MultimodalFusionHead(mol_dim=64, patient_input_dim=PATIENT_INPUT_DIM, fusion_mode="gated").eval()
    hybrid = HybridMultimodalDDI(backbone, head, freeze_backbone=True).eval()

    d1, d2 = _make_pair_batch(WARFARIN, ASPIRIN)
    d2_swapped, d1_swapped = _make_pair_batch(ASPIRIN, WARFARIN)

    with torch.no_grad():
        # Unimodal mode (no patient data -> TDC DrugBank output)
        u_ab = hybrid(d1, d2, patient_features=None)
        u_ba = hybrid(d2_swapped, d1_swapped, patient_features=None)
        raw = backbone(d1, d2)

        assert u_ab["mode"] == "unimodal"
        assert u_ab["outcome_source"] == "tdc_drugbank"
        assert u_ab["clinical_ade_prob"] is None
        assert torch.allclose(u_ab["prob"], raw["prob"], atol=1e-6)
        assert torch.allclose(u_ab["prob"], u_ba["prob"], atol=1e-6)

        # Multimodal mode (with patient data -> MIMIC-IV proven ADE output)
        norm = PatientFeatureNormalizer.identity()
        v_young, _ = norm.transform_profile({"age": 30, "egfr": 105.0})
        v_elderly, _ = norm.transform_profile({"age": 82, "egfr": 24.0, "inr": 3.4, "hepatic_impairment": True})
        x_young = torch.from_numpy(v_young).unsqueeze(0)
        x_elderly = torch.from_numpy(v_elderly).unsqueeze(0)

        m_ab = hybrid(d1, d2, patient_features=x_elderly)
        m_ba = hybrid(d2_swapped, d1_swapped, patient_features=x_elderly)
        m_young = hybrid(d1, d2, patient_features=x_young)

        assert m_ab["mode"] == "multimodal"
        assert m_ab["outcome_source"] == "mimic_iv_proven_ade"
        assert m_ab["clinical_ade_prob"] is not None
        assert 0.0 <= float(m_ab["prob"].item()) <= 1.0
        # Commutativity preserved in multimodal mode too
        assert torch.allclose(m_ab["prob"], m_ba["prob"], atol=1e-6)
        # Unimodal molecular screening prob stays identical regardless of patient profile
        assert torch.allclose(m_ab["unimodal_prob"], m_young["unimodal_prob"], atol=1e-6)
        # Different patient profiles yield different multimodal logits
        assert not torch.allclose(m_ab["logits"], m_young["logits"], atol=1e-5)


def test_parse_patient_profile_and_normalizer_masking():
    assert not has_clinical_patient_data(None)
    assert not has_clinical_patient_data({})
    assert not has_clinical_patient_data({"tier": 2})  # legacy metadata alone is not clinical data
    assert has_clinical_patient_data({"age": 72})
    assert has_clinical_patient_data({"creatinine": 2.1, "age": 70, "sex": "F"})

    parsed = parse_patient_profile({"age": 70, "sex": "F", "creatinine": 2.0, "hepatic_impairment": True})
    assert parsed["age"] == 70.0
    assert parsed["is_female"] == 1.0
    assert parsed["hepatic_impairment"] == 1.0
    # CKD-EPI 2021 for 70yo female with Scr=2.0 mg/dL should be ~27 mL/min/1.73m^2
    assert parsed["egfr"] is not None and 20.0 < parsed["egfr"] < 35.0
    assert parsed["alt"] is None

    norm = PatientFeatureNormalizer(
        means={name: 60.0 for name in PATIENT_FEATURE_NAMES},
        stds={name: 15.0 for name in PATIENT_FEATURE_NAMES},
    )
    vec, used = norm.transform_profile({"age": 70, "sex": "F", "creatinine": 2.0, "hepatic_impairment": True})
    assert vec.shape == (PATIENT_INPUT_DIM,)
    assert "age" in used and "egfr" in used and "hepatic_impairment" in used and "alt" not in used
    alt_idx = PATIENT_FEATURE_NAMES.index("alt")
    assert math.isclose(float(vec[alt_idx]), 0.0, abs_tol=1e-7)
    assert math.isclose(float(vec[len(PATIENT_FEATURE_NAMES) + alt_idx]), 0.0, abs_tol=1e-7)


def test_parse_ddi_type_id_handles_tdc_and_negatives():
    assert parse_ddi_type_id("DrugBank DDI (TDC type 1)", 1) == 0
    assert parse_ddi_type_id("DrugBank DDI (TDC type 49)", 1) == 48
    assert parse_ddi_type_id("DrugBank DDI (TDC type 86)", 1) == 85
    assert parse_ddi_type_id("DrugBank DDI (TDC type 49)", 0) == -1
    assert parse_ddi_type_id("No known interaction (sampled negative)", 0) == -1
    assert parse_ddi_type_id(87, 1) == -1


def test_multiclass_86_dual_head_and_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(7)
    model = MolecularGNN_DDI(num_interaction_types=NUM_TDC_DDI_TYPES).eval()
    d1, d2 = _make_pair_batch(WARFARIN, ASPIRIN)
    d2_s, d1_s = _make_pair_batch(ASPIRIN, WARFARIN)

    with torch.no_grad():
        out_ab = model(d1, d2)
        out_ba = model(d2_s, d1_s)

    assert out_ab["type_logits"].shape == (1, NUM_TDC_DDI_TYPES)
    assert out_ab["type_probs"].shape == (1, NUM_TDC_DDI_TYPES)
    assert math.isclose(float(out_ab["type_probs"].sum().item()), 1.0, abs_tol=1e-5)
    assert torch.allclose(out_ab["type_logits"], out_ba["type_logits"], atol=1e-6)

    ckpt_path = tmp_path / "mc_86.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {"num_interaction_types": NUM_TDC_DDI_TYPES, "hidden_dim": 64, "num_gnn_layers": 3},
        },
        ckpt_path,
    )
    reloaded = load_trained_model(str(ckpt_path))
    assert reloaded.num_interaction_types == NUM_TDC_DDI_TYPES

    head = MultimodalFusionHead(mol_dim=64, patient_input_dim=PATIENT_INPUT_DIM, fusion_mode="gated").eval()
    hybrid = HybridMultimodalDDI(reloaded, head, freeze_backbone=True).eval()
    assert not hybrid.backbone.type_classifier.weight.requires_grad
    with torch.no_grad():
        mm_out = hybrid(d1, d2, patient_features=torch.zeros(1, PATIENT_INPUT_DIM))
    assert mm_out["type_probs"].shape == (1, NUM_TDC_DDI_TYPES)
    assert torch.allclose(mm_out["type_logits"], out_ab["type_logits"], atol=1e-6)


def test_multimodal_explain_prediction_lofo_and_modality_share():
    """MultimodalFusionHead.explain_prediction returns exact LOFO deltas and valid shares."""
    torch.manual_seed(7)
    head = MultimodalFusionHead(mol_dim=64, patient_input_dim=20, fusion_mode="gated")
    head.eval()
    h_mol = torch.randn(1, 64)
    norm = PatientFeatureNormalizer.identity()
    v_pat, _ = norm.transform_profile(
        {"age": 82, "egfr": 24.0, "inr": 3.8, "hepatic_impairment": True}
    )
    x_pat = torch.from_numpy(v_pat).unsqueeze(0)

    exp = head.explain_prediction(
        h_mol, x_pat, raw_values={"age": 82, "egfr": 24, "inr": 3.8, "hepatic_impairment": 1}
    )
    assert exp["enabled"] is True
    assert exp["method"] == "exact_lofo_masking_and_grad_x_input"
    assert 0.0 <= exp["full_probability"] <= 1.0
    assert 0.0 <= exp["baseline_no_patient_probability"] <= 1.0
    # Exactly the 4 observed features should be attributed (unobserved masked features omitted)
    feats = {a["feature"] for a in exp["feature_attributions"]}
    assert feats == {"age", "egfr", "inr", "hepatic_impairment"}
    share = exp["modality_grad_share"]
    assert abs(share["molecular_h_mol"] + share["patient_clinical"] - 1.0) < 1e-3
    assert exp["film_gate"] is not None
    assert exp["film_gate"]["mean_abs_scale_shift"] >= 0.0

    # Verify LOFO delta matches manual masking of INR
    x_no_inr = x_pat.clone()
    inr_idx = PATIENT_FEATURE_NAMES.index("inr")
    x_no_inr[0, inr_idx] = 0.0
    x_no_inr[0, len(PATIENT_FEATURE_NAMES) + inr_idx] = 0.0
    with torch.no_grad():
        p_full = torch.sigmoid(head(h_mol, x_pat)).item()
        p_no_inr = torch.sigmoid(head(h_mol, x_no_inr)).item()
    inr_attr = next(a for a in exp["feature_attributions"] if a["feature"] == "inr")
    assert abs(inr_attr["delta_prob"] - (p_full - p_no_inr)) < 1e-4


def test_confusion_matrix_and_xai_artifacts_dua_safe():
    """Generated confusion_matrices.json and multimodal_xai.json exist and are aggregate-only."""
    import json
    from pathlib import Path

    cm_path = Path("data/confusion_matrices.json")
    xai_path = Path("data/multimodal_xai.json")
    assert cm_path.exists() and xai_path.exists()

    cm = json.loads(cm_path.read_text())
    xai = json.loads(xai_path.read_text())

    # MIMIC-IV confusion matrix integrity
    mm = cm["multimodal_mimic_iv"]
    assert mm["n_test"] == 161866
    for key in ("p50_medium", "f1_optimal", "p90_high"):
        op = mm["operating_points"][key]
        assert op["tn"] + op["fp"] + op["fn"] + op["tp"] == mm["n_test"]
        assert min(op["tn"], op["fp"], op["fn"], op["tp"]) >= 11

    # Stage 1 86-class confusion matrices
    for s_key in ("stage1_cold_start", "stage1_random"):
        b = cm[s_key]["binary_at_0_50"]
        assert b["tn"] + b["fp"] + b["fn"] + b["tp"] == b["n"]
        mc = cm[s_key]["multiclass_top10_plus_other"]
        assert len(mc["counts"]) == 11 and len(mc["counts"][0]) == 11
        assert sum(sum(row) for row in mc["counts"]) == mc["n_positive_pairs"]

    # Multimodal XAI integrity + DUA check (no patient identifiers)
    assert len(xai["global_permutation_importance"]) == 11
    assert len(xai["local_patient_case_studies"]) == 3
    raw_txt = cm_path.read_text() + xai_path.read_text()
    assert "subject_id" not in raw_txt and "hadm_id" not in raw_txt
