"""Strict <= 1e-6 parity gate for the pure-Python M2 multimodal fusion head.

Proves that web/api/index.py's stdlib PureMultimodalFusionHead reproduces
api.app.multimodal_predict() and api.app.build_prediction() (with patient
context) to within 1e-6 across a 25-combination grid spanning elderly, renal
(both direct eGFR and creatinine-derived CKD-EPI 2021), hepatic, pregnancy,
hyperkalemia/anticoagulation, partial-lab, and healthy-baseline profiles, as
well as curated-safe bypass and multimodal regimen screening.

Skips cleanly on a fresh clone without web/public/demo/ or the gitignored
hybrid/backbone checkpoints.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from tests._artifacts import SERVED_CHECKPOINT, need_checkpoints

REPO_ROOT = Path(__file__).resolve().parent.parent
HANDLER_PATH = REPO_ROOT / "web" / "api" / "index.py"
DEMO_DIR = REPO_ROOT / "web" / "public" / "demo"
MM_HEAD_PATH = DEMO_DIR / "multimodal_head.json"
DRUGS_DB_PATH = REPO_ROOT / "data" / "drugs_database.json"
HYBRID_CKPT = REPO_ROOT / "runs_multimodal" / "best_hybrid_model.pt"
MULTICLASS_COLD_CKPT = REPO_ROOT / "runs_kaggle_multiclass" / "cold_start" / "best_model.pt"

DEMO_HINT = (
    "web/public/demo/multimodal_head.json not built; generate it with "
    "`.venv/bin/python tools/build_web_demo.py`"
)

requires_multimodal_fixtures = pytest.mark.skipif(
    not MM_HEAD_PATH.is_file(), reason=DEMO_HINT
)

PARITY_TOLERANCE = 1e-6

PATIENT_PROFILES = {
    "healthy_baseline": {
        "age": 35,
        "is_female": False,
        "egfr": 95.0,
        "alt": 22.0,
        "ast": 24.0,
        "bilirubin": 0.7,
        "potassium": 4.1,
        "inr": 1.0,
        "hepatic_impairment": False,
        "is_pregnant": False,
    },
    "elderly_high_risk": {
        "age": 78,
        "is_female": True,
        "egfr": 24.0,
        "alt": 165.0,
        "ast": 210.0,
        "bilirubin": 3.4,
        "potassium": 5.6,
        "inr": 3.1,
        "hepatic_impairment": True,
        "is_pregnant": False,
    },
    "renal_creatinine_derived": {
        "age": 72,
        "sex": "female",
        "creatinine": 2.4,
        "potassium": 5.4,
    },
    "hepatic_failure": {
        "age": 59,
        "gender": "male",
        "alt": 420.0,
        "ast": 510.0,
        "bilirubin": 6.8,
        "inr": 2.6,
        "hepatic_impairment": True,
    },
    "pregnancy_profile": {
        "age": 29,
        "is_female": True,
        "egfr": 115.0,
        "potassium": 3.9,
        "is_pregnant": True,
    },
}

# 5 diverse interacting/uncurated pairs x 5 distinct clinical profiles = 25 cases.
MULTIMODAL_PAIRS = [
    ("Warfarin", "Aspirin"),
    ("Aspirin", "Warfarin"),
    ("Simvastatin", "Amiodarone"),
    ("Warfarin", "Amiodarone"),
    ("Lisinopril", "Furosemide"),
]

PARITY_GRID = [
    (drug1, drug2, profile_name)
    for drug1, drug2 in MULTIMODAL_PAIRS
    for profile_name in PATIENT_PROFILES
]


def _load_hosted_module():
    spec = importlib.util.spec_from_file_location("hosted_demo_api_index_mm", HANDLER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _catalog_map() -> dict[str, str]:
    return json.loads(DRUGS_DB_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def hosted_store():
    if not MM_HEAD_PATH.is_file():
        pytest.skip(DEMO_HINT)
    mod = _load_hosted_module()
    return mod.HostedDemoStore(DEMO_DIR)


@requires_multimodal_fixtures
def test_capabilities_advertises_patient_context_when_head_is_present(hosted_store) -> None:
    caps = hosted_store.build_capabilities()
    assert caps["deployment"] == "hosted_preview"
    assert caps["features"]["patient_context"] is True
    assert caps["features"]["custom_smiles"] is False


@requires_multimodal_fixtures
def test_pure_python_multimodal_matches_pytorch_within_1e6_across_25_cases(
    hosted_store,
) -> None:
    need_checkpoints(SERVED_CHECKPOINT, HYBRID_CKPT, MULTICLASS_COLD_CKPT)
    from api import app

    assert len(PARITY_GRID) >= 20
    db = _catalog_map()
    max_prob_delta = 0.0
    max_xai_delta = 0.0

    for drug1, drug2, profile_name in PARITY_GRID:
        smiles1, smiles2 = db[drug1], db[drug2]
        profile = PATIENT_PROFILES[profile_name]

        live_mm = app.multimodal_predict(drug1, drug2, smiles1, smiles2, profile)
        assert live_mm is not None

        fixture = hosted_store.load_pair_fixture(drug1, drug2)
        assert fixture is not None and "_h_mol" in fixture
        hosted_mm = hosted_store.multimodal_head.predict(fixture["_h_mol"], profile)

        prob_delta = abs(
            hosted_mm["clinical_ade_probability"] - live_mm["clinical_ade_probability"]
        )
        max_prob_delta = max(max_prob_delta, prob_delta)
        assert prob_delta <= PARITY_TOLERANCE, (
            f"{drug1}+{drug2} ({profile_name}): "
            f"|hosted - torch| = {prob_delta:.3e} > {PARITY_TOLERANCE:.1e}"
        )
        assert hosted_mm["risk_level"] == live_mm["risk_level"]
        assert hosted_mm["severity"] == live_mm["severity"]
        assert hosted_mm["observed_features"] == live_mm["observed_features"]
        assert hosted_mm["derived_values"] == live_mm["derived_values"]

        # Verify XAI agreement as well (LOFO, grad x input, modality share, FiLM stats).
        h_xai = hosted_mm["xai"]
        l_xai = live_mm["xai"]
        for scalar_key in (
            "full_probability",
            "baseline_no_patient_probability",
            "baseline_no_molecule_probability",
            "baseline_empty_probability",
            "net_patient_delta_prob",
            "net_molecule_delta_prob",
        ):
            delta = abs(h_xai[scalar_key] - l_xai[scalar_key])
            max_xai_delta = max(max_xai_delta, delta)
            assert delta <= 1e-4, f"{drug1}+{drug2} ({profile_name}) xai.{scalar_key}: {delta}"

        assert h_xai["film_gate"] == l_xai["film_gate"]
        assert len(h_xai["feature_attributions"]) == len(l_xai["feature_attributions"])
        h_by_feat = {row["feature"]: row for row in h_xai["feature_attributions"]}
        l_by_feat = {row["feature"]: row for row in l_xai["feature_attributions"]}
        assert set(h_by_feat) == set(l_by_feat)
        for feat in h_by_feat:
            for num_key in (
                "delta_prob",
                "value_only_delta_prob",
                "mask_only_delta_prob",
                "delta_logit",
                "grad_x_input",
            ):
                delta = abs(h_by_feat[feat][num_key] - l_by_feat[feat][num_key])
                assert delta <= 2e-4, (
                    f"{drug1}+{drug2} ({profile_name}) attr[{feat}].{num_key}: {delta}"
                )

    assert max_prob_delta <= PARITY_TOLERANCE


@requires_multimodal_fixtures
def test_hosted_multimodal_predict_and_safe_bypass_match_api_app(hosted_store) -> None:
    need_checkpoints(SERVED_CHECKPOINT, HYBRID_CKPT, MULTICLASS_COLD_CKPT)
    from api import app

    db = _catalog_map()
    elderly = PATIENT_PROFILES["elderly_high_risk"]

    # 1. Interacting pair -> multimodal mode matches api.app.build_prediction.
    status, hosted = hosted_store.predict_pair(
        db["Warfarin"], db["Aspirin"], patient_profile=elderly
    )
    assert status == 200
    live = app.build_prediction(
        db["Warfarin"], db["Aspirin"], patient_profile=elderly, drug1="Warfarin", drug2="Aspirin"
    )
    assert hosted["prediction_mode"] == "multimodal" == live["prediction_mode"]
    assert hosted["outcome_source"] == live["outcome_source"]
    assert hosted["clinical_ade_probability"] == live["clinical_ade_probability"]
    assert hosted["personalized_risk_score"] == live["personalized_risk_score"]
    assert hosted["risk_level"] == live["risk_level"]
    assert hosted["severity"] == live["severity"]
    assert hosted["multimodal"] == live["multimodal"]
    assert hosted["patient_factors_used"] == live["patient_factors_used"]

    # 2. Curated safe pair -> bypasses MIMIC-IV fusion head identically to api/app.py.
    for d1, d2 in (("Paracetamol", "Ibuprofen"), ("Simvastatin", "Metformin")):
        st_safe, hosted_safe = hosted_store.predict_pair(db[d1], db[d2], patient_profile=elderly)
        live_safe = app.build_prediction(
            db[d1], db[d2], patient_profile=elderly, drug1=d1, drug2=d2
        )
        assert st_safe == 200
        assert hosted_safe["prediction_mode"] == "unimodal" == live_safe["prediction_mode"]
        assert hosted_safe["multimodal"]["reason"] == "curated_safe_pair_bypass"
        assert hosted_safe["personalized_risk_score"] == live_safe["personalized_risk_score"]

    # 3. Regimen screen with patient context matches api.app.build_regimen_screen.
    drugs = [
        {"name": n, "smiles": db[n]}
        for n in ("Warfarin", "Aspirin", "Paracetamol", "Ibuprofen")
    ]
    st_scr, hosted_scr = hosted_store.screen_regimen(drugs, patient_profile=elderly)
    live_scr = app.build_regimen_screen(drugs, patient_profile=elderly)
    assert st_scr == 200
    assert {k: v for k, v in hosted_scr.items() if k != "inference_latency_ms"} == {
        k: v for k, v in live_scr.items() if k != "inference_latency_ms"
    }
